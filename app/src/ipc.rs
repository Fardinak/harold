//! The control socket: other programs (your shortcut, a calendar script, a build watcher…)
//! toggle Harold or have him tell you something.
//!
//! A Unix socket at `$XDG_RUNTIME_DIR/harold.sock` (mode 0600). One JSON object per line in,
//! one per line out:
//!
//! ```text
//! {"cmd":"toggle"}  {"cmd":"pause"}  {"cmd":"resume"}  {"cmd":"interrupt"}  {"cmd":"status"}
//! {"cmd":"notify","text":"Your build finished","source":"CI","urgent":false}
//! {"cmd":"wake","on":false}   (the wake word, until Harold restarts; without "on": toggle)
//! → {"ok":true,"status":{"active":true,"listening":false,...}}
//! → {"ok":false,"error":"..."}
//! ```
//!
//! `harold toggle|pause|resume|interrupt|status|notify` and `harold wake on|off|toggle` are clients for it.

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::{mpsc, oneshot};

use crate::session::Control;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case", deny_unknown_fields)]
pub enum Request {
    Toggle,
    Pause,
    Resume,
    /// Stop talking, if he is.
    Interrupt,
    Status,
    Notify {
        text: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        source: Option<String>,
        #[serde(default)]
        urgent: bool,
    },
    /// Turn the wake word on or off (None: toggle) until Harold restarts.
    Wake {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        on: Option<bool>,
    },
}

/// Removes the socket file when Harold exits.
pub struct SocketGuard(PathBuf);

impl Drop for SocketGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Bind the socket. Fails if another Harold is already listening on it.
pub async fn bind(path: &Path) -> Result<(UnixListener, SocketGuard)> {
    if path.exists() {
        if UnixStream::connect(path).await.is_ok() {
            bail!("Harold is already running (socket {}); `harold status` shows it", path.display());
        }
        std::fs::remove_file(path).with_context(|| format!("removing the stale socket {}", path.display()))?;
    }
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let listener = UnixListener::bind(path).with_context(|| format!("binding {}", path.display()))?;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))?;
    Ok((listener, SocketGuard(path.to_path_buf())))
}

pub fn serve(listener: UnixListener, control: mpsc::Sender<Control>) {
    tokio::spawn(async move {
        loop {
            match listener.accept().await {
                Ok((stream, _)) => {
                    let control = control.clone();
                    tokio::spawn(async move {
                        if let Err(e) = handle(stream, control).await {
                            log::debug!("control client: {e:#}");
                        }
                    });
                }
                Err(e) => {
                    log::error!("control socket: {e}");
                    tokio::time::sleep(Duration::from_secs(1)).await;
                }
            }
        }
    });
}

async fn handle(stream: UnixStream, control: mpsc::Sender<Control>) -> Result<()> {
    let (rd, mut wr) = stream.into_split();
    let mut lines = BufReader::new(rd).lines();
    while let Some(line) = lines.next_line().await? {
        if line.trim().is_empty() {
            continue;
        }
        let reply = match serde_json::from_str::<Request>(&line) {
            Ok(req) => match apply(req, &control).await {
                Ok(status) => json!({ "ok": true, "status": status }),
                Err(e) => json!({ "ok": false, "error": format!("{e:#}") }),
            },
            Err(e) => json!({ "ok": false, "error": format!("bad request: {e}") }),
        };
        wr.write_all(format!("{reply}\n").as_bytes()).await?;
    }
    Ok(())
}

async fn apply(req: Request, control: &mpsc::Sender<Control>) -> Result<Value> {
    log::debug!("control: {req:?}");
    let gone = || anyhow!("Harold is shutting down");
    let c = match req {
        Request::Toggle => Some(Control::Toggle),
        Request::Pause => Some(Control::Pause),
        Request::Resume => Some(Control::Resume),
        Request::Interrupt => Some(Control::Interrupt),
        Request::Status => None,
        Request::Wake { on } => Some(Control::Wake(on)),
        Request::Notify { text, source, urgent } => {
            if text.trim().is_empty() {
                bail!("notify needs some text");
            }
            Some(Control::Notify { text, source, urgent })
        }
    };
    if let Some(c) = c {
        control.send(c).await.map_err(|_| gone())?;
    }
    let (tx, rx) = oneshot::channel();
    control.send(Control::Status(tx)).await.map_err(|_| gone())?;
    Ok(serde_json::to_value(rx.await.map_err(|_| gone())?)?)
}

/// Send one request to a running Harold and return its status.
pub async fn request(path: &Path, req: &Request) -> Result<Value> {
    let stream = UnixStream::connect(path)
        .await
        .with_context(|| format!("Harold isn't running (no socket at {})", path.display()))?;
    let (rd, mut wr) = stream.into_split();
    wr.write_all(format!("{}\n", serde_json::to_string(req)?).as_bytes()).await?;
    let mut lines = BufReader::new(rd).lines();
    let line = tokio::time::timeout(Duration::from_secs(5), lines.next_line())
        .await
        .context("Harold didn't answer")??
        .context("Harold closed the connection")?;
    let v: Value = serde_json::from_str(&line)?;
    if v["ok"] != true {
        bail!("{}", v["error"].as_str().unwrap_or("unknown error"));
    }
    Ok(v["status"].clone())
}
