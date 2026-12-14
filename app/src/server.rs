//! Runs llama-server (realtime API) as a child process, or uses one that's already listening.
//! The child dies with Harold (kill on drop, and `stop`).

use std::path::Path;
use std::process::Stdio;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::process::{Child, Command};

use crate::config::{expand, Device, ServerConfig};

pub struct Server {
    child: Option<Child>, // killed on drop too, but stop() also reaps it
}

impl Server {
    /// Stop llama-server if Harold started it.
    pub async fn stop(mut self) {
        if let Some(mut c) = self.child.take() {
            let _ = c.kill().await;
        }
    }
}

pub fn host_port(url: &str) -> Result<(String, u16)> {
    let rest = url.split_once("://").map(|x| x.1).unwrap_or(url);
    let authority = rest.split('/').next().unwrap_or("");
    let (host, port) = authority.rsplit_once(':').context("the server URL needs a port")?;
    Ok((host.to_string(), port.parse().context("bad port in the server URL")?))
}

/// GET /health: 200 once the model is loaded (503 while loading).
async fn healthy(host: &str, port: u16) -> bool {
    let Ok(Ok(mut s)) = tokio::time::timeout(Duration::from_secs(2), TcpStream::connect((host, port))).await else {
        return false;
    };
    let req = format!("GET /health HTTP/1.0\r\nHost: {host}\r\n\r\n");
    if s.write_all(req.as_bytes()).await.is_err() {
        return false;
    }
    let mut buf = [0u8; 64];
    let Ok(Ok(n)) = tokio::time::timeout(Duration::from_secs(2), s.read(&mut buf)).await else {
        return false;
    };
    let head = String::from_utf8_lossy(&buf[..n]);
    head.starts_with("HTTP/") && head.split_whitespace().nth(1) == Some("200")
}

async fn listening(host: &str, port: u16) -> bool {
    matches!(tokio::time::timeout(Duration::from_secs(1), TcpStream::connect((host, port))).await, Ok(Ok(_)))
}

fn model_path(name: &str, p: &Option<String>) -> Result<std::path::PathBuf> {
    let Some(p) = p else {
        bail!("set server.{name} in the config (harold config path shows where it is)");
    };
    let path = expand(p);
    if !path.exists() {
        bail!("server.{name}: {} doesn't exist", path.display());
    }
    Ok(path)
}

/// Make sure a server answers on `cfg.url`, starting one if allowed. Its output goes to `log_file`.
pub async fn ensure(cfg: &ServerConfig, log_file: &Path) -> Result<Server> {
    let (host, port) = host_port(&cfg.url)?;
    if listening(&host, port).await {
        log::info!("using the server already running on {host}:{port}");
        wait_healthy(&host, port, None).await?;
        return Ok(Server { child: None });
    }
    if !cfg.spawn {
        bail!("no server on {host}:{port} (server.spawn is off)");
    }
    let model = model_path("model", &cfg.model)?;
    let mmproj = model_path("mmproj", &cfg.mmproj)?;

    if let Some(dir) = log_file.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let log = std::fs::File::create(log_file).with_context(|| format!("creating {}", log_file.display()))?;

    let mut cmd = Command::new(&cfg.binary);
    cmd.arg("-m").arg(&model).arg("--mmproj").arg(&mmproj)
        .args(["--host", &host, "--port", &port.to_string()])
        .args(["--temp", "0", "--reasoning", "off"])
        .args(["-c", &cfg.context.to_string(), "-np", &cfg.slots.to_string()]);
    match cfg.device {
        Device::Gpu => cmd.args(["-ngl", "99"]),
        Device::Cpu => cmd.args(["-ngl", "0", "--device", "none"]),
    };
    cmd.args(&cfg.extra_args);
    cmd.stdin(Stdio::null()).stdout(log.try_clone()?).stderr(log).kill_on_drop(true);
    let child = cmd.spawn().with_context(|| format!("couldn't start {} (is llama.cpp installed?)", cfg.binary))?;
    log::info!("started llama-server on port {port} ({:?}), log: {}", cfg.device, log_file.display());
    let mut child = Some(child);
    wait_healthy(&host, port, child.as_mut()).await?;
    Ok(Server { child })
}

async fn wait_healthy(host: &str, port: u16, mut child: Option<&mut Child>) -> Result<()> {
    let start = Instant::now();
    let mut said = false;
    loop {
        if healthy(host, port).await {
            log::info!("server ready after {:.1}s", start.elapsed().as_secs_f32());
            return Ok(());
        }
        if let Some(c) = child.as_deref_mut() {
            if let Some(status) = c.try_wait()? {
                bail!("llama-server exited ({status}); see its log");
            }
        }
        if start.elapsed() > Duration::from_secs(180) {
            bail!("the server on {host}:{port} didn't get ready in 3 minutes");
        }
        if !said && start.elapsed() > Duration::from_secs(2) {
            log::info!("waiting for the model to load…");
            said = true;
        }
        tokio::time::sleep(Duration::from_millis(300)).await;
    }
}
