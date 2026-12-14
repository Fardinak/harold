//! Background tasks handed off to the real agent (default: `claude -p --model haiku`).
//! The request goes in on stdin, the answer comes from stdout.

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use regex::Regex;
use tokio::io::AsyncWriteExt;
use tokio::process::Command;
use tokio::sync::{mpsc, oneshot};

const SPOKEN_STYLE: &str = "Your answer will be read aloud by a voice assistant. Reply in at most two short, plain \
spoken sentences: no markdown, lists, code, URLs or symbols. If the work produced \
something long, say where it is instead of reading it out.";

/// Least privilege: only these tools exist for the agent (--tools) and they are pre-approved
/// (--allowedTools), since nobody is there to approve a prompt in -p mode. --strict-mcp-config
/// keeps the user's own MCP servers out until they're added on purpose. All of these are
/// read-only: a misheard voice request can read the wrong thing, not change it.
const AGENT_TOOLS: [&str; 5] = ["WebSearch", "WebFetch", "Read", "Glob", "Grep"];

/// Read access covers the home folder, minus places that hold secrets. Deny rules win over allows.
const SECRET_PATHS: [&str; 23] = [
    "~/.ssh/**", "~/.gnupg/**", "~/.password-store/**", "~/.local/share/keyrings/**",
    "~/.claude/**", "~/.claude.json", "~/.config/gh/**", "~/.aws/**", "~/.kube/**", "~/.docker/**",
    "~/.netrc", "~/.git-credentials", "~/.pki/**",
    "~/.mozilla/**", "~/.config/google-chrome/**", "~/.config/chromium/**", "~/.config/BraveSoftware/**",
    "**/.env", "**/.env.*", "**/*.pem", "**/*.key", "**/id_rsa*", "**/id_ed25519*",
];

pub fn default_agent_cmd() -> Vec<String> {
    let denied: Vec<String> = ["Read", "Glob", "Grep"]
        .iter()
        .flat_map(|tool| SECRET_PATHS.iter().map(move |p| format!("{tool}({p})")))
        .collect();
    let tools = AGENT_TOOLS.join(",");
    vec![
        "claude".into(), "-p".into(), "--model".into(), "haiku".into(),
        "--tools".into(), tools.clone(),
        "--allowedTools".into(), tools,
        "--disallowedTools".into(), denied.join(","),
        "--strict-mcp-config".into(),
        "--append-system-prompt".into(),
        format!(
            "{SPOKEN_STYLE} Use web search, then fetch the best page, for anything current such as weather, news, prices \
or opening hours. You can read the user's files under their home folder but never change them; \
the request was transcribed from speech, so if it seems garbled or ambiguous say what you \
understood instead of guessing."
        ),
    ]
}

pub fn parse_cmd(s: &str) -> Result<Vec<String>> {
    let v = shlex::split(s).context("couldn't parse --agent-cmd")?;
    anyhow::ensure!(!v.is_empty(), "--agent-cmd is empty");
    Ok(v)
}

/// What answers `look_into` requests.
#[derive(Clone, Debug)]
pub enum Agent {
    /// A command: the request on stdin, the spoken answer on stdout.
    Command(Vec<String>),
    /// A fixed answer after a delay, without running anything (for the benchmark).
    Canned { delay: Duration, answer: String },
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Status {
    Running,
    Done,
    Failed,
    Cancelled,
}

impl Status {
    pub fn as_str(self) -> &'static str {
        match self {
            Status::Running => "running",
            Status::Done => "done",
            Status::Failed => "failed",
            Status::Cancelled => "cancelled",
        }
    }
}

pub struct Task {
    pub id: u32,
    pub request: String,
    started: Instant,
    pub status: Status,
    pub result: String,
    cancel: Option<oneshot::Sender<()>>,
}

impl Task {
    pub fn elapsed(&self) -> u64 {
        self.started.elapsed().as_secs()
    }
}

/// Sent by a task's runner when the agent process ends.
pub struct Finished {
    id: u32,
    ok: bool,
    result: String,
}

pub struct TaskManager {
    agent: Agent,
    timeout: Duration,
    tasks: BTreeMap<u32, Task>,
    next_id: u32,
    done_tx: mpsc::UnboundedSender<Finished>,
}

impl TaskManager {
    pub fn new(agent: Agent, timeout: Duration) -> (Self, mpsc::UnboundedReceiver<Finished>) {
        let (done_tx, done_rx) = mpsc::unbounded_channel();
        (Self { agent, timeout, tasks: BTreeMap::new(), next_id: 1, done_tx }, done_rx)
    }

    pub fn start(&mut self, request: String) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        let (cancel_tx, cancel_rx) = oneshot::channel();
        tokio::spawn(run(self.agent.clone(), request.clone(), self.timeout, id, cancel_rx, self.done_tx.clone()));
        log::info!("task {id} started: {request}");
        self.tasks.insert(id, Task { id, request, started: Instant::now(), status: Status::Running, result: String::new(), cancel: Some(cancel_tx) });
        id
    }

    /// Record a finished task. None if it was cancelled meanwhile (its answer is dropped).
    pub fn finish(&mut self, f: Finished) -> Option<&Task> {
        let t = self.tasks.get_mut(&f.id)?;
        if t.status != Status::Running {
            return None;
        }
        t.status = if f.ok { Status::Done } else { Status::Failed };
        t.result = f.result;
        log::info!("task {} {} after {}s: {}", t.id, t.status.as_str(), t.elapsed(), clip(&t.result, 200));
        Some(t)
    }

    pub fn cancel(&mut self, id: u32) -> String {
        let Some(t) = self.tasks.get_mut(&id) else {
            return format!("There's no request number {id}.");
        };
        if t.status != Status::Running {
            return format!("\"{}\" was already finished.", t.request);
        }
        t.status = Status::Cancelled;
        if let Some(c) = t.cancel.take() {
            let _ = c.send(()); // the runner drops the child, which kills it
        }
        format!("Stopped working on \"{}\".", t.request)
    }

    pub fn request(&self, id: u32) -> Option<String> {
        self.tasks.get(&id).map(|t| t.request.clone())
    }

    pub fn is_running(&self, id: u32) -> bool {
        self.tasks.get(&id).is_some_and(|t| t.status == Status::Running)
    }

    pub fn running(&self) -> Vec<&Task> {
        self.tasks.values().filter(|t| t.status == Status::Running).collect()
    }

    /// The running request sharing the most words with `text`; the latest one on a tie.
    pub fn best_match(&self, text: &str) -> Option<u32> {
        let words = word_set(text, 4);
        self.running()
            .into_iter()
            .max_by_key(|t| (words.intersection(&word_set(&t.request, 1)).count(), t.id))
            .map(|t| t.id)
    }

    /// A running request asking for the same thing: most of the shorter one's words (4+ letters)
    /// appear in the other. Catches the model re-sending a request it's already working on.
    pub fn duplicate_of(&self, request: &str) -> Option<&Task> {
        let words = word_set(request, 4);
        self.running().into_iter().rev().find(|t| {
            let theirs = word_set(&t.request, 4);
            let smaller = words.len().min(theirs.len());
            if smaller == 0 {
                return t.request.trim().eq_ignore_ascii_case(request.trim());
            }
            words.intersection(&theirs).count() * 10 >= smaller * 6
        })
    }

    /// For Harold to relay: plain words.
    pub fn spoken_summary(&self) -> String {
        let running = self.running();
        if running.is_empty() {
            return "Nothing is being worked on right now; every request has been answered.".into();
        }
        let parts: Vec<String> = running
            .iter()
            .map(|t| format!("#{} \"{}\" (for {} seconds so far)", t.id, t.request, t.elapsed()))
            .collect();
        format!("Still working on: {}.", parts.join("; "))
    }
}

fn word_set(text: &str, min_len: usize) -> std::collections::HashSet<String> {
    static WORD: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    let re = WORD.get_or_init(|| Regex::new(r"[a-z']+").unwrap());
    let lower = text.to_lowercase();
    re.find_iter(&lower).map(|m| m.as_str().to_string()).filter(|w| w.chars().count() >= min_len).collect()
}

async fn run(agent: Agent, request: String, timeout: Duration, id: u32,
             cancel: oneshot::Receiver<()>, done: mpsc::UnboundedSender<Finished>) {
    let work = async {
        match &agent {
            Agent::Command(cmd) => run_cmd(cmd, &request).await,
            Agent::Canned { delay, answer } => {
                tokio::time::sleep(*delay).await;
                Ok((true, answer.clone()))
            }
        }
    };
    let (ok, result) = tokio::select! {
        r = tokio::time::timeout(timeout, work) => match r {
            Ok(Ok(v)) => v,
            Ok(Err(e)) => (false, format!("{e:#}")),
            Err(_) => (false, format!("timed out after {} seconds", timeout.as_secs())),
        },
        _ = cancel => return,
    };
    let _ = done.send(Finished { id, ok, result });
}

async fn run_cmd(cmd: &[String], request: &str) -> Result<(bool, String)> {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into()); // so "my Downloads" means ~/Downloads
    let mut child = Command::new(&cmd[0])
        .args(&cmd[1..])
        .current_dir(home)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .with_context(|| format!("couldn't start {}", cmd[0]))?;
    let mut stdin = child.stdin.take().unwrap();
    stdin.write_all(request.as_bytes()).await?;
    drop(stdin);
    let out = child.wait_with_output().await?;
    let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if out.status.success() {
        return Ok((true, if stdout.is_empty() { "(no output)".into() } else { stdout }));
    }
    let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
    let msg = [stderr, stdout].into_iter().find(|s| !s.is_empty()).unwrap_or_else(|| "unknown error".into());
    Ok((false, tail(&msg, 500).to_string()))
}

fn clip(s: &str, n: usize) -> &str {
    match s.char_indices().nth(n) {
        Some((i, _)) => &s[..i],
        None => s,
    }
}

fn tail(s: &str, n: usize) -> &str {
    let count = s.chars().count();
    if count <= n {
        return s;
    }
    let (i, _) = s.char_indices().nth(count - n).unwrap();
    &s[i..]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn duplicates() {
        let (mut tm, _rx) = TaskManager::new(Agent::Canned { delay: Duration::from_secs(60), answer: String::new() }, Duration::from_secs(60));
        tm.start("Who won the last Football World Cup?".into());
        assert!(tm.duplicate_of("Who won the last football world cup?").is_some());
        assert!(tm.duplicate_of("who won the last world cup").is_some());
        assert!(tm.duplicate_of("What's the weather in Berlin tomorrow?").is_none());
        assert!(tm.duplicate_of("Who won the last Formula One race?").is_none());
    }
}
