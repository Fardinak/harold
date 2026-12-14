"""Background tasks handed off to the real agent (default: `claude -p --model haiku`)."""

from __future__ import annotations

import asyncio
import itertools
import logging
import os
import re
import shlex
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable

log = logging.getLogger("harold.agent")

SPOKEN_STYLE = (
    "Your answer will be read aloud by a voice assistant. Reply in at most two short, plain "
    "spoken sentences: no markdown, lists, code, URLs or symbols. If the work produced "
    "something long, say where it is instead of reading it out."
)

# Least privilege: only the tools listed in AGENT_TOOLS exist for the agent (--tools) and they
# are pre-approved (--allowedTools), since nobody is there to approve a prompt in -p mode.
# --strict-mcp-config keeps the user's own MCP servers out until they're added on purpose.
# All of these are read-only: a misheard voice request can read the wrong thing, not change it.
AGENT_TOOLS = ["WebSearch", "WebFetch", "Read", "Glob", "Grep"]

# Read access covers the home folder, minus places that hold secrets. Deny rules win over allows.
SECRET_PATHS = [
    "~/.ssh/**", "~/.gnupg/**", "~/.password-store/**", "~/.local/share/keyrings/**",
    "~/.claude/**", "~/.claude.json", "~/.config/gh/**", "~/.aws/**", "~/.kube/**", "~/.docker/**",
    "~/.netrc", "~/.git-credentials", "~/.pki/**",
    "~/.mozilla/**", "~/.config/google-chrome/**", "~/.config/chromium/**", "~/.config/BraveSoftware/**",
    "**/.env", "**/.env.*", "**/*.pem", "**/*.key", "**/id_rsa*", "**/id_ed25519*",
]
DENIED = [f"{tool}({path})" for tool in ("Read", "Glob", "Grep") for path in SECRET_PATHS]

AGENT_CWD = os.path.expanduser("~")  # so "my Downloads" means ~/Downloads

DEFAULT_AGENT_CMD = [
    "claude", "-p", "--model", "haiku",
    "--tools", ",".join(AGENT_TOOLS),
    "--allowedTools", ",".join(AGENT_TOOLS),
    "--disallowedTools", ",".join(DENIED),
    "--strict-mcp-config",
    "--append-system-prompt",
    SPOKEN_STYLE
    + " Use web search, then fetch the best page, for anything current such as weather, news, prices"
    " or opening hours. You can read the user's files under their home folder but never change them;"
    " the request was transcribed from speech, so if it seems garbled or ambiguous say what you"
    " understood instead of guessing.",
]


@dataclass
class Task:
    id: int
    request: str
    started: float = field(default_factory=time.monotonic)
    status: str = "running"  # running | done | failed | cancelled
    result: str = ""
    proc: asyncio.subprocess.Process | None = None

    def elapsed(self) -> int:
        return int(time.monotonic() - self.started)


class TaskManager:
    """Runs agent requests as subprocesses; the request goes in on stdin, the answer comes from stdout."""

    def __init__(self, cmd: list[str], on_finish: Callable[[Task], Awaitable[None]], timeout: float = 600):
        self.cmd = cmd
        self.on_finish = on_finish
        self.timeout = timeout
        self.tasks: dict[int, Task] = {}
        self._ids = itertools.count(1)

    @staticmethod
    def parse_cmd(s: str | None) -> list[str]:
        return shlex.split(s) if s else list(DEFAULT_AGENT_CMD)

    def start(self, request: str) -> Task:
        task = Task(id=next(self._ids), request=request)
        self.tasks[task.id] = task
        asyncio.create_task(self._run(task))
        log.info("task %d started: %s", task.id, request)
        return task

    async def _run(self, task: Task) -> None:
        try:
            task.proc = await asyncio.create_subprocess_exec(
                *self.cmd,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=AGENT_CWD,
            )
            out, err = await asyncio.wait_for(task.proc.communicate(task.request.encode()), self.timeout)
            if task.status == "cancelled":
                return
            if task.proc.returncode == 0:
                task.status, task.result = "done", out.decode().strip() or "(no output)"
            else:
                task.status = "failed"
                task.result = (err.decode().strip() or out.decode().strip() or "unknown error")[-500:]
        except asyncio.TimeoutError:
            task.status, task.result = "failed", f"timed out after {int(self.timeout)} seconds"
            if task.proc:
                task.proc.kill()
        except Exception as e:  # noqa: BLE001 - report any launch failure back to the user
            task.status, task.result = "failed", f"{type(e).__name__}: {e}"
        log.info("task %d %s after %ds: %s", task.id, task.status, task.elapsed(), task.result[:200])
        await self.on_finish(task)

    def cancel(self, task_id: int) -> str:
        task = self.tasks.get(task_id)
        if not task:
            return f"There's no request number {task_id}."
        if task.status != "running":
            return f'"{task.request}" was already finished.'
        task.status = "cancelled"
        if task.proc and task.proc.returncode is None:
            task.proc.kill()
        return f'Stopped working on "{task.request}".'

    def running(self) -> list[Task]:
        return [t for t in self.tasks.values() if t.status == "running"]

    def best_match(self, text: str) -> Task:
        """The running request sharing the most words with `text`; the latest one on a tie."""
        words = {w for w in re.findall(r"[a-z']+", text.lower()) if len(w) > 3}

        def score(t: Task) -> tuple[int, int]:
            return len(words & set(re.findall(r"[a-z']+", t.request.lower()))), t.id

        return max(self.running(), key=score)

    def spoken_summary(self) -> str:
        """For Harold to relay: plain words, no task ids."""
        running = [t for t in self.tasks.values() if t.status == "running"]
        if not running:
            return "Nothing is being worked on right now; every request has been answered."
        parts = [f'#{t.id} "{t.request}" (for {t.elapsed()} seconds so far)' for t in running]
        return "Still working on: " + "; ".join(parts) + "."

    def summary(self) -> str:
        if not self.tasks:
            return "No tasks yet."
        lines = []
        for t in self.tasks.values():
            line = f"Task {t.id} ({t.request[:80]}): {t.status}"
            line += f", running for {t.elapsed()} seconds" if t.status == "running" else ""
            lines.append(line)
        return "\n".join(lines)
