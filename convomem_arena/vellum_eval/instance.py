"""Drive one local Vellum instance through its own CLIs and read its local databases.

Everything goes through supported surfaces: `vellum` (hatch, sleep/wake, backup,
restore, message) and `assistant` (config, conversations import, memory
retrospective) from a chosen Vellum source tree, plus read-only queries against the
instance's SQLite databases and memory files. Turn completion and replies are read
from the instance's MLflow turn traces (Vellum-RSI M2), keyed by user message id.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import tempfile
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

CONSOLIDATION_JOBS = ("memory_v2_consolidate", "memory_v2_reembed", "memory_v3_maintain")
BUFFER_ENTRY = re.compile(r"^- ", re.MULTILINE)


class CredentialError(ValueError):
    """A `--credential` spec or its file can't be used."""


@dataclass(frozen=True)
class CredentialFile:
    """One vault field (`service`/`field`) whose value lives in a private file on this machine."""

    service: str
    field: str
    path: Path

    @classmethod
    def parse(cls, spec: str) -> CredentialFile:
        """`SERVICE:FIELD=FILE`, e.g. `acp:claude_oauth_token=~/.vellum-rsi/claude-token`."""
        key, sep, path = spec.partition("=")
        service, colon, name = key.partition(":")
        if not sep or not colon or not service or not name or not path:
            raise CredentialError(f"--credential wants SERVICE:FIELD=FILE, got {spec!r}")
        return cls(service, name, Path(path).expanduser())

    def read(self) -> str:
        """The value, after checking that only the owner can read the file."""
        try:
            mode = self.path.stat().st_mode
        except OSError as err:
            raise CredentialError(f"credential file {self.path}: {err.strerror}") from None
        if mode & 0o077:
            raise CredentialError(
                f"credential file {self.path} is readable by others; run chmod 600 on it"
            )
        value = self.path.read_text().strip()
        if not value:
            raise CredentialError(f"credential file {self.path} is empty")
        return value


@dataclass
class VellumInstance:
    name: str
    source_dir: Path
    """A vellum-assistant checkout (or worktree) with `cli/` and `assistant/`."""
    mlflow_url: str = "http://127.0.0.1:5055"
    mlflow_experiment: str = "vellum-rsi-eval"
    credential_files: list[CredentialFile] = field(default_factory=list)
    """Vault fields stored again after every restore, which wipes their values."""
    log: list[str] = field(default_factory=list)

    # ------------------------------------------------------------- paths

    @property
    def workspace(self) -> Path:
        return Path.home() / ".local/share/vellum/assistants" / self.name / ".vellum/workspace"

    def db(self, which: str = "assistant") -> Path:
        return self.workspace / "data/db" / f"{which}.db"

    # ---------------------------------------------------------- commands

    @property
    def ipc_socket_dir(self) -> Path:
        """Where this instance's assistant IPC socket lives: the Vellum CLI's own rule.

        The workspace, unless `<workspace>/assistant.sock` would exceed macOS's
        103-byte AF_UNIX limit; then `$TMPDIR/vellum-ipc-<sha256(workspace)[:12]>`.
        """
        ws = str(self.workspace)
        if len(f"{ws}/assistant.sock".encode()) <= 103 or os.uname().sysname != "Darwin":
            return self.workspace
        digest = hashlib.sha256(ws.encode()).hexdigest()[:12]
        return Path(tempfile.gettempdir()) / f"vellum-ipc-{digest}"

    def _env(self, for_daemon: bool = False) -> dict[str, str]:
        env = dict(os.environ)
        # A shell profile may export another instance's workspace and socket dir
        # (e.g. a `vellum-env` helper). Inherited by a daemon, they make it bind
        # the other instance's socket; inherited by the CLI, they make commands
        # reach the other instance. Never pass them through.
        for var in ("VELLUM_WORKSPACE_DIR", "ASSISTANT_IPC_SOCKET_DIR", "GATEWAY_IPC_SOCKET_DIR"):
            env.pop(var, None)
        if not for_daemon:
            env["VELLUM_WORKSPACE_DIR"] = str(self.workspace)
            env["ASSISTANT_IPC_SOCKET_DIR"] = str(self.ipc_socket_dir)
        return env

    def _run(
        self, argv: list[str], timeout: float = 600, check: bool = True, for_daemon: bool = False
    ) -> str:
        self.log.append(" ".join(argv[:6]))
        # Run from the instance's workspace: some CLI paths drop marker files
        # (e.g. `.qdrant-initialized`) into the current directory.
        cwd = self.workspace if self.workspace.is_dir() else None
        proc = subprocess.run(
            argv,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=self._env(for_daemon),
            cwd=cwd,
        )
        if check and proc.returncode != 0:
            raise RuntimeError(
                f"{' '.join(argv[:5])} … failed ({proc.returncode}): "
                f"{(proc.stderr or proc.stdout)[-800:]}"
            )
        return proc.stdout

    def vellum(self, *args: str, timeout: float = 600, check: bool = True) -> str:
        # `vellum` starts/stops daemons: give it a clean env so each daemon derives
        # its own workspace and socket dir.
        return self._run(
            ["bun", str(self.source_dir / "cli/src/index.ts"), *args],
            timeout,
            check,
            for_daemon=True,
        )

    def assistant(self, *args: str, timeout: float = 600, check: bool = True) -> str:
        return self._run(
            ["bun", str(self.source_dir / "assistant/src/index.ts"), *args], timeout, check
        )

    def config_set(self, key: str, value: str) -> None:
        self.assistant("config", "set", key, value)

    # ------------------------------------------------- snapshots (Stage A cache)

    # The CLIs run from the instance workspace (see `_run`), so paths handed to
    # them must be absolute.

    def backup(self, path: Path) -> Path:
        path = path.expanduser().resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        self.vellum("backup", self.name, "--output", str(path), timeout=900)
        return path

    def restore(self, path: Path, retry_wait_s: float = 30) -> None:
        """Restore a bundle over the instance, once it is up and its memory jobs have settled.

        A restore that races the assistant's own writes to `data/` (first-boot jobs, a daemon still
        starting) fails with a 5xx; it is retried once after the assistant settles.
        """
        self._settle()
        live = self._live_pid_files()
        argv = ("restore", self.name, "--from", str(path.expanduser().resolve()))
        try:
            self.vellum(*argv, timeout=900)
        except RuntimeError as err:
            if "Import failed (5" not in str(err):
                raise
            self.log.append(f"restore failed with a server error, retrying once: {str(err)[:120]}")
            time.sleep(retry_wait_s)
            self._settle()
            self.vellum(*argv, timeout=900)
        self._repair_pid_files(live)
        self.wait_healthy()
        self.store_credentials()
        self.restart_memory_worker()

    def _settle(self, idle_timeout_s: float = 120) -> None:
        """Best effort: wait for the assistant to answer, then for its memory jobs to go idle.

        Never blocks a restore: an assistant that is asleep or slow only delays it."""
        try:
            self.wait_healthy(timeout_s=60)
        except TimeoutError:
            return
        try:
            self.wait_memory_idle(timeout_s=idle_timeout_s)
        except (TimeoutError, sqlite3.Error, OSError):
            pass  # a busy or fresh database only delays the restore; it never blocks it

    def store_credentials(self) -> None:
        """Store each `credential_files` value in the instance vault.

        The value goes on the `assistant credentials set` command line (the CLI has no stdin
        form), never into the log, and is masked in any error.
        """
        for cred in self.credential_files:
            value = cred.read()
            argv = [
                "bun",
                str(self.source_dir / "assistant/src/index.ts"),
                "credentials",
                "set",
                "--service",
                cred.service,
                "--field",
                cred.field,
                value,
            ]
            self.log.append(f"credentials set --service {cred.service} --field {cred.field}")
            try:
                proc = subprocess.run(
                    argv,
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=120,
                    env=self._env(),
                    cwd=self.workspace if self.workspace.is_dir() else None,
                )
            except subprocess.TimeoutExpired:
                # The exception's message holds the argv, value included.
                raise RuntimeError(
                    f"storing {cred.service}/{cred.field} timed out after 120 s"
                ) from None
            if proc.returncode != 0:
                detail = (proc.stderr or proc.stdout).replace(value, "***")[-800:]
                raise RuntimeError(
                    f"storing {cred.service}/{cred.field} failed ({proc.returncode}): {detail}"
                )

    @staticmethod
    def _pid_alive(text: str) -> bool:
        try:
            os.kill(int(text.strip()), 0)
        except (OSError, ValueError):
            return False
        return True

    def _live_pid_files(self) -> dict[Path, str]:
        """The workspace's top-level `*.pid` files that name a running process."""
        if not self.workspace.is_dir():
            return {}
        out = {}
        for f in self.workspace.glob("*.pid"):
            try:
                text = f.read_text()
            except OSError:
                continue
            if self._pid_alive(text):
                out[f] = text
        return out

    def _repair_pid_files(self, live: dict[Path, str]) -> None:
        """Undo the `*.pid` files a restore copied from the bundle.

        Bundles carry the PID files of the instance they were taken from, and `vellum restore`
        writes them over the live ones. A stale `vellum.pid` makes the next `vellum sleep` miss
        the running daemon (and its Qdrant), so the live files are put back and stale ones
        without a live counterpart are removed.
        """
        if not self.workspace.is_dir():
            return
        for f in self.workspace.glob("*.pid"):
            try:
                text = f.read_text()
            except OSError:
                continue
            if f in live and text != live[f]:
                f.write_text(live[f])
            elif f not in live and not self._pid_alive(text):
                f.unlink()
        for f, text in live.items():
            if not f.exists():
                f.write_text(text)

    def restart_memory_worker(self, timeout_s: float = 120) -> None:
        """Restart the background memory worker after a restore.

        `vellum restore` moves the old databases aside (`.pre-import-*`) and puts the bundle's in
        place, but a running memory worker keeps the moved files open. It then never sees the
        jobs that later imports queue (retrospectives, consolidation, embeddings), and builds
        stall. A fresh worker opens the restored databases.
        """
        self.assistant("memory", "worker", "stop", check=False, timeout=120)
        # `stop` only sends SIGTERM; `start` while the old process lives is a no-op.
        deadline = time.time() + timeout_s
        while "not running" not in self.assistant(
            "memory", "worker", "status", check=False, timeout=60
        ):
            if time.time() > deadline:
                raise TimeoutError(f"{self.name}: the memory worker did not stop")
            time.sleep(1)
        self.assistant("memory", "worker", "start", timeout=120)

    def rebuild_memory_index(self) -> None:
        """Drop the daemon's in-memory v3 lanes, so the next turn rebuilds them.

        The lanes are cached in the daemon. After a restore or an overlay changed pages or
        `memory.v3.*` keys, a rebuild makes the next turn read the current state. Instances
        without memory v3 ignore the failure.
        """
        self.assistant("memory", "v3", "rebuild-index", check=False, timeout=120)

    def reset_vector_index(self, idle_timeout_s: float = 900) -> None:
        """Start the instance on an empty Qdrant index, rebuilt from the workspace's data.

        `vellum backup` bundles exclude Qdrant and `restore` keeps the live index, so a persona
        restored over another would still have the other's vectors. The instance is stopped (which
        stops its Qdrant), the index storage under `<workspace>/data/qdrant` is removed (the
        Qdrant binary in `bin/` is kept), and the messages lexical-backfill checkpoints are cleared
        so the start re-queues that backfill. On start Vellum finds an empty concept-page
        collection with pages on disk and re-embeds them; the harness waits for the memory jobs to
        finish and rebuilds the v3 lanes.
        """
        data = (self.workspace / "data").resolve()
        index = self.workspace / "data" / "qdrant"
        if index.is_symlink() or (index.exists() and index.resolve().parent != data):
            raise RuntimeError(f"{index} is not the instance's own Qdrant folder; not removing it")
        self.vellum("sleep", self.name, timeout=300)
        if self.qdrant_running():
            raise RuntimeError(
                f"{self.name}: Qdrant still runs after sleep; not removing its index"
            )
        if index.exists():
            for child in index.iterdir():
                if child.name == "bin":
                    continue
                if child.is_dir() and not child.is_symlink():
                    shutil.rmtree(child)
                else:
                    child.unlink()
        with sqlite3.connect(self.db()) as con:
            con.execute("DELETE FROM memory_checkpoints WHERE key LIKE 'lexical:messages:%'")
        self.vellum("wake", self.name, timeout=900)
        self.wait_healthy()
        self.restart_memory_worker()
        deadline = time.time() + 120
        while not self.qdrant_running():
            if time.time() > deadline:
                raise RuntimeError(f"{self.name}: Qdrant did not start after the index reset")
            time.sleep(2)
        self.wait_memory_idle(idle_timeout_s)
        self.rebuild_memory_index()

    def qdrant_running(self) -> bool:
        """Whether the Qdrant process in `<workspace>/data/qdrant/qdrant.pid` is alive."""
        try:
            pid = int((self.workspace / "data" / "qdrant" / "qdrant.pid").read_text().strip())
            os.kill(pid, 0)
        except (OSError, ValueError):
            return False
        return True

    def wait_memory_idle(self, timeout_s: float = 900) -> None:
        """Wait until no memory job is running or due (re-embedding after an index reset)."""
        deadline = time.time() + timeout_s
        while self.pending_memory_jobs() > 0:
            if time.time() > deadline:
                raise TimeoutError(f"{self.name}: memory jobs still pending after {timeout_s}s")
            time.sleep(5)

    def wait_healthy(self, timeout_s: float = 300) -> None:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            out = self.assistant("status", check=False, timeout=60)
            if "Assistant Version" in out:
                return
            time.sleep(3)
        raise TimeoutError(f"{self.name} did not come up")

    # ------------------------------------------------------------ history

    def import_history(self, payload: dict) -> dict:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(payload, f)
            path = f.name
        try:
            out = self.assistant("conversations", "import", "--file", path, "--json", timeout=900)
        finally:
            os.unlink(path)
        return json.loads(out.strip().splitlines()[-1])

    def conversation_id_for_key(self, key: str) -> str | None:
        with sqlite3.connect(f"file:{self.db()}?mode=ro", uri=True) as con:
            row = con.execute(
                "SELECT conversation_id FROM conversation_keys WHERE conversation_key = ?",
                (key,),
            ).fetchone()
        return row[0] if row else None

    def run_retrospective(self, conversation_id: str) -> dict:
        out = self.assistant(
            "memory", "retrospective", "run", conversation_id, "--json", timeout=1800
        )
        try:
            return json.loads(out.strip().splitlines()[-1])
        except (json.JSONDecodeError, IndexError):
            return {"raw": out[-500:]}

    def retrospective_rows(self) -> list[dict]:
        out = self.assistant("memory", "retrospective", "list", "--limit", "500", "--json")
        try:
            return json.loads(out.strip().splitlines()[-1]).get("rows", [])
        except (json.JSONDecodeError, IndexError):
            return []

    def retrospective_state_rows(self) -> int:
        return len(self.retrospective_rows())

    def run_retrospective_sweep(
        self,
        conversation_ids: list[str],
        timeout_s: float = 7200,
        stall_s: float = 900,
        lookback_days: int = 120,
    ) -> dict:
        """Have the daemon's scheduled retrospective sweep review every conversation.

        This is Vellum's own path for messages no live turn reviewed: the daemon
        runs a fork-based retrospective per conversation (the agent calls
        `remember`). The CLI's `memory retrospective run` exits before the wake's
        tool calls finish, so it can't be used. The sweep is made frequent and its
        lookback wide enough for back-dated imports, then restored to defaults.
        Done when every conversation has a processed-state row, or progress stalls.
        """
        wanted = set(conversation_ids)
        self.config_set("memory.retrospective.enabled", "true")
        self.config_set("memory.retrospective.sweepIntervalMs", "60000")
        self.config_set("memory.retrospective.sweepLookbackMs", str(lookback_days * 86_400_000))
        start = last_change = time.time()
        done: set[str] = set()
        try:
            while time.time() - start < timeout_s and time.time() - last_change < stall_s:
                now_done = {
                    r.get("conversationId") or r.get("sourceConversationId")
                    for r in self.retrospective_rows()
                    if r.get("lastProcessedMessageId")
                } & wanted
                if now_done != done:
                    done, last_change = now_done, time.time()
                    print(
                        f"  retrospectives done {len(done)}/{len(wanted)} "
                        f"(buffer {self.buffer_entries()})",
                        flush=True,
                    )
                if done >= wanted:
                    break
                time.sleep(20)
        finally:
            self.config_set("memory.retrospective.sweepIntervalMs", str(8 * 3_600_000))
            self.config_set("memory.retrospective.sweepLookbackMs", str(7 * 86_400_000))
        return {
            "done": len(done),
            "wanted": len(wanted),
            "missing": sorted(wanted - done),
            "seconds": round(time.time() - start),
        }

    # ------------------------------------------------------- consolidation

    def buffer_entries(self) -> int:
        buf = self.workspace / "memory/buffer.md"
        return len(BUFFER_ENTRY.findall(buf.read_text())) if buf.exists() else 0

    def active_jobs(self, types: tuple[str, ...] = CONSOLIDATION_JOBS) -> int:
        marks = ",".join("?" * len(types))
        with sqlite3.connect(f"file:{self.db('assistant-memory')}?mode=ro", uri=True) as con:
            (n,) = con.execute(
                f"SELECT COUNT(*) FROM memory_jobs WHERE type IN ({marks}) "
                "AND status IN ('pending','running')",
                types,
            ).fetchone()
        return n

    def pending_memory_jobs(self) -> int:
        """Memory jobs of any type that are running, or pending and due now. A job deferred to
        later (`run_after` in the future, e.g. a sweep postponed for hours) doesn't count."""
        now_ms = int(time.time() * 1000)
        with sqlite3.connect(f"file:{self.db('assistant-memory')}?mode=ro", uri=True) as con:
            (n,) = con.execute(
                "SELECT COUNT(*) FROM memory_jobs WHERE status = 'running' "
                "OR (status = 'pending' AND run_after <= ?)",
                (now_ms,),
            ).fetchone()
        return n

    def buffer_lines(self) -> list[str]:
        """The memory buffer's entries (`- ` lines), in file order."""
        buf = self.workspace / "memory/buffer.md"
        if not buf.exists():
            return []
        return [
            line[2:]
            for line in buf.read_text(errors="replace").splitlines()
            if line.startswith("- ")
        ]

    def source_commit(self) -> str | None:
        try:
            out = subprocess.run(
                ["git", "-C", str(self.source_dir), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        except OSError:
            return None
        return out.stdout.strip() or None

    def consolidate(self, timeout_s: float = 3600, normal_threshold: int = 100) -> dict:
        """Drain the buffer into concept pages now, then restore the normal trigger.

        Consolidation normally waits hours (or 100 buffered lines); a threshold of 1
        makes the worker start a pass on its next check. Returns timing and counts.
        """
        start = time.time()
        before = self.buffer_entries()
        self.config_set("memory.substrate.consolidation_max_buffer_lines", "1")
        try:
            idle_since = None
            while time.time() - start < timeout_s:
                busy = self.buffer_entries() > 0 or self.active_jobs() > 0
                if not busy:
                    idle_since = idle_since or time.time()
                    if time.time() - idle_since > 20:  # stable: nothing re-queued
                        break
                else:
                    idle_since = None
                time.sleep(5)
            else:
                raise TimeoutError("consolidation did not drain")
        finally:
            self.config_set(
                "memory.substrate.consolidation_max_buffer_lines", str(normal_threshold)
            )
        return {"buffer_before": before, "seconds": round(time.time() - start)}

    def concept_pages(self) -> dict[str, str]:
        root = self.workspace / "memory/concepts"
        return {
            str(p.relative_to(root).with_suffix("")): p.read_text(errors="replace")
            for p in root.rglob("*.md")
        }

    # ------------------------------------------------------------- asking

    def ask(self, conversation_key: str, question: str) -> str:
        """Send `question` as a new conversation turn; returns the user message id."""
        out = self.vellum(
            "message", self.name, "--conversation-key", conversation_key, question, timeout=300
        )
        m = re.search(r"id:\s*([0-9a-f-]{36})", out)
        if not m or re.search(r"message rejected", out, re.IGNORECASE):
            raise RuntimeError(f"message not accepted: {out[-300:]}")
        return m.group(1)

    def _mlflow(self, path: str, body: dict | None = None) -> dict:
        req = urllib.request.Request(
            self.mlflow_url + path,
            json.dumps(body).encode() if body is not None else None,
            {"Content-Type": "application/json"},
            method="POST" if body is not None else "GET",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read())

    def experiment_id(self) -> str:
        name = urllib.parse.quote(self.mlflow_experiment)
        return self._mlflow(f"/api/2.0/mlflow/experiments/get-by-name?experiment_name={name}")[
            "experiment"
        ]["experiment_id"]

    def wait_turn_trace(self, user_message_id: str, timeout_s: float = 900) -> dict:
        """The finished turn's MLflow trace (root + spans), found by its user message id."""
        exp = self.experiment_id()
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            found = self._mlflow(
                "/api/3.0/mlflow/traces/search",
                {
                    "locations": [
                        {"type": "MLFLOW_EXPERIMENT", "mlflow_experiment": {"experiment_id": exp}}
                    ],
                    "filter": f"tags.`vellum.user_message_id` = '{user_message_id}'",
                    "max_results": 1,
                },
            ).get("traces", [])
            if found:
                trace_id = found[0]["trace_id"]
                spans = self._mlflow(
                    f"/ajax-api/3.0/mlflow/get-trace-artifact?request_id={trace_id}"
                ).get("spans", [])
                return {"trace_id": trace_id, "spans": spans}
            time.sleep(5)
        raise TimeoutError(f"no turn trace for {user_message_id}")

    def injected_memory(self, conversation_id: str) -> list[dict]:
        """What memory v3 chose for the conversation's first turn: slug, section, lane."""
        with sqlite3.connect(f"file:{self.db('assistant-memory')}?mode=ro", uri=True) as con:
            row = con.execute(
                "SELECT candidates_json FROM memory_v3_pools WHERE conversation_id = ? "
                "ORDER BY turn LIMIT 1",
                (conversation_id,),
            ).fetchone()
        if not row:
            return []
        return [c for c in json.loads(row[0]) if c.get("chosen")]


def reply_text(trace: dict) -> str:
    """The final reply recorded on the turn trace's root span."""
    for span in trace["spans"]:
        if not span.get("parent_span_id"):
            outputs = (span.get("attributes") or {}).get("mlflow.spanOutputs")
            if outputs:
                value = json.loads(outputs) if isinstance(outputs, str) else outputs
                value = json.loads(value) if isinstance(value, str) else value
                reply = value.get("reply", "")
                return reply if isinstance(reply, str) else json.dumps(reply)
    return ""
