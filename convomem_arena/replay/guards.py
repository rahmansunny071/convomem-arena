"""Guards that keep conversation text on this machine when a memory library runs in replay.

- `assert_allowed_endpoint`: a model or embedding endpoint must be loopback unless its host was
  allowed explicitly (`--allow-host`, recorded in `config.json`).
- `force_telemetry_off` / `assert_telemetry_off`: telemetry and tracing flags of the libraries a
  backend may use, set before any optional import and re-checked.
- `rollout_workdir`, `redirect_home`: a fresh working directory per run, and a home directory
  inside it so a library's default `~/.something` store cannot land outside the run.
- `import_optional`: a lazy, quiet import with a one-line error naming the extra to install.
- `check_forced_tool_choice`: does the endpoint honour a forced `tool_choice`?

Stdlib only. Nothing here imports an optional library.
"""

from __future__ import annotations

import contextlib
import importlib
import io
import ipaddress
import json
import os
import socket
import urllib.error
import urllib.parse
import urllib.request
import warnings
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

DEFAULT_CHECK_URL = "http://127.0.0.1:11434/v1"


class GuardError(ValueError):
    """A guard refused to continue. Never retried."""


Resolver = Callable[..., list]


def normalize_host(value: str) -> str:
    """Lower-case host without brackets, port or zone: `[::1]:80` and `::1` both give `::1`."""
    host = value.strip().lower()
    if host.startswith("["):
        host = host[1:].split("]", 1)[0]
    elif host.count(":") == 1:
        host = host.split(":", 1)[0]
    return host.split("%", 1)[0]


def _is_loopback_addr(addr: str) -> bool:
    try:
        ip = ipaddress.ip_address(addr.split("%", 1)[0])
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip.is_loopback


def assert_allowed_endpoint(
    url: str, allow_hosts: Iterable[str] = (), *, resolve: Resolver = socket.getaddrinfo
) -> None:
    """Raise `GuardError` unless `url` is http(s) on loopback or on an allowed host.

    Every address the host resolves to must be loopback; a resolver failure is a refusal.
    User info (`http://127.0.0.1@example.com`) is refused outright."""
    try:
        parts = urllib.parse.urlsplit(url)
        parts.port  # noqa: B018 - raises ValueError on a bad port
    except ValueError:
        raise GuardError("endpoint is not a valid URL") from None
    if parts.scheme not in ("http", "https"):
        raise GuardError(f"endpoint must be http or https, got {parts.scheme or 'no scheme'!r}")
    if "@" in parts.netloc:
        raise GuardError("endpoint must not contain user info")
    host = normalize_host(parts.hostname or "")
    if not host:
        raise GuardError("endpoint has no host")
    if host in {normalize_host(h) for h in allow_hosts}:
        return
    try:
        addresses = [host] if _is_ip(host) else [i[4][0] for i in resolve(host, None)]
    except OSError:
        raise GuardError(f"endpoint host {host!r} could not be resolved") from None
    if not addresses or not all(_is_loopback_addr(a) for a in addresses):
        raise GuardError(
            f"endpoint host {host!r} is not a loopback address; conversation text stays on this "
            f"machine unless you pass --allow-host {host}"
        )


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return False
    return True


# Name -> the value that means off.
TELEMETRY_FLAGS: dict[str, str] = {
    "MEM0_TELEMETRY": "False",
    "ANONYMIZED_TELEMETRY": "False",
    "LANGSMITH_TRACING": "false",
    "LANGCHAIN_TRACING_V2": "false",
    "DO_NOT_TRACK": "1",
}


def force_telemetry_off() -> None:
    os.environ.update(TELEMETRY_FLAGS)


def assert_telemetry_off() -> None:
    for name, off in TELEMETRY_FLAGS.items():
        if os.environ.get(name, "").strip().lower() != off.lower():
            raise GuardError(f"telemetry flag {name} is not {off}; refusing to start")


def check_fresh_workdir(run_dir: str | Path) -> None:
    """A new run's `work/` must be absent or empty."""
    work = Path(run_dir) / "work"
    if work.exists() and any(work.iterdir()):
        raise GuardError(f"{work} is not empty; a new run needs a fresh working directory")


def rollout_workdir(run_dir: str | Path, resumed: bool) -> Path:
    """`<run_dir>/work`, created. A run is one persona and `RunDir.create` refuses an existing
    run, so two rollouts never share a path; a new run also refuses a non-empty directory."""
    if not resumed:
        check_fresh_workdir(run_dir)
    work = Path(run_dir) / "work"
    work.mkdir(parents=True, exist_ok=True)
    return work


_HOME_VARS = ("HOME", "XDG_DATA_HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME")


@contextlib.contextmanager
def redirect_home(workdir: str | Path) -> Iterator[Path]:
    """Point HOME and the XDG directories into `<workdir>/.home`, then restore them."""
    home = Path(workdir) / ".home"
    for sub in ("", ".local/share", ".config", ".cache"):
        (home / sub).mkdir(parents=True, exist_ok=True)
    values = {
        "HOME": home,
        "XDG_DATA_HOME": home / ".local/share",
        "XDG_CONFIG_HOME": home / ".config",
        "XDG_CACHE_HOME": home / ".cache",
    }
    saved = {k: os.environ.get(k) for k in _HOME_VARS}
    os.environ.update({k: str(v) for k, v in values.items()})
    try:
        yield home
    finally:
        for k, old in saved.items():
            if old is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old


def assert_inside(path: str | Path, workdir: str | Path) -> Path:
    resolved = Path(path).resolve()
    if not resolved.is_relative_to(Path(workdir).resolve()):
        raise GuardError("a backend path must stay inside the run's working directory")
    return resolved


def import_optional(name: str, extra: str) -> ModuleType:
    """Import `name` with telemetry forced off first and its import noise captured."""
    force_telemetry_off()
    sink = io.StringIO()
    try:
        with (
            contextlib.redirect_stdout(sink),
            contextlib.redirect_stderr(sink),
            warnings.catch_warnings(),
        ):
            warnings.simplefilter("ignore")
            return importlib.import_module(name)
    except ImportError:
        raise GuardError(
            f"{name} is not installed; install the extra: pip install 'convomem-arena[{extra}]'"
        ) from None


TOOL_NAME = "record_check"


@dataclass(frozen=True)
class ToolChoiceResult:
    ok: bool
    message: str


Post = Callable[[str, dict, dict, float], dict]


def _post(url: str, body: dict, headers: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, json.dumps(body).encode(), headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def check_forced_tool_choice(
    base_url: str,
    model: str,
    api_key_var: str | None = None,
    allow_hosts: Iterable[str] = (),
    *,
    timeout: float = 120.0,
    post: Post = _post,
) -> ToolChoiceResult:
    """Force one tool and check the reply holds exactly that tool call with JSON arguments."""
    assert_allowed_endpoint(base_url, allow_hosts)
    headers = {"Content-Type": "application/json"}
    if api_key_var:
        if api_key_var not in os.environ:
            raise GuardError(f"{api_key_var} is not set")
        headers["Authorization"] = f"Bearer {os.environ[api_key_var]}"
    body = {
        "model": model,
        "messages": [{"role": "user", "content": "Record the value 1."}],
        "temperature": 0,
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": TOOL_NAME,
                    "description": "Record a value.",
                    "parameters": {
                        "type": "object",
                        "properties": {"value": {"type": "integer"}},
                        "required": ["value"],
                    },
                },
            }
        ],
        "tool_choice": {"type": "function", "function": {"name": TOOL_NAME}},
    }
    try:
        data = post(base_url.rstrip("/") + "/chat/completions", body, headers, timeout)
        calls = data["choices"][0]["message"].get("tool_calls") or []
    except (urllib.error.URLError, TimeoutError, OSError) as err:
        return ToolChoiceResult(False, f"request failed: {type(err).__name__}")
    except (KeyError, IndexError, TypeError, AttributeError, json.JSONDecodeError):
        return ToolChoiceResult(False, "malformed chat response")
    hint = "the endpoint may ignore a forced tool_choice; pick a server or model that honours it"
    if len(calls) != 1:
        return ToolChoiceResult(False, f"expected exactly 1 tool call, got {len(calls)}; {hint}")
    try:
        function = calls[0]["function"]
        name = function["name"]
        json.loads(function["arguments"])
    except (KeyError, TypeError, json.JSONDecodeError):
        return ToolChoiceResult(False, f"the tool call is malformed; {hint}")
    if name != TOOL_NAME:
        return ToolChoiceResult(False, f"the endpoint called {name!r}, not {TOOL_NAME!r}; {hint}")
    return ToolChoiceResult(True, "the endpoint honours a forced tool_choice")


_CHECKED: dict[tuple[str, str], ToolChoiceResult] = {}


def require_forced_tool_choice(
    base_url: str, model: str, api_key_var: str | None = None, allow_hosts: Iterable[str] = ()
) -> None:
    """For a backend that needs forcing: check once per process and endpoint, raise if it fails."""
    key = (base_url, model)
    if key not in _CHECKED:
        _CHECKED[key] = check_forced_tool_choice(base_url, model, api_key_var, allow_hosts)
    if not _CHECKED[key].ok:
        raise GuardError(f"{base_url}: {_CHECKED[key].message}")
