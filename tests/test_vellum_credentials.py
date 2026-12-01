"""`--credential`: vault fields stored again after every restore. No Vellum, no real secrets."""

import subprocess
from pathlib import Path

import pytest

from convomem_arena.vellum_eval import run as run_mod
from convomem_arena.vellum_eval.instance import CredentialError, CredentialFile, VellumInstance

FAKE = "fake-token-value-123"


def secret(tmp_path: Path, mode: int = 0o600, text: str = FAKE + "\n") -> Path:
    path = tmp_path / "token"
    path.write_text(text)
    path.chmod(mode)
    return path


def test_parse_and_read(tmp_path):
    cred = CredentialFile.parse(f"acp:claude_oauth_token={secret(tmp_path)}")
    assert (cred.service, cred.field) == ("acp", "claude_oauth_token")
    assert cred.read() == FAKE
    assert CredentialFile.parse("a:b=~/x").path == Path.home() / "x"


@pytest.mark.parametrize("spec", ["acp=f", "acp:=f", ":f=x", "acp:f", "acp:f="])
def test_parse_refuses_bad_specs(spec):
    with pytest.raises(CredentialError, match="SERVICE:FIELD=FILE"):
        CredentialFile.parse(spec)


def test_read_refuses_open_missing_and_empty_files(tmp_path):
    with pytest.raises(CredentialError, match="chmod 600"):
        CredentialFile("a", "b", secret(tmp_path, 0o644)).read()
    with pytest.raises(CredentialError, match="empty"):
        CredentialFile("a", "b", secret(tmp_path, 0o600, "\n")).read()
    with pytest.raises(CredentialError):
        CredentialFile("a", "b", tmp_path / "missing").read()


def test_parse_credentials_checks_files_and_duplicates(tmp_path):
    path = secret(tmp_path)
    assert len(run_mod.parse_credentials([f"a:b={path}"])) == 1
    with pytest.raises(CredentialError, match="twice"):
        run_mod.parse_credentials([f"a:b={path}", f"a:b={path}"])
    with pytest.raises(CredentialError):
        run_mod.parse_credentials([f"a:b={tmp_path / 'missing'}"])


def test_store_keeps_the_value_out_of_the_log_and_errors(monkeypatch, tmp_path):
    inst = VellumInstance(
        "a", Path("/src"), credential_files=[CredentialFile("acp", "tok", secret(tmp_path))]
    )
    seen = []

    def fake_run(argv, **kw):
        seen.append(argv)
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    inst.store_credentials()
    assert seen[0][2:] == ["credentials", "set", "--service", "acp", "--field", "tok", FAKE]
    assert FAKE not in " ".join(inst.log)

    def failing(argv, **kw):
        return subprocess.CompletedProcess(argv, 1, "", f"bad value {FAKE}")

    monkeypatch.setattr(subprocess, "run", failing)
    with pytest.raises(RuntimeError) as err:
        inst.store_credentials()
    assert FAKE not in str(err.value) and "***" in str(err.value)


def test_restore_stores_credentials_before_the_worker_restarts(monkeypatch, tmp_path):
    inst = VellumInstance("a", Path("/src"))
    monkeypatch.setattr(VellumInstance, "workspace", property(lambda self: tmp_path))
    calls = []
    monkeypatch.setattr(inst, "vellum", lambda *a, **kw: calls.append("restore") or "")
    monkeypatch.setattr(inst, "wait_healthy", lambda: calls.append("healthy"))
    monkeypatch.setattr(inst, "store_credentials", lambda: calls.append("credentials"))
    monkeypatch.setattr(inst, "_settle", lambda: calls.append("settle"))
    monkeypatch.setattr(inst, "restart_memory_worker", lambda: calls.append("worker"))
    inst.restore(Path("/b/x.vbundle"))
    assert calls == ["settle", "restore", "healthy", "credentials", "worker"]


def test_cli_refuses_an_open_credential_file(tmp_path):
    path = secret(tmp_path, 0o644)
    with pytest.raises(SystemExit, match="chmod 600"):
        run_mod.main(["--source", "/src", "--instance", "a", "--credential", f"acp:tok={path}"])


def test_store_timeout_keeps_the_value_out(monkeypatch, tmp_path):
    inst = VellumInstance(
        "a", Path("/src"), credential_files=[CredentialFile("acp", "tok", secret(tmp_path))]
    )

    def hang(argv, **kw):
        raise subprocess.TimeoutExpired(argv, 120)

    monkeypatch.setattr(subprocess, "run", hang)
    with pytest.raises(RuntimeError) as err:
        inst.store_credentials()
    assert "timed out" in str(err.value) and FAKE not in str(err.value)
    assert err.value.__cause__ is None and err.value.__suppress_context__
