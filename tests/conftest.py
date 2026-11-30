import pytest

from convomem_arena.replay.guards import TELEMETRY_FLAGS


@pytest.fixture(autouse=True)
def _restore_telemetry_flags(monkeypatch):
    """`force_telemetry_off()` writes os.environ; monkeypatch puts every flag back afterwards."""
    for name in TELEMETRY_FLAGS:
        monkeypatch.delenv(name, raising=False)
