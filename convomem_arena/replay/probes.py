"""End-of-run probes: ask the memory backend each planned question after the last turn.

The harness is not involved: each question goes to `backend.search(question, k)` (read-only) and
the ids it returns are written to `probes.jsonl`, with the store's final contents in
`snapshot.json`. Whether the retrieved text covers the answer is decided at rescore time, so
`--coverage` can change without a new run. Both files hold text derived from ConvoMem rows and
stay in the run directory.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from convomem_arena.replay.stream import Stream
from convomem_arena.replay.trace import ProbeRow, RunDir

if TYPE_CHECKING:
    from convomem_arena.replay.backends.base import MemoryBackend


def write_probes(run: RunDir, stream: Stream, backend: MemoryBackend, k: int) -> list[ProbeRow]:
    """Probe every labelled question and write `probes.jsonl` and `snapshot.json`."""
    rows = []
    for q in stream.labelled_questions:
        try:
            ids = [h.item.id for h in backend.search(q.question, k)]
            rows.append(ProbeRow(question_id=q.id, k=k, hit_ids=ids))
        except Exception as err:  # noqa: BLE001 - a failed probe is recorded, never fatal
            rows.append(ProbeRow(question_id=q.id, k=k, error=type(err).__name__))
    run.write_probes(rows, [(i.id, i.text) for i in backend.snapshot()])
    return rows
