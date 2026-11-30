"""One persona as an ordered list of user turns with stable ids and evidence labels.

The history comes from `vellum_eval.plan.build_plan` (the same seeded mix of evidence and
filler conversations `vellum_eval` uses). Only `User` messages become turns: replay sends the
recorded user turns and observes the assistant's own replies.

A turn id is `<persona stem>/<conversation id>/<message index>`: it depends only on the data,
never on the seed or the order, so labels, caches and comparisons stay keyed to the same turn
when the stream parameters change.
"""

from __future__ import annotations

import hashlib

from pydantic import BaseModel, ConfigDict

from convomem_arena.data import HubSource, Source
from convomem_arena.text import norm
from convomem_arena.vellum_eval.plan import PlannedConversation, PlannedQuestion, build_plan


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Turn(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    persona_file: str
    conversation_id: str
    message_index: int  # index of the message in the original conversation
    position: int  # 0-based order in the stream
    text: str
    is_evidence: bool = False
    evidence_for: list[str] = []  # planned question ids this turn is evidence for
    # question id -> index of this turn among that question's evidence messages
    evidence_roles: dict[str, int] = {}


class StreamParams(BaseModel):
    model_config = ConfigDict(frozen=True)

    persona_file: str
    seed: int = 0
    categories: list[str] | None = None
    per_category: int = 2
    history_size: int = 24
    max_evidence: int = 2


class Stream(BaseModel):
    params: StreamParams
    dataset_revision: str
    turns: list[Turn]
    questions: list[PlannedQuestion]
    # question id -> evidence messages spoken only by the assistant (never replayed); these
    # questions are left out of the call/write labels
    unreplayable_evidence: dict[str, int] = {}
    # question id -> evidence messages that match no message of its evidence conversations
    unmatched_evidence: dict[str, int] = {}
    stream_hash: str

    @property
    def labelled_questions(self) -> list[PlannedQuestion]:
        """Questions whose evidence is all replayed: the ones call/write labels cover."""
        return [q for q in self.questions if q.id not in self.unreplayable_evidence]

    def counts(self) -> dict:
        """Counts only, never text."""
        return {
            "persona_file": self.params.persona_file,
            "turns": len(self.turns),
            "evidence_turns": sum(t.is_evidence for t in self.turns),
            "questions": len(self.questions),
            "labelled_questions": len(self.labelled_questions),
            "unreplayable_evidence": sum(self.unreplayable_evidence.values()),
            "unmatched_evidence": sum(self.unmatched_evidence.values()),
            "stream_hash": self.stream_hash,
        }


def persona_stem(persona_file: str) -> str:
    return persona_file.removesuffix(".json")


def turn_id(persona_file: str, conversation_id: str, message_index: int) -> str:
    return f"{persona_stem(persona_file)}/{conversation_id}/{message_index}"


def stream_hash(turns: list[Turn]) -> str:
    """sha256 over the ordered turn ids and the hashes of their text."""
    lines = "\n".join(f"{t.id}\t{text_sha256(t.text)}" for t in turns)
    return text_sha256(lines)


MIN_CONTAINMENT_WORDS = 3


def _match(evidence: str, texts: list[str]) -> list[int]:
    """Indexes of `texts` equal to `evidence` after `norm`; else, for evidence of at least
    `MIN_CONTAINMENT_WORDS` words, those containing it on word boundaries."""
    target = norm(evidence)
    if not target:
        return []
    normed = [norm(t) for t in texts]
    exact = [i for i, t in enumerate(normed) if t == target]
    if exact or len(target.split()) < MIN_CONTAINMENT_WORDS:
        return exact
    padded = f" {target} "
    return [i for i, t in enumerate(normed) if padded in f" {t} "]


def label_turns(
    history: list[PlannedConversation], questions: list[PlannedQuestion], persona_file: str
) -> tuple[list[Turn], dict[str, int], dict[str, int]]:
    """User turns in history order, labelled with the questions they are evidence for."""
    by_conversation = {p.id: p.conversation for p in history}
    roles: dict[str, dict[str, int]] = {}  # turn id -> question id -> evidence index
    unreplayable: dict[str, int] = {}
    unmatched: dict[str, int] = {}
    for q in questions:
        users: list[tuple[str, str]] = []  # (turn id, text)
        assistant: list[str] = []
        for cid in q.evidence_conversation_ids:
            conv = by_conversation.get(cid)
            for i, m in enumerate(conv.messages if conv else []):
                if m.speaker == "User":
                    users.append((turn_id(persona_file, cid, i), m.text))
                else:
                    assistant.append(m.text)
        user_texts = [text for _, text in users]
        for role, evidence in enumerate(q.evidence_messages):
            speaker = q.evidence_speakers[role] if role < len(q.evidence_speakers) else ""
            hits = _match(evidence, user_texts) if speaker != "Assistant" else []
            if hits:
                for i in hits:
                    roles.setdefault(users[i][0], {}).setdefault(q.id, role)
            elif speaker != "User" and _match(evidence, assistant):
                unreplayable[q.id] = unreplayable.get(q.id, 0) + 1
            else:
                unmatched[q.id] = unmatched.get(q.id, 0) + 1

    turns: list[Turn] = []
    for planned in history:
        for i, m in enumerate(planned.conversation.messages):
            if m.speaker != "User":
                continue
            tid = turn_id(persona_file, planned.id, i)
            labels = {q: r for q, r in roles.get(tid, {}).items() if q not in unreplayable}
            turns.append(
                Turn(
                    id=tid,
                    persona_file=persona_file,
                    conversation_id=planned.id,
                    message_index=i,
                    position=len(turns),
                    text=m.text,
                    is_evidence=bool(labels),
                    evidence_for=sorted(labels),
                    evidence_roles=labels,
                )
            )
    return turns, unreplayable, unmatched


def _require_ids(
    history: list[PlannedConversation], questions: list[PlannedQuestion], persona_file: str
) -> None:
    """A conversation without an `id` cannot give stable turn ids."""
    missing = sorted({q.id for q in questions if "" in q.evidence_conversation_ids})
    if missing or any(not p.id for p in history):
        where = f" (questions {', '.join(missing)})" if missing else ""
        raise ValueError(f"{persona_file}: a conversation has no id{where}; turn ids need one")


def load_stream(
    source: Source | None,
    persona_file: str,
    seed: int = 0,
    categories: list[str] | None = None,
    per_category: int = 2,
    history_size: int = 24,
    max_evidence: int = 2,
) -> Stream:
    """The replay stream of one persona; the same parameters always give the same stream."""
    source = source or HubSource()
    plan = build_plan(
        persona_file,
        per_category=per_category,
        history_size=history_size,
        seed=seed,
        categories=categories,
        max_evidence=max_evidence,
        now_ms=0,
        source=source,
    )
    _require_ids(plan.history, plan.questions, persona_file)
    if plan.conflicting_ids:
        raise ValueError(
            f"{persona_file}: evidence conversation ids repeat with different messages: "
            + ", ".join(plan.conflicting_ids)
        )
    turns, unreplayable, unmatched = label_turns(plan.history, plan.questions, persona_file)
    ids = [t.id for t in turns]
    if len(set(ids)) != len(ids):
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        raise ValueError(f"{persona_file}: duplicate turn ids: {', '.join(dupes)}")
    return Stream(
        params=StreamParams(
            persona_file=persona_file,
            seed=seed,
            categories=categories,
            per_category=per_category,
            history_size=history_size,
            max_evidence=max_evidence,
        ),
        dataset_revision=getattr(source, "revision", None) or "local",
        turns=turns,
        questions=plan.questions,
        unreplayable_evidence=unreplayable,
        unmatched_evidence=unmatched,
        stream_hash=stream_hash(turns),
    )
