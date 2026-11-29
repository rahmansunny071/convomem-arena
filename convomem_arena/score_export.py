"""Judge a model's answers to exported rows: `context` mode with the official judges.

    python -m convomem_arena.score_export --rows <export>/changing_facts.jsonl \\
        --model-url http://127.0.0.1:8080/v1 --model default_model --out <scratch dir>/base

Each row from `convomem_arena.train_export` already holds the exact `context`-mode prompt. The model
under test answers it through any OpenAI-compatible `/chat/completions` endpoint (for example
`mlx_lm.server` serving a base model with or without a LoRA adapter), and the reply is graded with
the official ConvoMem judge for its category (`judge_client.judge_answer`, local Ollama by default).

Writes `<out>/replies.jsonl` (id, category, persona, sample, reply, right, error) and
`<out>/summary.json`:
per-category `n` (all rows), `right`, `errors` (no reply or no verdict) and `accuracy`, where
errors count as wrong (so `n` includes them, unlike `vellum_eval`'s summary). A `<think>` block in
a reply is dropped before judging, and replies are capped at `--max-tokens` (1024). Both endpoints must be on this machine (loopback), so scoring never reaches
a paid API, and the output folder must be outside this repository.

Replies are greedy by default. `--samples N --temperature T` asks for N replies per row at
temperature T instead (numbered by `sample`), each judged on its own, for example to build judged
preference pairs; the summary then counts every sample.
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

from convomem_arena.judge_client import ChatFn, JudgeEndpoint, chat, judge_answer
from convomem_arena.train_export import _inside_repo
from convomem_arena.vellum_eval.run import arena_version

SUMMARY_SCHEMA = 1
THINK_RE = re.compile(r"<think>.*?(</think>|$)", re.DOTALL)


def strip_think(reply: str) -> str:
    """Drop a reasoning block (`<think>...</think>`) so the judge grades the answer only."""
    return THINK_RE.sub("", reply).strip()


def model_chat(endpoint: JudgeEndpoint, prompt: str, max_tokens: int = 1024) -> str:
    """The model under test: one user message at the endpoint's temperature, room for the answer."""
    body = {
        "model": endpoint.model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": endpoint.temperature,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        endpoint.base_url.rstrip("/") + "/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=endpoint.timeout_s) as resp:
        return json.loads(resp.read())["choices"][0]["message"]["content"] or ""


def is_loopback(url: str) -> bool:
    return (urllib.parse.urlparse(url).hostname or "") in {"127.0.0.1", "localhost", "::1"}


def read_rows(paths: list[Path], limit: int | None = None) -> list[dict]:
    rows = []
    for path in paths:
        n = 0
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rows.append(json.loads(line))
            n += 1
            if limit is not None and n >= limit:
                break
    return rows


def score_rows(
    rows: list[dict],
    model: JudgeEndpoint,
    judge: JudgeEndpoint,
    chat_fn: ChatFn = chat,
    model_fn: ChatFn = model_chat,
    samples: int = 1,
) -> list[dict]:
    """`samples` results per row: the reply and the judge's verdict (None when a step failed).

    `model_fn` asks the model under test, `chat_fn` the judge.
    """
    results = []
    for i, (row, sample) in enumerate(((r, k) for r in rows for k in range(samples)), 1):
        out = {
            "id": row["id"],
            "category": row["category"],
            "persona": row.get("persona"),
            "sample": sample,
        }
        try:
            reply = strip_think(model_fn(model, row["prompt"]))
        except Exception as err:  # noqa: BLE001 - recorded per row
            out.update(reply="", right=None, error=f"model: {type(err).__name__}: {err}"[:300])
            results.append(out)
            continue
        verdict = judge_answer(
            judge,
            chat_fn,
            category=row["category"],
            evidence_count=row.get("evidence_count", 1),
            question=row["question"],
            answer=row["answer"],
            response=reply,
            evidence_messages=row.get("evidence_messages", []),
        )
        out.update(reply=reply, right=verdict.right)
        if verdict.error:
            out["error"] = f"judge: {verdict.error}"[:300]
        results.append(out)
        if i % 10 == 0:
            print(f"  scored {i}/{len(rows) * samples}", flush=True)
    return results


def summarize(results: list[dict], meta: dict) -> dict:
    per: dict[str, dict] = {}
    for r in results:
        row = per.setdefault(r["category"], {"n": 0, "right": 0, "errors": 0})
        row["n"] += 1
        if r.get("right") is None:
            row["errors"] += 1
        elif r["right"]:
            row["right"] += 1
    for row in per.values():
        row["accuracy"] = row["right"] / row["n"] if row["n"] else None
    n = sum(r["n"] for r in per.values())
    right = sum(r["right"] for r in per.values())
    return {
        "schema": SUMMARY_SCHEMA,
        "categories": per,
        "overall": {"n": n, "right": right, "accuracy": right / n if n else None},
        "convomem_arena_version": arena_version(),
        **meta,
    }


def main(
    argv: list[str] | None = None, chat_fn: ChatFn = chat, model_fn: ChatFn | None = None
) -> None:
    p = argparse.ArgumentParser(prog="convomem_arena.score_export")
    p.add_argument("--rows", nargs="+", required=True, help="train_export JSONL files")
    p.add_argument("--model-url", required=True, help="OpenAI-compatible endpoint of the model")
    p.add_argument("--model", required=True, help="model name the endpoint expects")
    p.add_argument("--judge-model", default="qwen3:30b-a3b")
    p.add_argument("--judge-url", default="http://127.0.0.1:11434/v1")
    p.add_argument("--limit", type=int, help="first N rows of each file")
    p.add_argument("--max-tokens", type=int, default=1024, help="reply length cap for the model")
    p.add_argument("--samples", type=int, default=1, help="replies per row (default 1)")
    p.add_argument("--temperature", type=float, default=0.0, help="model temperature (default 0)")
    p.add_argument("--out", required=True, help="output folder, outside this repository")
    args = p.parse_args(argv)
    if args.samples < 1:
        raise SystemExit("--samples must be at least 1")
    if args.samples > 1 and args.temperature <= 0:
        raise SystemExit("--samples above 1 needs --temperature above 0 (greedy replies repeat)")
    for name, url in (("--model-url", args.model_url), ("--judge-url", args.judge_url)):
        if not is_loopback(url):
            raise SystemExit(f"{name} must be a local (loopback) endpoint, got {url}")
    out = Path(args.out).expanduser()
    if _inside_repo(out):
        raise SystemExit(f"{out} is inside the convomem-arena checkout: write results elsewhere")
    paths = [Path(r).expanduser() for r in args.rows]
    missing = [str(x) for x in paths if not x.is_file()]
    if missing:
        raise SystemExit(f"no such rows file: {', '.join(missing)}")
    rows = read_rows(paths, args.limit)
    model = JudgeEndpoint(args.model_url, args.model, temperature=args.temperature)
    judge = JudgeEndpoint(args.judge_url, args.judge_model)
    started = time.time()
    if model_fn is None:

        def model_fn(endpoint: JudgeEndpoint, prompt: str) -> str:
            return model_chat(endpoint, prompt, args.max_tokens)

    results = score_rows(rows, model, judge, chat_fn, model_fn, args.samples)
    out.mkdir(parents=True, exist_ok=True)
    (out / "replies.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results), encoding="utf-8"
    )
    summary = summarize(
        results,
        {
            "model": args.model,
            "judge_model": args.judge_model,
            "rows": [x.name for x in paths],
            "limit": args.limit,
            "samples": args.samples,
            "temperature": args.temperature,
            "wall_seconds": round(time.time() - started),
        },
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    for cat, row in sorted(summary["categories"].items()):
        acc = "-" if row["accuracy"] is None else f"{row['accuracy']:.3f}"
        print(f"{cat:<22} {acc}  ({row['right']}/{row['n']}, {row['errors']} errors)")


if __name__ == "__main__":
    main()
