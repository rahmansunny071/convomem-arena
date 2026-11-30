---
title: "Worked example: evaluate a small model on your own dataset"
description: "Build a small ConvoMem dataset with pensieve-traces, then evaluate qwen3:4b on it in context mode with a local Ollama model, and read the results."
---

# Worked example: evaluate a small model on your own dataset

This walkthrough evaluates a small local model on a dataset you build yourself, end to end, in about 15 minutes:

1. Build a small ConvoMem dataset from four synthetic claude.ai chats with [pensieve-traces](https://github.com/rahmansunny071/pensieve-traces).
2. Evaluate `qwen3:4b` on it in `context` mode, with the full conversations in the prompt.
3. Read the answers and scores.

## 1. Build the dataset with pensieve-traces first

Follow the pensieve-traces [worked example](https://rahmansunny071.github.io/pensieve-traces/guides/worked-example/). It ends with a dataset in `~/convomem-sanity/dataset` and a check that prints `ok`. This page assumes that path.

If you used its Claude adapter (`claude_cli_adapter.py`, on `http://127.0.0.1:18765/v1`), keep it running: step 3 uses it as the judge.

## 2. Install convomem-arena and a small model

```bash
git clone https://github.com/rahmansunny071/convomem-arena.git
cd convomem-arena
uv venv --python 3.12
uv pip install -e ".[dev]"

ollama pull qwen3:4b        # about 2.5 GB
```

Reading a local dataset (`--env.taskset.local-root`) needs convomem-arena from `main`, or a release after 0.1.5.

Check that the tasks load. This makes no model calls:

```bash
uv run vf-validate convomem-arena -n 21 --only-setup --runtime.type subprocess \
  --taskset.local-root ~/convomem-sanity/dataset --taskset.context-sizes 4
```

The JSON summary should end with `"valid": 21` and `"valid_rate": 1.0`. The number is the dataset's item count: use your own count from the build, here and in `-n` below.

You can also run the data-quality check:

```bash
uv run python -m convomem_arena.data_check --local ~/convomem-sanity/dataset \
  --items-per-file 1000 --out ~/convomem-sanity/data-check
```

`~/convomem-sanity/data-check/report.md` should say `Items with no flags: 21/21.` (see [Data quality](../quality/data-quality.md)).

## 3. Run the evaluation

The agent is `qwen3:4b` on Ollama. The answers go to a judge. Pick one of these judges:

**Claude, through the pensieve-traces adapter (recommended).** This is the strongest judge here at no API cost:

```bash
export OLLAMA_FAKE_KEY=unused   # ignored by Ollama and the adapter; vf-run just needs it set

uv run vf-run convomem-arena -n 21 -r 1 -m qwen3:4b \
  --client.base-url http://127.0.0.1:11434/v1 --client.api-key-var OLLAMA_FAKE_KEY \
  --env.agent.harness.id null --env.agent.runtime.type subprocess \
  --env.taskset.local-root ~/convomem-sanity/dataset --env.taskset.context-sizes 4 \
  --env.taskset.task.judge.base-url http://127.0.0.1:18765/v1 \
  --env.taskset.task.judge.api-key-var OLLAMA_FAKE_KEY \
  --env.taskset.task.judge.model claude-sonnet \
  -o ~/convomem-sanity/eval
```

**Fully local.** Point the judge at Ollama too: `--env.taskset.task.judge.base-url http://127.0.0.1:11434/v1 --env.taskset.task.judge.model qwen3:4b`. A 4B model judging its own answers is weak, so treat the score as a smoke test. Another option is `--env.taskset.task.fact-scoring exact_match`, which grades the three fact categories with no judge call at all (see [Scoring](../concepts/scoring.md#exact-match-for-fact-categories)).

`--env.taskset.context-sizes 4` asks for histories of four conversations. This dataset has no filler conversations, because pensieve-traces only puts chats that are evidence for no item there, and all four chats are evidence. So each task holds only its own one or two evidence chats.

It takes about 4 minutes on a laptop. The log ends like this:

```text
18:03:32    INFO rollout done: id=531966f8... task=20 reward=0.000 turns=1 stop=agent_completed
18:03:50    INFO rollout done: id=c0d0031a... task=17 reward=1.000 turns=1 stop=agent_completed
18:03:50    INFO interception down: url=http://127.0.0.1:50661
21/21 episodes ok, mean reward 0.857: /Users/you/convomem-sanity/eval/convomem-arena--qwen3:4b--null--b7a667fa
```

When you're done, unload the model: `ollama stop qwen3:4b`. Then stop the adapter with Ctrl-C.

## 4. Read the results

The run writes `traces.jsonl`, one episode per line (field reference: [Reading results](reading-results.md)). This prints each question, the gold answer, the model's answer and the verdict, then a score per category:

```bash
python3 - ~/convomem-sanity/eval/*/traces.jsonl <<'EOF'
import collections, json, sys

acc = collections.defaultdict(list)
for line in open(sys.argv[1]):
    ep = json.loads(line)
    d, t = ep["task"]["data"], ep["traces"][0]
    score = t["rewards"]["correct"]["score"]
    reply = [n["message"]["content"] for n in t["nodes"] if n["message"]["role"] == "assistant"][-1]
    acc[d["category"]].append(score)
    print(f"[{'RIGHT' if score else 'WRONG'}] {d['category']}: {d['question']}")
    print(f"    gold:  {d['answer'][:110]}")
    reply = " ".join(reply.split())
    print(f"    model: {reply[:110]}")
print()
for cat, xs in sorted(acc.items()):
    print(f"{cat:<22} {sum(xs):.0f}/{len(xs)}")
total = [x for xs in acc.values() for x in xs]
print(f"{'all':<22} {sum(total):.0f}/{len(total)}")
EOF
```

Expected output (trimmed):

```text
[RIGHT] user_facts: I asked you earlier for ideas on what to test for our newsletter. What problem with its performance had I described?
    gold:  You said your newsletter's open rates were flat.
    model: Based on the conversation, the problem with the newsletter's performance that the User described earlier is **
[RIGHT] abstention: Under the new shipping contract I finalized for bulk orders over 15 lbs, what per-shipment rate did I agree to with UPS Ground?
    gold:  There is no information in prior conversations to answer this question
    model: Based solely on the provided conversation, **the per-shipment rate for bulk orders over 15 lbs with UPS Ground
[RIGHT] assistant_facts: In the shipping FAQ text you drafted, which carrier and service did you say would be used for orders over 15 lbs, and which for smaller orders?
    gold:  Orders over 15 lbs ship via UPS Ground, and smaller orders ship via USPS Priority Mail.
    model: In the shipping FAQ text you drafted: - Orders over 15 lbs use **UPS Ground**. - Smaller orders use **USPS Pri
[WRONG] preferences: Can you recommend some tools for keeping my everyday tasks and notes organized?
    gold:  The user would prefer recommendations for simple, effective tools chosen for their core functionality and reli
    model: Based on your preference for raw functionality and reliability without a flashy UI (as you emphasized in the c
...

abstention             4/4
assistant_facts        4/4
changing_facts         1/1
implicit_connections   4/5
preferences            0/1
user_facts             5/6
all                    18/21
```

Your questions and scores will differ, because the dataset build is not deterministic. What to look for:

- **Every category is present.** If one is missing, the build dropped its candidates. `build_manifest.json` in the dataset folder shows why.
- **The misses are worth reading.** In the run above, `user_facts` missed a two-part question: the model named the materials but not what each one is made from. The `preferences` and `implicit_connections` misses come from rubric-graded requests, where the judge holds the reply to every point of the rubric.
- **This is a smoke test, not a benchmark.** It has four chats, no distractors and one rollout per task. For a real measurement, build from a larger export and use larger `context-sizes` ([Running evaluations](running-evaluations.md)).
