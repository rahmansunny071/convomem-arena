---
title: "Citation and license"
description: "How to cite ConvoMem, and the licenses that cover the dataset, this code and the ported parts."
---

# Citation and license

If you use this environment, please cite ConvoMem:

> ConvoMem, Salesforce AI Research, arXiv:2511.10523 (2025). Use the BibTeX from <https://arxiv.org/abs/2511.10523>.

| What | Source | License |
|---|---|---|
| Dataset | [Salesforce/ConvoMem](https://huggingface.co/datasets/Salesforce/ConvoMem) | **CC-BY-NC-4.0**: non-commercial use only |
| Code | this repository | **MIT** ([`LICENSE`](https://github.com/rahmansunny071/convomem-arena/blob/main/LICENSE)), except the row below |
| Judge prompts, answer prompt and mixing algorithm (`judges.py`, `CONTEXT_PROMPT` in `taskset.py`, `mix` and `format_context` in `data.py`) | copied or adapted from [SalesforceAIResearch/ConvoMem](https://github.com/SalesforceAIResearch/ConvoMem), with Salesforce's notice kept in each file | **Apache License 2.0** (full text in `convomem_arena/LICENSE-Apache-2.0.txt`; see [`NOTICE`](https://github.com/rahmansunny071/convomem-arena/blob/main/NOTICE)) |
