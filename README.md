# rageval

Regression tests for RAG (retrieval-augmented generation) systems. Score every answer for faithfulness to the retrieved text, retrieval quality and correct refusals, then compare a new version against the last good one and fail CI only when the drop is real.

## The problem

Teams that ship a document Q&A bot or a help-centre assistant change something every week: the chunk size, the embedding model, the prompt, the LLM. Each change can quietly make answers worse. Typical failures:

- the retriever stops finding the right passage, so the model answers from memory;
- the model invents a price, a date or a limit that is not in any document;
- a new prompt makes the bot answer questions it should refuse ("Do you ship to Canada?" when nothing says so).

Spot-checking a few questions by hand doesn't catch these, and a single "accuracy" number doesn't say what broke. Teams need a repeatable test that runs on every change and explains its verdict.

## What it does

1. **Reads** an eval set (`cases.jsonl`: question, reference answer, ids of the passages that contain the answer, optional tags) and a run (`run.jsonl`: the system's answer plus the contexts it retrieved, in order). Questions with `"reference": null` are *unanswerable* and the correct behaviour is to refuse.
2. **Scores each question** (all 0 to 1, higher is better):

   | Metric | What it checks |
   |---|---|
   | Context recall | share of the gold passages that were retrieved |
   | Context precision | share of retrieved passages that are gold |
   | MRR | how high the first gold passage ranks |
   | Faithfulness | share of answer sentences supported by a retrieved passage |
   | Answer F1 | token overlap with the reference answer |
   | Number grounding | every number in the answer appears in a retrieved passage (or the question) |
   | Citation validity | `[n]` citations point at a passage that was actually retrieved |
   | Correct refusals | refuses exactly when the question is unanswerable |

   A question missing from the run scores 0, not "skipped", so a crash can't improve your numbers.
3. **Judges claims** with a deterministic lexical judge by default (content-word coverage from a single passage, with strict number matching), or with any OpenAI-compatible LLM via `--judge llm`. LLM replies are checked strictly: wrong JSON, a wrong claim count, or a "supported" verdict that cites a passage that wasn't retrieved all fall back to the lexical verdict instead of passing. Passages are wrapped as untrusted data in the prompt.
4. **Compares runs** with a paired bootstrap over questions (seeded, 2,000 resamples). A metric only *regresses* when the drop is larger than the allowed margin **and** the 95% interval is entirely below zero, so one noisy question in a small set doesn't break the build.
5. **Reports** per-tag breakdowns, p50/p95 latency, the questions to look at, and the biggest per-question drops, as Markdown and JSON. Exit code 1 on a regression or a breached floor, 2 on bad input.

## Quick start

```bash
pip install -e ".[dev]"
pytest -q

# score two versions of your system and compare them
rageval eval --cases cases.jsonl --run run_v1.jsonl --label v1 --out v1.json --md v1.md
rageval eval --cases cases.jsonl --run run_v2.jsonl --label v2 --out v2.json --min faithfulness=0.9
rageval compare v1.json v2.json --max-drop 0.02 --max-drop-for answer_f1=0.05 --md compare.md
```

Run the demo (all data invented, for a fictional bike shop's help centre):

```bash
python -m rageval.demo demo
```

The candidate run simulates a cheaper retriever plus a prompt that answers instead of refusing. rageval flags it and exits 1. See [examples/compare.md](examples/compare.md): faithfulness falls from 1.00 to 0.60, and the report names the questions where the bot invented a price (q03, q05), a warranty term (q07) and a payment plan (q09), or answered when it should have refused (q11, q12).

### Input format

```json
{"id": "q03", "question": "How much does express shipping cost?", "reference": "Express shipping costs 19 euros.", "gold_contexts": ["shipping"], "tags": ["orders"]}
{"id": "q11", "question": "Do you ship to Canada?", "reference": null, "gold_contexts": [], "tags": ["unanswerable"]}
```

```json
{"id": "q03", "answer": "Express shipping costs 19 euros [1].", "contexts": [{"id": "shipping", "text": "..."}], "latency_ms": 420}
```

### LLM judge

```bash
export RAGEVAL_LLM_BASE_URL=https://your-endpoint/v1 RAGEVAL_LLM_MODEL=your-model RAGEVAL_LLM_API_KEY=...
rageval eval --judge llm --cases cases.jsonl --run run.jsonl --out r.json
```

### In GitHub Actions

```yaml
- run: python my_rag.py --questions eval/cases.jsonl --out run.jsonl
- run: rageval eval --cases eval/cases.jsonl --run run.jsonl --out candidate.json --md candidate.md
- run: rageval compare eval/baseline.json candidate.json --md compare.md
```

## Design choices

- **Lexical judge by default.** It's free, deterministic and fast, so it can run on every push. It's deliberately strict about numbers, because an invented price or limit does the most harm. The LLM judge is there for nuance, and can't make a run look better when it fails.
- **Significance, not just thresholds.** On 50-200 questions a single flaky answer moves a mean by 1-2 points. A paired bootstrap tells real regressions from noise, and the per-metric allowance lets you be stricter on faithfulness than on F1.
- **Refusals are a metric.** Answering an unanswerable question is a failure, not a bonus.
- **No dependencies.** Standard library only, so it fits any pipeline.

## Limits

- Lexical support is a proxy: a sentence can reuse the passage's words and still change the meaning (for example, by adding "not"). Use `--judge llm` or review the "questions to look at" list for high-stakes sets.
- Answer F1 rewards wording close to the reference; keep references short and factual.

## License

MIT
