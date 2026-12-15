"""Markdown and JSON reports."""
from __future__ import annotations

import json

LABELS = {
    "context_recall": "Context recall", "context_precision": "Context precision", "mrr": "MRR",
    "faithfulness": "Faithfulness", "answer_f1": "Answer F1", "number_grounding": "Number grounding",
    "citation_validity": "Citation validity", "refusal_ok": "Correct refusals",
}


def _fmt(v) -> str:
    return "n/a" if v is None else f"{v:.3f}"


def eval_markdown(ev: dict) -> str:
    out = [f"# RAG evaluation: {ev['label']}", "",
           f"{ev['cases']} questions, judge: {ev['judge']}, missing answers: {ev['missing_answers']}", "",
           "| Metric | Mean | n |", "|---|---:|---:|"]
    for m, v in ev["summary"].items():
        out.append(f"| {LABELS.get(m, m)} | {_fmt(v['mean'])} | {v['n']} |")
    bad = [r for r in ev["results"] if r["unsupported"] or r["invented_numbers"] or r["missing"]]
    if bad:
        out += ["", "## Questions to look at", ""]
        for r in bad:
            bits = []
            if r["missing"]:
                bits.append("no answer in the run")
            if r["invented_numbers"]:
                bits.append("numbers not in any context: " + ", ".join(r["invented_numbers"]))
            for c in r["unsupported"]:
                bits.append(f"unsupported: \"{c}\"")
            out.append(f"- **{r['id']}**: " + "; ".join(bits))
    return "\n".join(out) + "\n"


def compare_markdown(cmp: dict) -> str:
    status = "PASS" if cmp["passed"] else "FAIL: " + ", ".join(LABELS.get(m, m) for m in cmp["regressions"])
    out = [f"# RAG regression check: {cmp['candidate']} vs {cmp['baseline']}", "", f"**{status}**", "",
           "| Metric | Baseline | Candidate | Delta | 95% CI | Allowed drop | |", "|---|---:|---:|---:|---|---:|---|"]
    for r in cmp["metrics"]:
        flag = "regressed" if r["regressed"] else ""
        out.append(f"| {LABELS.get(r['metric'], r['metric'])} | {r['baseline']:.3f} | {r['candidate']:.3f} | "
                   f"{r['delta']:+.3f} | [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}] | {r['max_drop']:.2f} | {flag} |")
    if cmp["worst_cases"]:
        out += ["", "## Biggest per-question drops", ""]
        for w in cmp["worst_cases"]:
            d = ", ".join(f"{LABELS.get(k, k)} -{v:.2f}" for k, v in w["drops"].items())
            extra = ""
            if w["invented_numbers"]:
                extra = f" (numbers not in context: {', '.join(w['invented_numbers'])})"
            out.append(f"- **{w['id']}**: {d}{extra}")
    return "\n".join(out) + "\n"


def write_json(obj: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2)
        fh.write("\n")
