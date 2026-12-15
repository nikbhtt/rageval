"""Per-question metrics. Every metric is in 0..1, higher is better, or None when it does not apply."""
from __future__ import annotations

from dataclasses import dataclass, field

from .data import Case, RunRecord
from .judge import Judge
from .text import citations, is_refusal, numbers, sentences, strip_citations, token_f1

METRICS = (
    "context_recall", "context_precision", "mrr", "faithfulness",
    "answer_f1", "number_grounding", "citation_validity", "refusal_ok",
)


@dataclass
class CaseResult:
    id: str
    scores: dict[str, float | None]
    unsupported: list[str] = field(default_factory=list)
    invented_numbers: list[str] = field(default_factory=list)
    missing: bool = False
    tags: tuple[str, ...] = ()


def score_case(case: Case, rec: RunRecord | None, judge: Judge) -> CaseResult:
    if rec is None:
        # A question the system never answered counts as a failure, not as "skipped".
        s = {m: 0.0 for m in METRICS}
        s["citation_validity"] = None
        if not case.answerable:
            s.update(context_recall=None, context_precision=None, mrr=None, answer_f1=None)
        return CaseResult(case.id, s, missing=True, tags=case.tags)

    ids = [c.id for c in rec.contexts]
    gold = set(case.gold_contexts)
    s: dict[str, float | None] = {}
    if case.answerable:
        s["context_recall"] = len(gold & set(ids)) / len(gold)
        s["context_precision"] = (sum(i in gold for i in ids) / len(ids)) if ids else 0.0
        first = next((r for r, i in enumerate(ids, 1) if i in gold), None)
        s["mrr"] = 1.0 / first if first else 0.0
    else:
        s["context_recall"] = s["context_precision"] = s["mrr"] = None

    refused = is_refusal(rec.answer)
    s["refusal_ok"] = 1.0 if refused == (not case.answerable) else 0.0

    unsupported: list[str] = []
    claims = [] if refused else sentences(rec.answer)
    if claims:
        verdicts = judge.judge(case.question, claims, rec.contexts)
        unsupported = [c for c, v in zip(claims, verdicts) if not v.supported]
        s["faithfulness"] = 1 - len(unsupported) / len(claims)
    else:
        s["faithfulness"] = None

    ctx_nums: set[str] = set()
    for c in rec.contexts:
        ctx_nums |= numbers(c.text)
    invented = sorted(numbers(strip_citations(rec.answer)) - ctx_nums - numbers(case.question))
    s["number_grounding"] = 0.0 if invented else 1.0

    cites = citations(rec.answer)
    s["citation_validity"] = (sum(1 <= n <= len(ids) for n in cites) / len(cites)) if cites else None
    s["answer_f1"] = token_f1(rec.answer, case.reference) if case.answerable and not refused else (0.0 if case.answerable else None)
    return CaseResult(case.id, s, unsupported, invented, tags=case.tags)


def aggregate(results: list[CaseResult]) -> dict[str, dict]:
    out = {}
    for m in METRICS:
        vals = [r.scores[m] for r in results if r.scores.get(m) is not None]
        out[m] = {"mean": round(sum(vals) / len(vals), 4) if vals else None, "n": len(vals)}
    return out
