"""Run all metrics over an eval set and one RAG run."""
from __future__ import annotations

from datetime import datetime, timezone

from . import __version__
from .data import Case, RunRecord
from .judge import Judge, LexicalJudge
from .metrics import CaseResult, aggregate, score_case


def evaluate(cases: list[Case], run: dict[str, RunRecord], judge: Judge | None = None,
             label: str = "run") -> dict:
    judge = judge or LexicalJudge()
    results: list[CaseResult] = [score_case(c, run.get(c.id), judge) for c in cases]
    known = {c.id for c in cases}
    by_tag: dict[str, list[CaseResult]] = {}
    for r in results:
        for t in r.tags:
            by_tag.setdefault(t, []).append(r)
    lat = sorted(rec.latency_ms for rec in run.values() if rec.latency_ms is not None)
    return {
        "label": label,
        "tool": f"rageval {__version__}",
        "judge": judge.name,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "cases": len(cases),
        "missing_answers": sum(r.missing for r in results),
        "extra_answers": sorted(set(run) - known),
        "summary": aggregate(results),
        "by_tag": {t: aggregate(rs) for t, rs in sorted(by_tag.items())},
        "latency_ms_p50": lat[len(lat) // 2] if lat else None,
        "latency_ms_p95": lat[min(len(lat) - 1, int(len(lat) * 0.95))] if lat else None,
        "results": [
            {"id": r.id, "scores": r.scores, "unsupported": r.unsupported,
             "invented_numbers": r.invented_numbers, "missing": r.missing, "tags": list(r.tags)}
            for r in results
        ],
    }
