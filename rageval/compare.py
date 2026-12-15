"""Compare a candidate run against a baseline and decide whether it regressed.

A drop only counts as a regression when it is bigger than the allowed margin
AND a paired bootstrap says it is unlikely to be noise. That keeps CI from
failing on one unlucky question in a small eval set.
"""
from __future__ import annotations

import random

from .metrics import METRICS

DEFAULT_MAX_DROP = 0.02


def _paired(base: dict, cand: dict, metric: str) -> list[tuple[float, float]]:
    b = {r["id"]: r["scores"].get(metric) for r in base["results"]}
    pairs = []
    for r in cand["results"]:
        x, y = b.get(r["id"]), r["scores"].get(metric)
        if x is not None and y is not None:
            pairs.append((x, y))
    return pairs


def bootstrap_ci(pairs: list[tuple[float, float]], iters: int = 2000, seed: int = 7,
                 alpha: float = 0.05) -> tuple[float, float]:
    """Percentile CI for mean(candidate - baseline) by resampling questions."""
    if not pairs:
        return (0.0, 0.0)
    diffs = [y - x for x, y in pairs]
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(iters))
    lo = means[int(alpha / 2 * iters)]
    hi = means[min(iters - 1, int((1 - alpha / 2) * iters))]
    return (round(lo, 4), round(hi, 4))


def compare(base: dict, cand: dict, max_drop: float | dict[str, float] = DEFAULT_MAX_DROP,
            metrics: tuple[str, ...] = METRICS, seed: int = 7) -> dict:
    rows, regressions = [], []
    for m in metrics:
        pairs = _paired(base, cand, m)
        if not pairs:
            continue
        bm = sum(x for x, _ in pairs) / len(pairs)
        cm = sum(y for _, y in pairs) / len(pairs)
        delta = cm - bm
        lo, hi = bootstrap_ci(pairs, seed=seed)
        limit = max_drop.get(m, DEFAULT_MAX_DROP) if isinstance(max_drop, dict) else max_drop
        regressed = delta < -limit and hi < 0
        row = {"metric": m, "baseline": round(bm, 4), "candidate": round(cm, 4), "delta": round(delta, 4),
               "ci95": [lo, hi], "n": len(pairs), "max_drop": limit, "regressed": regressed}
        rows.append(row)
        if regressed:
            regressions.append(m)

    base_by = {r["id"]: r for r in base["results"]}
    worst = []
    for r in cand["results"]:
        b = base_by.get(r["id"])
        if not b:
            continue
        drops = {m: b["scores"][m] - r["scores"][m] for m in ("faithfulness", "answer_f1", "refusal_ok", "number_grounding")
                 if b["scores"].get(m) is not None and r["scores"].get(m) is not None
                 and b["scores"][m] - r["scores"][m] > 1e-9}
        if drops:
            worst.append({"id": r["id"], "drops": {k: round(v, 3) for k, v in drops.items()},
                          "unsupported": r["unsupported"], "invented_numbers": r["invented_numbers"]})
    worst.sort(key=lambda w: -sum(w["drops"].values()))
    return {"baseline": base.get("label"), "candidate": cand.get("label"), "metrics": rows,
            "regressions": regressions, "passed": not regressions, "worst_cases": worst[:10]}
