from __future__ import annotations

import argparse
import json
import os
import sys

from .compare import DEFAULT_MAX_DROP, compare
from .data import DataError, load_cases, load_run
from .evaluate import evaluate
from .judge import LexicalJudge, LLMJudge
from .metrics import METRICS
from .report import compare_markdown, eval_markdown, write_json


def _judge(args):
    if args.judge == "llm":
        base = os.environ.get("RAGEVAL_LLM_BASE_URL")
        model = os.environ.get("RAGEVAL_LLM_MODEL")
        if not base or not model:
            raise DataError("--judge llm needs RAGEVAL_LLM_BASE_URL and RAGEVAL_LLM_MODEL")
        return LLMJudge(base, model, os.environ.get("RAGEVAL_LLM_API_KEY"))
    return LexicalJudge(min_coverage=args.min_coverage)


def _parse_drops(items: list[str] | None, default: float) -> float | dict[str, float]:
    if not items:
        return default
    out = {m: default for m in METRICS}
    for it in items:
        m, _, v = it.partition("=")
        if m not in METRICS or not v:
            raise DataError(f"bad --max-drop-for {it!r}; use metric=value, metrics: {', '.join(METRICS)}")
        out[m] = float(v)
    return out


def main(argv: list[str] | None = None, judge=None) -> int:
    p = argparse.ArgumentParser(prog="rageval", description="Score RAG answers and catch regressions in CI.")
    sub = p.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("eval", help="score one run against an eval set")
    e.add_argument("--cases", required=True, help="eval set (JSONL)")
    e.add_argument("--run", required=True, help="RAG outputs (JSONL)")
    e.add_argument("--label", default=None)
    e.add_argument("--judge", choices=["lexical", "llm"], default="lexical")
    e.add_argument("--min-coverage", type=float, default=0.6)
    e.add_argument("--out", required=True, help="write results JSON here")
    e.add_argument("--md", help="also write a Markdown report")
    e.add_argument("--min", action="append", metavar="METRIC=VALUE",
                   help="absolute floor, e.g. faithfulness=0.9 (exit 1 if below)")

    c = sub.add_parser("compare", help="compare a candidate results file to a baseline")
    c.add_argument("baseline"), c.add_argument("candidate")
    c.add_argument("--max-drop", type=float, default=DEFAULT_MAX_DROP)
    c.add_argument("--max-drop-for", action="append", metavar="METRIC=VALUE")
    c.add_argument("--json"), c.add_argument("--md")
    args = p.parse_args(argv)

    try:
        if args.cmd == "eval":
            cases, run = load_cases(args.cases), load_run(args.run)
            ev = evaluate(cases, run, judge or _judge(args), label=args.label or os.path.basename(args.run))
            write_json(ev, args.out)
            md = eval_markdown(ev)
            if args.md:
                open(args.md, "w", encoding="utf-8").write(md)
            print(md)
            failed = []
            for it in args.min or []:
                m, _, v = it.partition("=")
                if m not in METRICS or not v:
                    raise DataError(f"bad --min {it!r}")
                mean = ev["summary"][m]["mean"]
                if mean is not None and mean < float(v):
                    failed.append(f"{m} {mean:.3f} < {float(v):.3f}")
            if failed:
                print("Below floor: " + "; ".join(failed), file=sys.stderr)
                return 1
            return 0

        base = json.load(open(args.baseline, encoding="utf-8"))
        cand = json.load(open(args.candidate, encoding="utf-8"))
        cmp = compare(base, cand, _parse_drops(args.max_drop_for, args.max_drop))
        md = compare_markdown(cmp)
        if args.json:
            write_json(cmp, args.json)
        if args.md:
            open(args.md, "w", encoding="utf-8").write(md)
        print(md)
        return 0 if cmp["passed"] else 1
    except (DataError, OSError, json.JSONDecodeError, KeyError) as exc:
        print(f"rageval: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
