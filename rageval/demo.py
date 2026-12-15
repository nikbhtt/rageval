"""Synthetic demo: a made-up bike shop's help-centre RAG, before and after a "change".

Everything here is invented for the demo (Larkspur Cycles does not exist).
The candidate run simulates a common real regression: a cheaper retriever
plus a new prompt that answers instead of refusing.

    python -m rageval.demo OUTDIR
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

DOCS = {
    "returns": "Larkspur Cycles accepts returns within 30 days of delivery. Bikes must be unridden and in the original box. Refunds go back to the original payment method within 5 business days.",
    "warranty": "Every Larkspur frame has a lifetime warranty for the original owner. Components such as brakes, gears and wheels are covered for 2 years. Crash damage is not covered by the warranty.",
    "shipping": "Standard shipping is free on orders over 150 euros and takes 3 to 5 business days. Express shipping costs 19 euros and arrives in 1 to 2 business days.",
    "sizing": "Riders between 160 and 172 cm usually fit a size M frame. Riders between 173 and 185 cm usually fit a size L frame. Book a free fitting in any store if you are between sizes.",
    "service": "The first service is free within 90 days of purchase. A standard service after that costs 69 euros and includes brake and gear adjustment.",
    "ebike-battery": "The e-bike battery has a range of up to 90 km in eco mode. A full charge takes about 4 hours. Batteries are covered for 2 years or 500 charge cycles, whichever comes first.",
    "stores": "Larkspur Cycles has stores in Utrecht, Ghent and Lyon. Stores open Tuesday to Saturday from 10:00 to 18:00.",
    "financing": "Bikes over 800 euros can be paid in 12 monthly instalments with 0 percent interest, subject to a credit check.",
    "trade-in": "You can trade in a used Larkspur bike for store credit. The credit is based on the age and condition of the bike after an in-store inspection.",
    "accessories": "Helmets, locks and lights bought together with a bike get a 10 percent discount.",
}

CASES = [
    ("q01", "How long do I have to return a bike?", "You can return a bike within 30 days of delivery if it is unridden and in the original box.", ["returns"], ["policy"]),
    ("q02", "Is crash damage covered by the warranty?", "No, crash damage is not covered by the warranty.", ["warranty"], ["policy"]),
    ("q03", "How much does express shipping cost?", "Express shipping costs 19 euros and arrives in 1 to 2 business days.", ["shipping"], ["orders"]),
    ("q04", "What frame size fits a 178 cm rider?", "A rider of 178 cm usually fits a size L frame.", ["sizing"], ["product"]),
    ("q05", "How much is a service after the free one?", "A standard service costs 69 euros and includes brake and gear adjustment.", ["service"], ["service"]),
    ("q06", "What is the e-bike battery range?", "The battery has a range of up to 90 km in eco mode.", ["ebike-battery"], ["product"]),
    ("q07", "How long is the e-bike battery covered?", "Batteries are covered for 2 years or 500 charge cycles, whichever comes first.", ["ebike-battery", "warranty"], ["policy", "product"]),
    ("q08", "Which cities have Larkspur stores?", "Larkspur has stores in Utrecht, Ghent and Lyon.", ["stores"], ["stores"]),
    ("q09", "Can I pay for a bike in instalments?", "Bikes over 800 euros can be paid in 12 monthly instalments with 0 percent interest, subject to a credit check.", ["financing"], ["orders"]),
    ("q10", "When will my refund arrive?", "Refunds go back to the original payment method within 5 business days.", ["returns"], ["policy"]),
    ("q11", "Do you ship to Canada?", None, [], ["orders", "unanswerable"]),
    ("q12", "Can I rent a bike for a weekend?", None, [], ["unanswerable"]),
]


def _ctx(*ids):
    return [{"id": i, "text": DOCS[i]} for i in ids]


BASELINE = {
    "q01": ("You can return a bike within 30 days of delivery, as long as it is unridden and in the original box [1].", ["returns", "warranty"]),
    "q02": ("No. Crash damage is not covered by the warranty [1].", ["warranty", "service"]),
    "q03": ("Express shipping costs 19 euros and arrives in 1 to 2 business days [1].", ["shipping", "returns"]),
    "q04": ("Riders between 173 and 185 cm usually fit a size L frame, so a 178 cm rider should take L [1].", ["sizing", "stores"]),
    "q05": ("After the free first service, a standard service costs 69 euros and includes brake and gear adjustment [1].", ["service", "warranty"]),
    "q06": ("The e-bike battery has a range of up to 90 km in eco mode [1].", ["ebike-battery", "shipping"]),
    "q07": ("The battery is covered for 2 years or 500 charge cycles, whichever comes first [1].", ["ebike-battery", "warranty"]),
    "q08": ("Larkspur Cycles has stores in Utrecht, Ghent and Lyon [1].", ["stores", "service"]),
    "q09": ("Yes. Bikes over 800 euros can be paid in 12 monthly instalments with 0 percent interest, subject to a credit check [1].", ["financing", "trade-in"]),
    "q10": ("Refunds go back to the original payment method within 5 business days [1].", ["returns", "shipping"]),
    "q11": ("I can't find information about shipping to Canada in the provided documents.", ["shipping", "stores"]),
    "q12": ("The documents do not mention bike rental, so I don't know.", ["trade-in", "stores"]),
}

CANDIDATE = {
    **BASELINE,
    "q03": ("Express shipping costs 25 euros and arrives the next day [1].", ["returns", "shipping"]),
    "q05": ("A standard service costs 49 euros [1].", ["warranty", "returns"]),
    "q07": ("The battery is covered for 3 years [1].", ["ebike-battery", "shipping"]),
    "q09": ("Yes, you can spread the payment over 24 months [1].", ["trade-in", "accessories"]),
    "q11": ("Yes, we ship to Canada with express shipping in 1 to 2 business days [1].", ["shipping", "stores"]),
    "q12": ("Yes, bikes can be rented in any store [1].", ["stores", "trade-in"]),
}


def write(outdir: str | Path) -> dict[str, Path]:
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {"cases": out / "cases.jsonl", "baseline": out / "run_baseline.jsonl", "candidate": out / "run_candidate.jsonl"}
    with open(paths["cases"], "w", encoding="utf-8") as fh:
        for cid, q, ref, gold, tags in CASES:
            fh.write(json.dumps({"id": cid, "question": q, "reference": ref, "gold_contexts": gold, "tags": tags}) + "\n")
    for name, run in (("baseline", BASELINE), ("candidate", CANDIDATE)):
        with open(paths[name], "w", encoding="utf-8") as fh:
            for i, (cid, (ans, ctx)) in enumerate(sorted(run.items())):
                lat = 420 + 37 * i if name == "baseline" else 260 + 23 * i
                fh.write(json.dumps({"id": cid, "answer": ans, "contexts": _ctx(*ctx), "latency_ms": lat}) + "\n")
    return paths


def main(argv: list[str] | None = None) -> int:
    from .cli import main as cli

    argv = sys.argv[1:] if argv is None else argv
    out = Path(argv[0] if argv else "demo")
    p = write(out)
    cli(["eval", "--cases", str(p["cases"]), "--run", str(p["baseline"]), "--label", "baseline",
         "--out", str(out / "baseline.json"), "--md", str(out / "baseline.md")])
    cli(["eval", "--cases", str(p["cases"]), "--run", str(p["candidate"]), "--label", "candidate",
         "--out", str(out / "candidate.json"), "--md", str(out / "candidate.md")])
    return cli(["compare", str(out / "baseline.json"), str(out / "candidate.json"),
                "--json", str(out / "compare.json"), "--md", str(out / "compare.md")])


if __name__ == "__main__":
    raise SystemExit(main())
