"""Loading and validating eval cases and RAG run outputs (JSON Lines)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


class DataError(ValueError):
    pass


@dataclass(frozen=True)
class Case:
    id: str
    question: str
    reference: str | None          # None means the question is unanswerable from the corpus
    gold_contexts: tuple[str, ...]  # ids of passages that contain the answer
    tags: tuple[str, ...] = ()

    @property
    def answerable(self) -> bool:
        return self.reference is not None


@dataclass(frozen=True)
class Context:
    id: str
    text: str


@dataclass
class RunRecord:
    id: str
    answer: str
    contexts: list[Context] = field(default_factory=list)  # in retrieval order
    latency_ms: float | None = None


def _read_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise DataError(f"{path}:{n}: invalid JSON ({e.msg})") from None
            if not isinstance(obj, dict):
                raise DataError(f"{path}:{n}: each line must be a JSON object")
            obj["_line"] = n
            rows.append(obj)
    return rows


def _req(obj: dict, key: str, path, kind=str):
    if key not in obj or not isinstance(obj[key], kind):
        raise DataError(f"{path}:{obj.get('_line')}: missing or invalid '{key}'")
    return obj[key]


def load_cases(path: str | Path) -> list[Case]:
    cases, seen = [], set()
    for o in _read_jsonl(path):
        cid = str(_req(o, "id", path, (str, int)))
        if cid in seen:
            raise DataError(f"{path}:{o['_line']}: duplicate case id {cid!r}")
        seen.add(cid)
        ref = o.get("reference")
        if ref is not None and not isinstance(ref, str):
            raise DataError(f"{path}:{o['_line']}: 'reference' must be a string or null")
        gold = tuple(str(g) for g in o.get("gold_contexts", []))
        if ref is not None and not gold:
            raise DataError(f"{path}:{o['_line']}: answerable case {cid!r} needs gold_contexts")
        cases.append(Case(cid, _req(o, "question", path), ref, gold, tuple(o.get("tags", []))))
    if not cases:
        raise DataError(f"{path}: no cases")
    return cases


def load_run(path: str | Path) -> dict[str, RunRecord]:
    run: dict[str, RunRecord] = {}
    for o in _read_jsonl(path):
        rid = str(_req(o, "id", path, (str, int)))
        ctxs = []
        for i, c in enumerate(o.get("contexts", [])):
            if isinstance(c, dict) and isinstance(c.get("text"), str):
                ctxs.append(Context(str(c.get("id", f"ctx{i}")), c["text"]))
            else:
                raise DataError(f"{path}:{o['_line']}: contexts must be objects with 'id' and 'text'")
        lat = o.get("latency_ms")
        run[rid] = RunRecord(rid, _req(o, "answer", path), ctxs, float(lat) if lat is not None else None)
    return run
