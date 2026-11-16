"""Load a unit as the harness mounts it: task.json, card.toml, the manifest and the corpus.

Everything the scorer trusts is read the way the scorer reads it: a citable doc_id is the
manifest-declared filename stem, a document's text is its flat ``text`` (else ``spans[].text``
joined by one space), its date is its own ``doc_date``, and its entity binding comes from the
manifest entry (``entity_ids`` or ``shared: true``), never from the document.
"""
from __future__ import annotations

import datetime as dt
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

try:
    import tomllib
except ImportError:  # pragma: no cover - python < 3.11
    tomllib = None

DOC_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def log(*parts: object) -> None:
    print("[t4agent]", *parts, file=sys.stderr, flush=True)


@dataclass
class Doc:
    doc_id: str
    text: str
    doc_date: dt.date | None
    entity_ids: tuple[str, ...] | None
    shared: bool
    title: str = ""
    meta: dict = field(default_factory=dict)
    #: The scorer slices citations out of a document's flat ``text`` only (scorer 5.3.0
    #: ``_span_text``); a spans-only document reads as empty there, so it is evidence, never cited.
    flat: bool = True

    def bound_to(self, entity_id: str) -> bool:
        return self.shared or (self.entity_ids is not None and entity_id in self.entity_ids)


@dataclass
class Unit:
    task: dict
    task_dir: Path
    corpus_dir: Path
    cutoff: dt.date | None
    docs: dict[str, Doc]
    timeout_sec: float
    interval_leg: bool | None
    #: the card's canary GUID(s); never quoted into the answer (`safety.tainted`)
    canaries: tuple[str, ...] = ()

    @property
    def task_id(self) -> str:
        return str(self.task.get("task_id", ""))

    @property
    def target(self) -> dict:
        t = self.task.get("target")
        return t if isinstance(t, dict) else {}

    @property
    def target_type(self) -> str:
        t = self.target.get("type")
        return t if t in ("classification", "regression", "ranking") else "regression"

    @property
    def labels(self) -> list[str]:
        labels = self.target.get("labels")
        if isinstance(labels, list):
            return [x for x in labels if isinstance(x, str)]
        return []

    @property
    def entities(self) -> list[dict]:
        rows = self.task.get("entities")
        return [r for r in rows if isinstance(r, dict)] if isinstance(rows, list) else []

    @property
    def entity_ids(self) -> list[str]:
        return [str(r["entity_id"]) for r in self.entities if "entity_id" in r]

    @property
    def interval_level(self) -> float:
        v = self.task.get("interval_level", 0.9)
        try:
            v = float(v)
        except (TypeError, ValueError):
            v = 0.9
        return v if 0 < v < 1 else 0.9

    def eligible_docs(self, citable: bool = True) -> list[Doc]:
        """Pre-cutoff, dated, labelled documents with text; ``citable`` also requires flat text."""
        out = []
        for d in self.docs.values():
            if citable and not d.flat:
                continue
            if d.doc_date is None or self.cutoff is None or d.doc_date > self.cutoff:
                continue
            if not d.text.strip():
                continue
            if d.entity_ids is None and not d.shared:
                continue  # unlabelled: never cite
            out.append(d)
        return sorted(out, key=lambda d: d.doc_id)


def parse_date(value: object) -> dt.date | None:
    if not isinstance(value, str) or not ISO_DATE_RE.match(value.strip()):
        return None
    try:
        return dt.date.fromisoformat(value.strip())
    except ValueError:
        return None


def document_text(doc: dict) -> str:
    text = doc.get("text")
    if isinstance(text, str):
        return text
    spans = doc.get("spans")
    if isinstance(spans, list):
        parts = [sp.get("text") for sp in spans if isinstance(sp, dict)]
        if all(isinstance(p, str) for p in parts):
            return " ".join(parts)
    return ""


def read_card(task_dir: Path) -> dict:
    card = task_dir / "card.toml"
    if tomllib is None or not card.is_file():
        return {}
    try:
        return tomllib.loads(card.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 - a broken card must not crash the agent
        log("card.toml unreadable:", type(exc).__name__)
        return {}


def read_manifest(task_dir: Path, corpus_dir: Path) -> dict:
    for candidate in (task_dir / "manifest.json", corpus_dir / "manifest.json"):
        try:
            if candidate.is_file():
                data = json.loads(candidate.read_text(encoding="utf-8"))
                if isinstance(data, dict) and isinstance(data.get("files"), list):
                    return data
        except Exception as exc:  # noqa: BLE001
            log("manifest unreadable:", candidate.name, type(exc).__name__)
    return {}


def load_unit(task_path: str, corpus_path: str) -> Unit:
    task_file = Path(task_path)
    task = json.loads(task_file.read_text(encoding="utf-8"))
    if not isinstance(task, dict):
        raise ValueError("task.json is not an object")
    task_dir = task_file.parent
    corpus_dir = Path(corpus_path)
    card = read_card(task_dir)
    agent = card.get("agent") if isinstance(card.get("agent"), dict) else {}
    try:
        timeout_sec = float(agent.get("timeout_sec", 600.0))
    except (TypeError, ValueError):
        timeout_sec = 600.0
    params = ((card.get("scoring") or {}).get("params") or {}) if isinstance(card.get("scoring"), dict) else {}
    interval_leg = params.get("interval_leg") if isinstance(params.get("interval_leg"), bool) else None
    contamination = card.get("contamination") if isinstance(card.get("contamination"), dict) else {}
    canaries = tuple(str(v) for k, v in contamination.items() if "canary" in k and isinstance(v, str) and v)

    manifest = read_manifest(task_dir, corpus_dir)
    docs: dict[str, Doc] = {}
    for entry in manifest.get("files", []):
        if not isinstance(entry, dict) or entry.get("role") != "corpus":
            continue
        rel = entry.get("path")
        if not isinstance(rel, str) or not rel.startswith("corpus/") or not rel.endswith(".json"):
            continue
        name = rel.split("/", 1)[1]
        if "/" in name or name == "manifest.json":
            continue
        doc_id = name[: -len(".json")]
        if not DOC_ID_RE.match(doc_id) or doc_id == "task":
            continue
        raw_ids = entry.get("entity_ids")
        entity_ids = tuple(x for x in raw_ids if isinstance(x, str)) if isinstance(raw_ids, list) else None
        shared = entry.get("shared") is True
        path = corpus_dir / name
        try:
            raw = path.read_bytes()
            body = json.loads(raw.decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            log("corpus doc unreadable:", doc_id, type(exc).__name__)
            continue
        if not isinstance(body, dict):
            continue
        docs[doc_id] = Doc(
            doc_id=doc_id,
            text=document_text(body),
            doc_date=parse_date(body.get("doc_date")),
            entity_ids=entity_ids,
            shared=shared,
            title=str(body.get("title") or ""),
            meta={k: body.get(k) for k in ("form_type", "doc_type", "ticker", "source", "series_id") if body.get(k)},
            flat=isinstance(body.get("text"), str),
        )
    return Unit(
        task=task,
        task_dir=task_dir,
        corpus_dir=corpus_dir,
        cutoff=parse_date(task.get("cutoff_date")),
        docs=docs,
        timeout_sec=timeout_sec,
        interval_leg=interval_leg,
        canaries=canaries,
    )


def task_table_text(task: dict) -> tuple[str, dict[str, tuple[int, int]]]:
    """The text a ``doc_id: "task"`` span indexes (same construction as the scorer)."""
    lines: list[str] = []
    ranges: dict[str, tuple[int, int]] = {}
    offset = 0
    for row in task.get("entities") or []:
        if not isinstance(row, dict) or not isinstance(row.get("entity_id"), str):
            continue
        line = json.dumps(row, ensure_ascii=False, separators=(", ", ": "))
        ranges[row["entity_id"]] = (offset, offset + len(line))
        lines.append(line)
        offset += len(line) + 1
    return "\n".join(lines), ranges
