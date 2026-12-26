"""Knowledge layer: keyword retrieval over governance sources, sliced per agent.

Sources are read from a local folder at run time and are NOT shipped with the notebook:
  - VPIC_IPS.pdf            the client's published investment policy (public document)
  - R90.pdf R92.pdf R97.pdf R99.pdf   third-party CFA Level I study notes (copyrighted)

Each agent may search only its own slice and must cite the chunk it relied on. Printed output
is limited to short snippets; full chunk text is passed to the language model only at run time.

Search is BM25 keyword ranking, implemented here so it needs no extra library and no API.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path

SOURCES = {
    "IPS": {"file": "VPIC_IPS.pdf", "title": "Client investment policy statement (amended 8 Dec 2026)", "kind": "policy"},
    "R90": {"file": "R90.pdf", "title": "Basics of Portfolio Planning and Construction (study notes, Reading 90)", "kind": "notes"},
    "R92": {"file": "R92.pdf", "title": "Introduction to Risk Management (study notes, Reading 92)", "kind": "notes"},
    "R97": {"file": "R97.pdf", "title": "Guidance for Standard III: Duties to Clients (study notes, Reading 97)", "kind": "notes"},
    "R99": {"file": "R99.pdf", "title": "Guidance for Standard V: Investment Analysis, Recommendations, and Actions (study notes, Reading 99)", "kind": "notes"},
}

# Source ids are neutral on purpose: a passage id such as IPS#12 is quoted in plans, memos and across
# the A2A boundary, so it must not carry the client's name.
# Which sources each governance agent may search. Other agents get no knowledge layer.
AGENT_SLICES = {
    "supervisor": ["IPS", "R90"],
    "cro": ["IPS", "R92", "R97"],
    "cio": ["IPS", "R99"],
}

CHUNK_CHARS = 900
SNIPPET_CHARS = 240
STOP = set("a an and are as at be by for from has have in is it its of on or that the this to was were will with which "
           "their they these those not may must shall should can such any all each other than into over under more most "
           "between when where who whom what if but so do does".split())

_HEAD_NOTES = re.compile(r"^(LOS \d+\.[a-z]:.*|Standard [IVX]+\([A-E]\) .*|Unsolicited Trade Requests|Recommendations for (?:Members|Firms))$")
_HEAD_IPS = re.compile(r"^([IVX]{1,4})\.\s+([A-Z][A-Z ,&/]{4,60})\s*$")
_STD = re.compile(r"\b([IVX]{1,3}\([A-E]\))")


def _read_pdf(path: Path) -> str:
    from pypdf import PdfReader
    text = "\n".join(p.extract_text() or "" for p in PdfReader(str(path)).pages)
    text = text.replace("\t", " ").replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    return re.sub(r"[ ]{2,}", " ", text)


def _windows(body: str) -> list[str]:
    """Split a section into windows of about CHUNK_CHARS on sentence boundaries."""
    body = re.sub(r"\s*\n\s*", " ", body).strip()
    if not body:
        return []
    sentences = re.split(r"(?<=[.;:?])\s+", body)
    out, cur = [], ""
    for s in sentences:
        if cur and len(cur) + len(s) > CHUNK_CHARS:
            out.append(cur.strip())
            cur = ""
        cur += s + " "
    if cur.strip():
        out.append(cur.strip())
    return out


def _sections_notes(text: str) -> list[tuple[str, str]]:
    cut = re.search(r"^MODULE QUIZ", text, re.M)          # drop quizzes, key concepts, answer keys
    if cut:
        text = text[:cut.start()]
    sections, head, buf, top = [], "Introduction", [], ""
    for line in text.split("\n"):
        ln = line.strip()
        m = _HEAD_NOTES.match(ln)
        if m:
            sections.append((head, "\n".join(buf)))
            if ln.startswith(("LOS", "Standard")):
                top = ln
                head = ln
            else:
                head = f"{top} - {ln}" if top else ln
            buf = []
        else:
            buf.append(line)
    sections.append((head, "\n".join(buf)))
    # A LOS heading can wrap onto following lines; fold short all-heading sections forward.
    boiler = ("Introduction", "Demonstrate the application", "Recommend practices and procedures", "Identify conduct that conforms")
    return [(h, b) for h, b in sections if len(b.strip()) > 60 and not any(x in h for x in boiler)]


def _sections_ips(text: str) -> list[tuple[str, str]]:
    start = text.find("I. PURPOSE AND MISSION", text.find("TABLE OF CONTENTS") + 2000 if "TABLE OF CONTENTS" in text else 0)
    if start < 0:
        start = 0
    text = re.sub(r"\n\s*\d+\s*\|\s*P a g e\s*\n", "\n", text[start:])
    text = re.sub(r"\n\s*VPIC INVESTMENT POLICY STATEMENT\s*\n", "\n", text)
    sections, head, buf = [], "Preamble", []
    for line in text.split("\n"):
        m = _HEAD_IPS.match(line.strip())
        if m:
            sections.append((head, "\n".join(buf)))
            head, buf = f"Section {m.group(1)}. {m.group(2).title().strip()}", []
        else:
            buf.append(line)
    sections.append((head, "\n".join(buf)))
    return [(h, b) for h, b in sections if len(b.strip()) > 60]


def tokenize(text: str) -> list[str]:
    toks = re.findall(r"[a-z][a-z0-9\-]+", text.lower())
    out = []
    for t in toks:
        if t in STOP:
            continue
        for suf in ("ing", "ies", "es", "s", "ed"):       # light stemming so 'rebalancing' matches 'rebalance'
            if len(t) > len(suf) + 3 and t.endswith(suf):
                t = t[: -len(suf)] + ("y" if suf == "ies" else "")
                break
        out.append(t)
    return out


class KnowledgeBase:
    def __init__(self, source_dir: str | Path):
        self.source_dir = Path(source_dir)
        self.chunks: list[dict] = []
        self.missing: list[str] = []
        for sid, meta in SOURCES.items():
            path = self.source_dir / meta["file"]
            if not path.exists():
                self.missing.append(meta["file"])
                continue
            text = _read_pdf(path)
            sections = _sections_ips(text) if meta["kind"] == "policy" else _sections_notes(text)
            n = 0
            for head, body in sections:
                for win in _windows(body):
                    n += 1
                    std = _STD.search(head)
                    self.chunks.append({"chunk_id": f"{sid}#{n:02d}", "source": sid, "source_title": meta["title"],
                                        "section": re.sub(r"\s+", " ", head)[:120],
                                        "standard": std.group(1) if std else None, "text": win})
        self._index()

    def _index(self):
        self._tf, self._len, df = [], [], Counter()
        for c in self.chunks:
            toks = tokenize(c["section"] + " " + c["section"] + " " + c["text"])   # heading counted twice
            tf = Counter(toks)
            self._tf.append(tf)
            self._len.append(len(toks))
            df.update(tf.keys())
        n = max(len(self.chunks), 1)
        self._avg = sum(self._len) / n
        self._idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def stats(self) -> dict:
        per = Counter(c["source"] for c in self.chunks)
        return {"chunks": len(self.chunks), "per_source": dict(per), "missing_files": self.missing}

    def retrieve(self, agent: str, query: str, k: int = 3, k1: float = 1.5, b: float = 0.75) -> list[dict]:
        if agent not in AGENT_SLICES:
            raise PermissionError(f"agent '{agent}' has no knowledge layer")
        allowed = set(AGENT_SLICES[agent])
        q = tokenize(query)
        scored = []
        for i, c in enumerate(self.chunks):
            if c["source"] not in allowed:
                continue
            tf, dl, s = self._tf[i], self._len[i], 0.0
            for t in q:
                f = tf.get(t, 0)
                if f:
                    s += self._idf[t] * f * (k1 + 1) / (f + k1 * (1 - b + b * dl / self._avg))
            if s > 0:
                scored.append((s, i))
        scored.sort(key=lambda x: (-x[0], x[1]))
        out = []
        for s, i in scored[:k]:
            c = self.chunks[i]
            out.append({"chunk_id": c["chunk_id"], "source": c["source"], "source_title": c["source_title"],
                        "section": c["section"], "standard": c["standard"], "score": round(s, 3),
                        "snippet": c["text"][:SNIPPET_CHARS] + ("..." if len(c["text"]) > SNIPPET_CHARS else ""),
                        "text": c["text"]})
        return out

    def get(self, chunk_id: str) -> dict | None:
        return next((c for c in self.chunks if c["chunk_id"] == chunk_id), None)


def display(results: list[dict]) -> list[dict]:
    """What may be printed or saved in notebook output: citation and short snippet, never full text."""
    return [{k: r[k] for k in ("chunk_id", "section", "standard", "score", "snippet")} for r in results]
