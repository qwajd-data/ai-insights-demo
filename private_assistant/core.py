"""Core engine for the Private AI Assistant demo (no Streamlit imports in this file).

Everything here works on in-memory objects. Nothing is written to disk, and there are no
module-level caches of user data: a ``SessionIndex`` instance holds one session's chunks and
vectors, and it is garbage-collected when that session's state is dropped.

Pipeline: bytes -> blocks -> chunks -> (TF-IDF + optional local MiniLM embeddings) -> hybrid
retrieval with a relevance gate -> extractive answer with inline citations, or (optionally) an
LLM call over redacted passages.
"""
from __future__ import annotations

import io
import ipaddress
import json
import os
import re
import socket
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

# --------------------------------------------------------------------------------------
# Limits (keeps a free 1 GB host healthy and bounds abuse)
# --------------------------------------------------------------------------------------
MAX_FILE_MB = 10
MAX_FILES = 20
MAX_CHUNKS = 3000
MAX_CSV_ROWS = 5000
SUPPORTED_EXT = (".pdf", ".docx", ".txt", ".md", ".csv")

# --------------------------------------------------------------------------------------
# Data classes
# --------------------------------------------------------------------------------------


@dataclass
class Chunk:
    id: int
    file: str
    section: str
    text: str
    page: Optional[int] = None
    page_end: Optional[int] = None
    rows: Optional[tuple] = None
    source: str = "upload"  # "upload" or "pack:<key>"

    @property
    def locator(self) -> str:
        parts = []
        if self.page is not None:
            parts.append(f"p. {self.page}" if (self.page_end in (None, self.page)) else f"pp. {self.page}-{self.page_end}")
        if self.rows:
            parts.append(f"rows {self.rows[0]}-{self.rows[1]}")
        if self.section:
            parts.append(self.section)
        return " · ".join(parts) if parts else "document"

    @property
    def short_locator(self) -> str:
        """Compact form used for inline citations."""
        if self.page is not None:
            loc = f"p. {self.page}" if (self.page_end in (None, self.page)) else f"pp. {self.page}-{self.page_end}"
            return loc + (f", \u201c{self.section}\u201d" if self.section else "")
        if self.rows:
            return f"rows {self.rows[0]}-{self.rows[1]}"
        return f"\u201c{self.section}\u201d" if self.section else "document"

    @property
    def citation(self) -> str:
        return f"{self.file}, {self.short_locator}"


@dataclass
class Hit:
    chunk: Chunk
    score: float
    lexical: float
    dense: Optional[float]
    coverage: float = 0.0


@dataclass
class Retrieval:
    hits: list
    relevant: bool
    reason: str = ""


# --------------------------------------------------------------------------------------
# Text helpers
# --------------------------------------------------------------------------------------
_BULLET_RE = re.compile(r"^\s*(?:[\u2022\u25cf\u25aa\u2013\u2014\x7f\uf0b7\-\*]|\d{1,2}[\).]|[a-z]\))\s+(?=\S)")
_NUM_HEADING_RE = re.compile(r"^(?:\d{1,2}(?:\.\d{1,2})*\.?|Section\s+\d+[:.]?|Article\s+[IVX\d]+[:.]?)\s+[A-Z][^.;!?]{2,70}$")
_MD_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$")


def _clean(s: str) -> str:
    s = s.replace("\x00", "").replace("\xa0", " ")
    return re.sub(r"[ \t]+", " ", s).strip()


def _is_bullet(line: str) -> bool:
    # a numbered "heading" like "5. Benefits" is NOT a bullet: bullets are "1) text" or "- text"
    if _NUM_HEADING_RE.match(line.strip()) and re.match(r"^\d{1,2}(\.\d{1,2})*\.\s", line.strip()):
        return False
    return bool(_BULLET_RE.match(line))


def _is_heading(line: str) -> bool:
    s = line.strip()
    if not s or len(s) > 80 or s[-1] in ".;,:":
        return False
    if _NUM_HEADING_RE.match(s):
        return True
    letters = [c for c in s if c.isalpha()]
    return len(letters) >= 4 and len(s) <= 60 and all(c.isupper() for c in letters)


def _strip_bullet(line: str) -> str:
    return _BULLET_RE.sub("", line, count=1).strip()


# A "block" is (page, kind, text)  with kind in {"h", "p", "b"}
Block = tuple


def _lines_to_blocks(lines: Iterable[str], page: Optional[int], md: bool = False) -> list:
    """Turn raw lines of a page into heading/paragraph/bullet blocks, re-joining wrapped lines."""
    blocks: list = []
    buf: list = []
    kind = "p"

    def flush():
        nonlocal buf, kind
        if buf:
            blocks.append((page, kind, _clean(" ".join(buf))))
        buf, kind = [], "p"

    for raw in lines:
        line = raw.rstrip()
        if not line.strip():
            flush()
            continue
        m = _MD_HEADING_RE.match(line) if md else None
        if m:
            flush()
            blocks.append((page, "h", _clean(m.group(1))))
        elif _is_heading(line):
            flush()
            blocks.append((page, "h", _clean(line)))
        elif _is_bullet(line):
            flush()
            kind = "b"
            buf = [_strip_bullet(line)]
        elif not md and len(line.strip()) < 55 and not line.strip().endswith((".", "!", "?", ":", ",", ";")) \
                and (not buf or kind == "b" or len(buf[-1]) < 55 or buf[-1].endswith((".", "!", "?", ":"))):
            # short, unpunctuated lines (table rows, title lines) stand alone instead of being glued together
            flush()
            blocks.append((page, "b", _clean(line)))
        else:
            if buf and kind == "p" and buf[-1].endswith((".", "!", "?", ":")) and len(buf[-1]) < 60 and md:
                flush()
            buf.append(line.strip())
    flush()
    return blocks


def _norm_for_repeat(line: str) -> str:
    return re.sub(r"\d+", "#", line.strip().lower())


def extract_pdf(data: bytes) -> list:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception:
            raise ValueError("PDF is password-protected")
    pages = []
    for i, p in enumerate(reader.pages, start=1):
        try:
            pages.append((i, (p.extract_text() or "").replace("\x00", "")))
        except Exception:
            pages.append((i, ""))
    # drop running headers/footers (a normalised line that repeats on >=60% of pages)
    if len(pages) >= 3:
        counts: dict = {}
        for _, t in pages:
            for ln in {_norm_for_repeat(x) for x in t.splitlines() if x.strip()}:
                counts[ln] = counts.get(ln, 0) + 1
        repeated = {k for k, v in counts.items() if v >= max(2, 0.6 * len(pages))}
    else:
        repeated = set()
    blocks: list = []
    for pno, t in pages:
        lines = [x for x in t.splitlines() if _norm_for_repeat(x) not in repeated]
        blocks += _lines_to_blocks(lines, pno)
    if not any(b[2] for b in blocks):
        raise ValueError("no extractable text (scanned PDFs need OCR, which this demo does not include)")
    return blocks


def extract_docx(data: bytes) -> list:
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    doc = Document(io.BytesIO(data))
    blocks: list = []
    body = doc.element.body
    for child in body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            para = Paragraph(child, doc)
            text = _clean(para.text)
            if not text:
                continue
            style = (para.style.name or "") if para.style is not None else ""
            if style.lower().startswith(("heading", "title")):
                if style.lower().startswith("title"):
                    continue  # document title line is not a section
                blocks.append((None, "h", text))
            elif "list" in style.lower():
                blocks.append((None, "b", text))
            else:
                blocks.append((None, "p", text))
        elif tag == "tbl":
            table = Table(child, doc)
            rows = [[_clean(c.text) for c in r.cells] for r in table.rows]
            if not rows:
                continue
            header = rows[0]
            for r in rows[1:]:
                pairs = [f"{h}: {v}" for h, v in zip(header, r) if v]
                if pairs:
                    blocks.append((None, "b", "; ".join(pairs) + "."))
    if not blocks:
        raise ValueError("document has no readable text")
    return blocks


def extract_text(data: bytes, markdown: bool) -> list:
    txt = data.decode("utf-8", errors="replace")
    blocks = _lines_to_blocks(txt.splitlines(), None, md=markdown)
    if not blocks:
        raise ValueError("file is empty")
    return blocks


# --------------------------------------------------------------------------------------
# Chunking
# --------------------------------------------------------------------------------------
TARGET_CHARS = 850
MAX_CHARS = 1300


def chunk_blocks(file: str, blocks: list, source: str, start_id: int = 0) -> list:
    """Section-aware chunking. A chunk never crosses a heading; long sections are split on units."""
    chunks: list = []
    section = ""
    cur: list = []  # (page, kind, text)

    def emit():
        nonlocal cur
        if not cur:
            return
        pages = [b[0] for b in cur if b[0] is not None]
        lines = [("• " if k == "b" else "") + t for _, k, t in cur]
        chunks.append(Chunk(id=start_id + len(chunks), file=file, section=section, text="\n".join(lines),
                            page=min(pages) if pages else None, page_end=max(pages) if pages else None,
                            source=source))
        cur = []

    size = 0
    for page, kind, text in blocks:
        if not text:
            continue
        if kind == "h":
            emit()
            size = 0
            section = text
            continue
        # split very long paragraphs on sentence boundaries
        parts = [text]
        if len(text) > MAX_CHARS:
            parts = _split_sentences_to_size(text, TARGET_CHARS)
        for part in parts:
            if size + len(part) > TARGET_CHARS and cur:
                emit()
                size = 0
            cur.append((page, kind, part))
            size += len(part)
    emit()
    return chunks


def _split_sentences_to_size(text: str, size: int) -> list:
    sents = split_sentences(text)
    out, buf = [], ""
    for s in sents:
        if buf and len(buf) + len(s) > size:
            out.append(buf.strip())
            buf = ""
        buf += s + " "
    if buf.strip():
        out.append(buf.strip())
    return out


_ABBREV = ("dr", "mr", "mrs", "ms", "no", "inc", "llc", "vs", "st", "jr", "sr", "e.g", "i.e", "approx", "etc")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


def split_sentences(text: str) -> list:
    out, cur = [], ""
    for piece in _SENT_SPLIT.split(text.strip()):
        cur = (cur + " " + piece).strip() if cur else piece
        last = cur.rstrip(".!? ").rsplit(" ", 1)[-1].lower()
        if cur.endswith(".") and last in _ABBREV:
            continue
        out.append(cur)
        cur = ""
    if cur:
        out.append(cur)
    return [s for s in out if s.strip()]


def chunk_units(chunk: Chunk) -> list:
    """Split a chunk into answerable units: ``(text, is_bullet)``."""
    units = []
    for line in chunk.text.split("\n"):
        if line.startswith("• "):
            units.append((line[2:].strip(), True))
        else:
            for s in split_sentences(line):
                units.append((s, False))
    return units


def chunk_file(name: str, data: bytes, source: str, start_id: int = 0) -> list:
    """Parse one file (bytes in memory) into chunks. Raises ValueError with a friendly message."""
    lower = name.lower()
    if len(data) > MAX_FILE_MB * 1024 * 1024:
        raise ValueError(f"larger than {MAX_FILE_MB} MB")
    if lower.endswith(".pdf"):
        blocks = extract_pdf(data)
    elif lower.endswith(".docx"):
        blocks = extract_docx(data)
    elif lower.endswith((".txt", ".md", ".markdown")):
        blocks = extract_text(data, markdown=lower.endswith((".md", ".markdown")))
    elif lower.endswith(".csv"):
        return _chunk_csv(name, data, source, start_id)
    else:
        raise ValueError("unsupported file type (use PDF, DOCX, TXT, MD or CSV)")
    return chunk_blocks(name, blocks, source, start_id)


def _chunk_csv(name: str, data: bytes, source: str, start_id: int) -> list:
    import pandas as pd

    try:
        df = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False, nrows=MAX_CSV_ROWS)
    except Exception as e:  # pragma: no cover
        raise ValueError(f"could not read CSV ({e.__class__.__name__})")
    if df.empty:
        raise ValueError("CSV has no rows")
    chunks, buf, start = [], [], 1
    for i, (_, row) in enumerate(df.iterrows(), start=1):
        line = "• " + "; ".join(f"{c}: {v}" for c, v in row.items() if str(v).strip()) + "."
        buf.append(line)
        if sum(len(x) for x in buf) > TARGET_CHARS or i == len(df):
            chunks.append(Chunk(id=start_id + len(chunks), file=name, section="", text="\n".join(buf),
                                rows=(start, i), source=source))
            buf, start = [], i + 1
    return chunks


# --------------------------------------------------------------------------------------
# Lexical analysis
# --------------------------------------------------------------------------------------
_QUESTION_STOP = {"tell", "please", "know", "want", "need", "like", "does", "doe", "did", "get", "got", "per",
                  "much", "many", "long", "often", "quickly", "fast", "kind", "type", "someone", "anyone", "else",
                  "also", "happen", "happens", "use", "used", "using", "make", "made", "say", "says", "said",
                  "everything", "something", "anything"}
STOP = set(ENGLISH_STOP_WORDS) | _QUESTION_STOP
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[./-][a-z0-9]+)*")


_IRREGULAR = {"sent": "send", "paid": "pay", "held": "hold", "kept": "keep", "taken": "take", "given": "give", "left": "leave"}


def _stem(w: str) -> str:
    if w in _IRREGULAR:
        return _IRREGULAR[w]
    if len(w) <= 3 or w.isdigit():
        return w
    for suf in ("ations", "ation", "ingly", "ments", "ment", "ities", "ness", "ing", "ies", "ied", "ed", "es", "ly", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            w = w[: -len(suf)]
            if suf in ("ies", "ied"):
                w += "y"
            return w
    return w


def _normalise(text: str) -> str:
    t = text.lower().replace("\u2019", "'")
    t = t.replace("won't", "will not").replace("can't", "can not")
    t = re.sub(r"(\w+)n't\b", r"\1", t)
    return re.sub(r"'s\b", "", t)


def content_terms(text: str) -> list:
    toks = _TOKEN_RE.findall(_normalise(text))
    out = []
    for t in toks:
        for part in re.split(r"[./-]", t) if not t.replace(".", "").isdigit() else [t]:
            if part and part not in STOP and len(part) > 1:
                out.append(_stem(part))
    return out


def analyzer(text: str) -> list:
    terms = content_terms(text)
    return terms + [f"{a}_{b}" for a, b in zip(terms, terms[1:])]


# --------------------------------------------------------------------------------------
# Embeddings (optional, local). Any failure -> TF-IDF only.
# --------------------------------------------------------------------------------------
class LocalEmbedder:
    """Wraps fastembed's ONNX build of all-MiniLM-L6-v2 (about 90 MB, runs on CPU, fully local)."""

    MODEL = "sentence-transformers/all-MiniLM-L6-v2"

    def __init__(self):
        from fastembed import TextEmbedding

        self.model = TextEmbedding(self.MODEL)
        self.name = "all-MiniLM-L6-v2 (local ONNX, CPU)"

    def embed(self, texts: list) -> np.ndarray:
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        arr = np.asarray(list(self.model.embed(texts, batch_size=32)), dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / np.clip(norms, 1e-9, None)


def try_load_embedder() -> Optional[LocalEmbedder]:
    if os.environ.get("PA_DISABLE_EMBEDDINGS") == "1":  # force the keyword-only (TF-IDF) fallback
        return None
    try:
        return LocalEmbedder()
    except Exception:
        return None


# --------------------------------------------------------------------------------------
# Session index
# --------------------------------------------------------------------------------------
class SessionIndex:
    """One session's private, in-memory knowledge base."""

    def __init__(self, embedder=None):
        self.embedder = embedder
        self.chunks: list = []
        self.files: dict = {}  # name -> dict(source, chunks, chars, error)
        self._dense: Optional[np.ndarray] = None
        self._vec: Optional[TfidfVectorizer] = None
        self._tfidf = None
        self._sec_terms: list = []
        self._terms: list = []
        self._dirty = True

    # ----- ingestion
    def add_file(self, name: str, data: bytes, source: str) -> tuple:
        """Returns (ok, message). Never raises."""
        if len(self.files) >= MAX_FILES and name not in self.files:
            return False, f"limit of {MAX_FILES} files reached"
        try:
            new = chunk_file(name, data, source, start_id=0)
        except ValueError as e:
            return False, str(e)
        except Exception as e:
            return False, f"could not read file ({e.__class__.__name__})"
        if not new:
            return False, "no text found"
        if len(self.chunks) + len(new) > MAX_CHUNKS:
            return False, "document limit reached for this session"
        self.remove_file(name)
        base = max((c.id for c in self.chunks), default=-1) + 1
        for i, c in enumerate(new):
            c.id = base + i
        self.chunks.extend(new)
        self.files[name] = {"source": source, "chunks": len(new), "chars": sum(len(c.text) for c in new)}
        self._dirty = True
        return True, f"{len(new)} passages"

    def remove_file(self, name: str):
        if name in self.files:
            self.chunks = [c for c in self.chunks if c.file != name]
            self.files.pop(name, None)
            self._dirty = True

    def remove_source(self, source: str):
        for n in [n for n, m in self.files.items() if m["source"] == source]:
            self.remove_file(n)

    def clear(self):
        self.chunks, self.files = [], {}
        self._dense = self._vec = self._tfidf = None
        self._dirty = True

    @property
    def engine(self) -> str:
        return "semantic + keyword (hybrid)" if self.embedder is not None else "keyword (TF-IDF)"

    # ----- indexing
    def _build(self):
        if not self._dirty:
            return
        if not self.chunks:
            self._vec = self._tfidf = self._dense = None
            self._dirty = False
            return
        texts = [self._index_text(c) for c in self.chunks]
        self._vec = TfidfVectorizer(analyzer=analyzer, sublinear_tf=True, norm="l2")
        self._tfidf = self._vec.fit_transform(texts)
        self._sec_terms = [set(content_terms(c.section)) for c in self.chunks]
        self._terms = [set(analyzer(t)) for t in texts]
        self._dense = self.embedder.embed(texts) if self.embedder is not None else None
        self._dirty = False

    @staticmethod
    def _index_text(c: Chunk) -> str:
        return (f"{c.section}. " if c.section else "") + c.text.replace("• ", "")

    def idf(self, term: str) -> float:
        if self._vec is None:
            return 1.0
        i = self._vec.vocabulary_.get(term)
        return float(self._vec.idf_[i]) if i is not None else float(max(self._vec.idf_)) if len(self._vec.idf_) else 1.0

    # ----- retrieval
    def search(self, query: str, k: int = 5) -> Retrieval:
        self._build()
        if not self.chunks or self._vec is None:
            return Retrieval([], False, "no documents loaded")
        qterms = content_terms(query)
        if not qterms:
            return Retrieval([], False, "question has no searchable terms")
        qv = self._vec.transform([query])
        lex = (self._tfidf @ qv.T).toarray().ravel()
        dense = None
        if self._dense is not None:
            dense = self._dense @ self.embedder.embed([query])[0]
        qset = set(qterms)
        total_w = sum(self.idf(t) for t in qset) or 1.0
        sec = np.array([sum(self.idf(t) for t in qset if t in c_terms) / total_w for c_terms in self._sec_terms])
        cov = np.array([sum(self.idf(t) for t in qset if t in ct) / total_w for ct in self._terms])
        lex_s = np.clip(lex / 0.30, 0, 1)
        if dense is not None:
            dense_s = np.clip((dense - 0.20) / 0.45, 0, 1)
            score = 0.35 * lex_s + 0.40 * dense_s + 0.25 * cov + 0.15 * sec
        else:
            score = 0.6 * lex_s + 0.4 * cov + 0.15 * sec
        order = np.argsort(-score)[: max(k, 1)]
        hits = [Hit(self.chunks[i], float(score[i]), float(lex[i]), float(dense[i]) if dense is not None else None)
                for i in order if score[i] > 0]
        if not hits:
            return Retrieval([], False, "nothing matched")
        top = hits[0]
        # relevance gate: how much of the question's (rare-word weighted) content appears in the best passage?
        coverage = float(cov[self.chunks.index(top.chunk)])
        top.coverage = coverage
        if dense is not None:
            ok = coverage >= 0.55 or (coverage >= 0.30 and top.dense >= 0.50) or top.dense >= 0.60
        else:
            ok = coverage >= 0.5 and top.lexical >= 0.07
        if not ok:
            return Retrieval([], False, f"no passage was relevant enough (coverage {coverage:.2f}" + (f", similarity {top.dense:.2f})" if top.dense is not None else ")"))
        keep = [h for h in hits if h.score >= max(0.35 * top.score, 0.12)]
        return Retrieval(keep[:k], True)

    # ----- answer composition (extractive)
    def extractive_answer(self, query: str, retrieval: Retrieval, max_units: int = 6) -> tuple:
        """Compose a grounded answer from sentences of the retrieved passages (no generative model).

        Returns (markdown, used_hits). Every group of lines carries an inline citation (file, page/section).
        """
        qterms = set(content_terms(query))
        w_all = sum(self.idf(t) for t in qterms) or 1.0
        qdense = self.embedder.embed([query])[0] if self.embedder is not None else None
        listy = bool(re.search(r"\b(steps?|list|procedure|process|requirements?|duties|responsibilit\w+|include|bring|what are|what do|how do|how does)\b", query.lower()))
        numeric = bool(re.search(r"\b(how (much|many|long|often|fast|quickly|soon|old|far)|percent|ppm|deadline|amount|cost|price|fee|when|days?|hours?|minutes?)\b", query.lower()))
        cand = []  # (score, hit_rank, unit_idx, text, is_bullet)
        sec_cov = {}
        for r, h in enumerate(retrieval.hits):
            units = chunk_units(h.chunk)
            sec_terms = set(content_terms(h.chunk.section))
            sec_cov[r] = sum(self.idf(t) for t in qterms if t in sec_terms) / w_all
            dvec = self.embedder.embed([u[0] for u in units]) @ qdense if qdense is not None and units else None
            for ui, (text, is_b) in enumerate(units):
                terms = set(content_terms(text))
                if not terms:
                    continue
                lex = sum(self.idf(t) for t in qterms if t in terms) / w_all
                lex += 0.25 * sec_cov[r]  # a sentence under a matching heading (e.g. "Paid Time Off") gets a nudge
                if numeric and re.search(r"\d", text):
                    lex += 0.2  # "how many / how long" questions are answered by sentences containing numbers
                d = float(np.clip((dvec[ui] - 0.15) / 0.5, 0, 1)) if dvec is not None else 0.0
                sc = (0.6 * min(lex, 1.0) + 0.4 * d) if dvec is not None else min(lex, 1.0)
                sc *= 1.0 - 0.08 * r  # slight preference for higher-ranked passages
                cand.append((sc, r, ui, text, is_b))
        if not cand:
            return "", []
        best = max(c[0] for c in cand)
        chosen: dict = {}  # (hit_rank, unit_idx) -> (text, is_bullet, score)
        for c in sorted(cand, key=lambda x: -x[0]):
            if len(chosen) >= max_units:
                break
            if c[0] >= max(0.6 * best, 0.12):
                chosen[(c[1], c[2])] = (c[3], c[4], c[0])
        # keep only passages that contributed a strong sentence
        group_best: dict = {}
        for (r, ui), v in chosen.items():
            group_best[r] = max(group_best.get(r, 0), v[2])
        chosen = {k: v for k, v in chosen.items() if group_best[k[0]] >= 0.75 * best}
        group_best = {r: g for r, g in group_best.items() if g >= 0.75 * best}
        # step/list questions about a section whose title matches the question: show that whole section passage
        if listy and retrieval.hits:
            for r in range(min(2, len(retrieval.hits))):
                if sec_cov.get(r, 0) >= 0.5:
                    units = chunk_units(retrieval.hits[r].chunk)
                    for ui, (t, ib) in enumerate(units[:12]):
                        chosen.setdefault((r, ui), (t, ib, 0.0))
                    group_best.setdefault(r, 0.0)
        if listy and retrieval.hits:
            for r in range(min(2, len(retrieval.hits))):
                if any(k[0] == r for k in chosen):
                    for ui, (t, ib) in enumerate(chunk_units(retrieval.hits[r].chunk)):
                        if not ib and t.rstrip().endswith(":"):
                            chosen.setdefault((r, ui), (t, ib, 0.0))
        # a selected line ending in ":" introduces a list: pull the list in
        for (r, ui), (t, ib, _sc) in list(chosen.items()):
            units = chunk_units(retrieval.hits[r].chunk)
            if t.rstrip().endswith(":"):
                j = ui + 1
                while j < len(units) and units[j][1] and j - ui <= 8:
                    chosen.setdefault((r, j), (units[j][0], units[j][1], 0.0))
                    j += 1
        lines, used, seen = [], [], set()
        by_hit: dict = {}
        for (r, ui), (t, ib, _sc) in sorted(chosen.items()):
            by_hit.setdefault(r, []).append((ui, t, ib))
        for r in sorted(by_hit, key=lambda x: (-group_best.get(x, 0), x)):
            h = retrieval.hits[r]
            cite = f"*({h.chunk.citation})*"
            sents, bullets = [], []
            for ui, t, ib in by_hit[r]:
                key = t.strip().lower()
                if key in seen:
                    continue
                seen.add(key)
                (bullets if ib else sents).append(t.strip())
            if not sents and not bullets:
                continue
            used.append(h)
            if sents:
                lines.append("- " + " ".join(sents) + ("" if bullets else " " + cite))
                lines += [f"    - {b}" for b in bullets]
                if bullets:
                    lines[-1] += " " + cite
            else:
                lines += [f"- {b}" for b in bullets]
                lines[-1] += " " + cite
        return "\n".join(lines), used

    # ----- LLM context
    def build_context(self, retrieval: Retrieval) -> list:
        return [{"n": i + 1, "citation": h.chunk.citation, "text": h.chunk.text.replace("• ", "- ")}
                for i, h in enumerate(retrieval.hits)]


# --------------------------------------------------------------------------------------
# PII redaction
# --------------------------------------------------------------------------------------
_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_SSN = re.compile(r"\b(?!000|666|9\d\d)\d{3}[- ]\d{2}[- ]\d{4}\b")
_PHONE = re.compile(r"(?<![\w-])(?:\+?1[\s.-]?)?(?:\(\d{3}\)\s?|\d{3}[\s.-])\d{3}[\s.-]\d{4}(?![\w-])")
_CARD = re.compile(r"\b(?:\d[ -]?){13,16}\b")
_DOB = re.compile(r"(?i)\b((?:dob|d\.o\.b\.|date of birth|birth ?date)\s*[:\-]?\s*)(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})")
_MRN = re.compile(r"(?i)\b((?:mrn|medical record(?: number| no\.?)?|member id|policy (?:number|no\.?)|claim (?:number|no\.?)|account (?:number|no\.?)|case (?:number|no\.?))\s*[:#\-]?\s*)([A-Z0-9][A-Z0-9-]{4,})")
_ID_STANDALONE = re.compile(r"\b[A-Z]{2,4}-\d{2,4}-\d{3,6}(?:-\d{2,4})?\b")


def _luhn(num: str) -> bool:
    digits = [int(c) for c in re.sub(r"\D", "", num)]
    if not 13 <= len(digits) <= 16:
        return False
    s = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2:
            d *= 2
            if d > 9:
                d -= 9
        s += d
    return s % 10 == 0


class Redactor:
    """Reversible pseudonymisation: PII -> [TYPE_n] placeholders. The mapping lives in session memory."""

    def __init__(self, use_presidio: bool = False):
        self.map: dict = {}   # placeholder -> original
        self._rev: dict = {}  # (type, original) -> placeholder
        self.counts: dict = {}
        self._presidio = None
        if use_presidio:
            self._presidio = _load_presidio()

    @property
    def presidio_active(self) -> bool:
        return self._presidio is not None

    def _ph(self, kind: str, original: str) -> str:
        key = (kind, original)
        if key in self._rev:
            return self._rev[key]
        n = sum(1 for k in self._rev if k[0] == kind) + 1
        ph = f"[{kind}_{n}]"
        self._rev[key] = ph
        self.map[ph] = original
        self.counts[kind] = self.counts.get(kind, 0) + 1
        return ph

    def redact(self, text: str) -> str:
        t = text
        t = _SSN.sub(lambda m: self._ph("SSN", m.group(0)), t)
        t = _EMAIL.sub(lambda m: self._ph("EMAIL", m.group(0)), t)
        t = _DOB.sub(lambda m: m.group(1) + self._ph("DOB", m.group(2)), t)
        t = _CARD.sub(lambda m: self._ph("CARD", m.group(0)) if _luhn(m.group(0)) else m.group(0), t)
        t = _PHONE.sub(lambda m: self._ph("PHONE", m.group(0)), t)
        t = _MRN.sub(lambda m: m.group(1) + self._ph("ID", m.group(2)), t)
        if self._presidio is not None:
            t = self._presidio_pass(t)
        return t

    def _presidio_pass(self, text: str) -> str:  # pragma: no cover - only when presidio is installed
        try:
            res = self._presidio.analyze(text=text, language="en", entities=["PERSON", "LOCATION"])
            for r in sorted(res, key=lambda r: -r.start):
                if r.score >= 0.6:
                    ph = self._ph(r.entity_type, text[r.start:r.end])
                    text = text[: r.start] + ph + text[r.end:]
        except Exception:
            pass
        return text

    def restore(self, text: str) -> str:
        for ph, orig in self.map.items():
            text = text.replace(ph, orig)
        return text

    @property
    def total(self) -> int:
        return sum(self.counts.values())


def _load_presidio():  # pragma: no cover
    try:
        from presidio_analyzer import AnalyzerEngine

        return AnalyzerEngine()
    except Exception:
        return None


def presidio_available() -> bool:
    import importlib.util

    return importlib.util.find_spec("presidio_analyzer") is not None


def redact_preview(text: str) -> tuple:
    r = Redactor()
    out = r.redact(text)
    return out, r.counts


# --------------------------------------------------------------------------------------
# Bring-your-own-key LLM client (OpenAI-compatible; stdlib only)
# --------------------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are a careful assistant that answers questions ONLY from the numbered source passages provided. "
    "Cite the passages you use with their numbers in square brackets, like [1] or [2]. "
    "If the passages do not contain the answer, reply exactly: I could not find that in the provided documents. "
    "Never invent facts, names, numbers or policies. Placeholders such as [EMAIL_1] stand for redacted private "
    "values; keep them as written. Be concise."
)


class LLMError(Exception):
    pass


def endpoint_is_allowed(url: str, allow_private: bool = False) -> tuple:
    """Block obviously dangerous targets (metadata service, private networks) unless explicitly allowed.

    On a public demo host the server makes this request, so we do not let visitors aim it at internal addresses.
    In a client's own tenant, set PA_ALLOW_PRIVATE_ENDPOINTS=1 to reach private model endpoints.
    """
    try:
        u = urllib.parse.urlparse(url.strip())
    except Exception:
        return False, "Invalid URL"
    if u.scheme not in ("https", "http") or not u.hostname:
        return False, "Base URL must start with https://"
    if allow_private:
        return True, ""
    if u.scheme != "https":
        return False, "Use an https:// endpoint (plain http is only allowed for private deployments)"
    try:
        infos = socket.getaddrinfo(u.hostname, u.port or 443, proto=socket.IPPROTO_TCP)
    except Exception:
        return False, "Could not resolve that host name"
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            return False, "Private/internal addresses are blocked on this public demo"
    return True, ""


def call_llm(base_url: str, api_key: str, model: str, messages: list, *, auth_style: str = "Bearer",
             api_version: str = "", timeout: int = 45, max_tokens: int = 500,
             opener: Optional[Callable] = None) -> str:
    url = base_url.strip().rstrip("/") + "/chat/completions"
    if api_version.strip():
        url += "?api-version=" + urllib.parse.quote(api_version.strip())
    headers = {"Content-Type": "application/json"}
    if auth_style == "api-key (Azure)":
        headers["api-key"] = api_key
    else:
        headers["Authorization"] = f"Bearer {api_key}"
    body = {"model": model, "messages": messages, "temperature": 0.1, "max_tokens": max_tokens}
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
    try:
        with (opener or urllib.request.urlopen)(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
        return payload["choices"][0]["message"]["content"].strip()
    except urllib.error.HTTPError as e:
        raise LLMError(f"endpoint returned HTTP {e.code}")
    except urllib.error.URLError as e:
        raise LLMError(f"could not reach endpoint ({getattr(e, 'reason', e.__class__.__name__)})")
    except (KeyError, IndexError, ValueError):
        raise LLMError("unexpected response format from endpoint")
    except Exception as e:
        raise LLMError(f"request failed ({e.__class__.__name__})")


def build_llm_messages(question: str, context: list, redactor: Optional[Redactor]) -> tuple:
    """Assemble the exact payload that would leave the sandbox. Returns (messages, n_chars, masked_count)."""
    red = redactor.redact if redactor is not None else (lambda s: s)
    src = "\n\n".join(f"[{c['n']}] ({red(c['citation'])})\n{red(c['text'])}" for c in context)
    user = f"Source passages:\n\n{src}\n\nQuestion: {red(question)}"
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
    return messages, sum(len(m["content"]) for m in messages), (redactor.total if redactor else 0)


def link_citations(answer: str, context: list) -> str:
    """Turn [1] markers from the model into (file, page/section) citations."""
    by_n = {c["n"]: c["citation"] for c in context}

    def sub(m):
        nums = [int(x) for x in re.findall(r"\d+", m.group(0))]
        cites = [by_n[n] for n in nums if n in by_n]
        return f" *({'; '.join(cites)})*" if cites else m.group(0)

    return re.sub(r"\s?\[(?:\d+(?:\s*,\s*\d+)*)\]", sub, answer)
