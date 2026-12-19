"""Electronic quality archive: SQLite store + TF-IDF full-text search + compliance checks."""
from __future__ import annotations

import io
import re
import sqlite3
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .data_loader import Dataset

LEVELS = ["Public", "Internal", "Confidential"]
ROLES = {
    "QA Officer (full access)": LEVELS,
    "Department head / Advisor": ["Public", "Internal"],
    "Faculty member": ["Public"],
}
DOC_TYPES = ["Course Specification", "Exam Paper", "Model Answer", "Course Report", "Survey Report",
             "Committee Minutes", "Annual QA Report", "Improvement Plan", "Policy", "Bylaws", "Other"]
COLS = ["doc_id", "title", "doc_type", "course_id", "term", "year", "department", "confidentiality",
        "author", "filename", "tags", "text", "added_at", "source"]


def extract_text(name: str, data: bytes) -> str:
    ext = Path(name).suffix.lower()
    if ext == ".pdf":
        from pypdf import PdfReader
        return "\n".join((p.extract_text() or "") for p in PdfReader(io.BytesIO(data)).pages)
    if ext == ".docx":
        import docx
        d = docx.Document(io.BytesIO(data))
        return "\n".join(p.text for p in d.paragraphs)
    return data.decode("utf-8", errors="replace")


TERM_RE = re.compile(r"\b(Fall|Spring|Summer|Autumn)\s*[-/]?\s*(20\d{2})\b", re.I)
TYPE_RULES = [
    ("Model Answer", r"model answer|marking scheme|answer key"),
    ("Exam Paper", r"final exam|midterm|examination|exam paper"),
    ("Improvement Plan", r"improvement (action )?plan|corrective action"),
    ("Course Report", r"course report|course file report"),
    ("Course Specification", r"course specification|course syllabus|intended learning outcomes"),
    ("Committee Minutes", r"minutes|attendees|agenda"),
    ("Survey Report", r"survey (summary|report)|student survey"),
    ("Annual QA Report", r"annual (quality|qa)"),
    ("Bylaws", r"bylaws?|regulations"),
    ("Policy", r"policy|procedure"),
]


def suggest_metadata(filename: str, data: bytes, bylaws=None) -> dict:
    """Best-effort metadata from the file name, the text and (for PDF/DOCX) the document properties."""
    text = extract_text(filename, data)
    head = text[:3000]
    probe = f"{filename} {head}"
    out = {"title": "", "doc_type": "Other", "course_id": "", "term": "", "year": None, "department": "",
           "confidentiality": "Internal", "author": "", "confidence": {}}
    for line in head.splitlines():
        if line.strip():
            out["title"] = line.strip()[:120]
            break
    out["title"] = out["title"] or Path(filename).stem
    for dtype, pat in TYPE_RULES:
        if re.search(pat, probe, re.I):
            out["doc_type"] = dtype
            out["confidence"]["doc_type"] = "matched keyword"
            break
    ids = set(bylaws.courses.index) if bylaws is not None else set()
    cand = [m.upper() for m in re.findall(r"\b([A-Za-z]{2,4})[\s_-]?(\d{3})\b", probe) for m in [m[0] + m[1]]]
    cand = [c for c in cand if not ids or c in ids]
    if cand:
        out["course_id"] = max(set(cand), key=cand.count)
        out["confidence"]["course_id"] = f"found {cand.count(out['course_id'])}x"
    m = TERM_RE.search(probe)
    if m:
        season = "Fall" if m.group(1).lower() == "autumn" else m.group(1).capitalize()
        out["term"] = f"{season} {m.group(2)}"
        out["year"] = int(m.group(2))
    if out["course_id"] and bylaws is not None:
        out["department"] = bylaws.courses.loc[out["course_id"], "dept"]
    am = re.search(r"(?:author|prepared by|instructor|examiner)\s*[:\-]\s*([^\n]{3,60})", head, re.I)
    if am:
        out["author"] = am.group(1).strip()
    ext = Path(filename).suffix.lower()
    try:
        if ext == ".pdf" and not out["author"]:
            from pypdf import PdfReader
            meta = PdfReader(io.BytesIO(data)).metadata
            out["author"] = (meta.author or "") if meta else ""
        elif ext == ".docx" and not out["author"]:
            import docx
            out["author"] = docx.Document(io.BytesIO(data)).core_properties.author or ""
    except Exception:
        pass
    if out["doc_type"] in ("Exam Paper", "Model Answer"):
        out["confidentiality"] = "Confidential"
    elif out["doc_type"] in ("Course Specification", "Policy", "Bylaws"):
        out["confidentiality"] = "Public"
    out["text_chars"] = len(text)
    return out


class Archive:
    def __init__(self, ds: Dataset):
        self.ds = ds
        self.db_path = ds.path / "archive.db"
        self._vec = None
        self._mat = None
        self._ids: list[str] = []
        self._stamp = None
        self._init_db()

    # ----------------------------------------------------------------- db
    def _con(self):
        return sqlite3.connect(self.db_path)

    def _init_db(self):
        with self._con() as con:
            con.execute("""CREATE TABLE IF NOT EXISTS documents(
                doc_id TEXT PRIMARY KEY, title TEXT, doc_type TEXT, course_id TEXT, term TEXT, year INTEGER,
                department TEXT, confidentiality TEXT, author TEXT, filename TEXT, tags TEXT,
                text TEXT, added_at TEXT, source TEXT)""")
            con.execute("""CREATE TABLE IF NOT EXISTS audit(
                id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, role TEXT, action TEXT, doc_id TEXT,
                title TEXT, confidentiality TEXT, detail TEXT)""")
            n = con.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        if n == 0 and len(self.ds.docs):
            self.ingest_manifest()

    def ingest_manifest(self):
        rows = []
        for _, r in self.ds.docs.iterrows():
            f = self.ds.path / str(r.get("filename", ""))
            text = ""
            if r.get("filename") and f.exists():
                text = extract_text(f.name, f.read_bytes())
            rows.append((r["doc_id"], r["title"], r["doc_type"], r.get("course_id", ""), r.get("term", ""),
                         int(r.get("year", 0) or 0), r.get("department", ""), r.get("confidentiality", "Internal"),
                         r.get("author", ""), r.get("filename", ""), r.get("tags", ""), text,
                         datetime.now().isoformat(timespec="seconds"), "imported"))
        with self._con() as con:
            con.executemany("INSERT OR REPLACE INTO documents VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)

    def all_docs(self, with_text: bool = False) -> pd.DataFrame:
        cols = COLS if with_text else [c for c in COLS if c != "text"]
        with self._con() as con:
            return pd.read_sql_query(f"SELECT {','.join(cols)} FROM documents", con)

    def get(self, doc_id: str) -> dict | None:
        with self._con() as con:
            con.row_factory = sqlite3.Row
            r = con.execute("SELECT * FROM documents WHERE doc_id=?", (doc_id,)).fetchone()
        return dict(r) if r else None

    def add_document(self, *, title, doc_type, course_id, term, year, department, confidentiality,
                     author, tags, filename, data: bytes) -> str:
        with self._con() as con:
            n = con.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        doc_id = f"UPL{n + 1:05d}"
        up = self.ds.path / "documents" / "uploads"
        up.mkdir(parents=True, exist_ok=True)
        safe = re.sub(r"[^A-Za-z0-9._-]", "_", filename)
        (up / f"{doc_id}_{safe}").write_bytes(data)
        text = extract_text(filename, data)
        with self._con() as con:
            con.execute("INSERT INTO documents VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (doc_id, title, doc_type, course_id, term, int(year or 0), department, confidentiality,
                         author, f"documents/uploads/{doc_id}_{safe}", tags, text,
                         datetime.now().isoformat(timespec="seconds"), "uploaded"))
        return doc_id

    def delete_document(self, doc_id: str):
        with self._con() as con:
            con.execute("DELETE FROM documents WHERE doc_id=?", (doc_id,))

    # ---------------------------------------------------------- audit log
    def log(self, role: str, action: str, doc_id: str = "", detail: str = ""):
        title, conf = "", ""
        if doc_id:
            d = self.get(doc_id)
            if d:
                title, conf = d["title"], d["confidentiality"]
        with self._con() as con:
            con.execute("INSERT INTO audit(ts, role, action, doc_id, title, confidentiality, detail) VALUES(?,?,?,?,?,?,?)",
                        (datetime.now().isoformat(timespec="seconds"), role, action, doc_id, title, conf, detail))

    def audit_df(self) -> pd.DataFrame:
        with self._con() as con:
            return pd.read_sql_query("SELECT ts, role, action, doc_id, title, confidentiality, detail FROM audit "
                                     "ORDER BY id DESC", con)

    # ------------------------------------------------------------- search
    def _index(self):
        with self._con() as con:
            stamp = con.execute("SELECT COUNT(*), MAX(added_at) FROM documents").fetchone()
        if stamp == self._stamp and self._vec is not None:
            return
        d = self.all_docs(with_text=True)
        corpus = (d["title"].fillna("") + " " + d["title"].fillna("") + " " + d["course_id"].fillna("") + " "
                  + d["tags"].fillna("") + " " + d["text"].fillna(""))
        self._vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1, sublinear_tf=True)
        self._mat = self._vec.fit_transform(corpus) if len(d) else None
        self._ids = d["doc_id"].tolist()
        self._lsa = None
        if self._mat is not None and self._mat.shape[0] > 5:
            k = int(min(120, self._mat.shape[0] - 1, self._mat.shape[1] - 1))
            self._svd = TruncatedSVD(n_components=k, random_state=0)
            self._lsa = normalize(self._svd.fit_transform(self._mat))
        self._stamp = stamp

    @staticmethod
    def _snippet(text: str, query: str, width: int = 160) -> str:
        text = re.sub(r"\s+", " ", text or "")
        for w in re.findall(r"\w+", query.lower()):
            i = text.lower().find(w)
            if i >= 0:
                a = max(0, i - width // 3)
                return ("…" if a else "") + text[a:a + width] + "…"
        return text[:width] + "…"

    def search(self, query: str, role: str, doc_types=None, courses=None, terms=None,
               departments=None, top_k: int = 50, mode: str = "hybrid") -> pd.DataFrame:
        """mode: keyword (TF-IDF), semantic (latent semantic analysis) or hybrid (average of both)."""
        allowed = ROLES.get(role, ["Public"])
        d = self.all_docs(with_text=True)
        d = d[d["confidentiality"].isin(allowed)]
        if doc_types:
            d = d[d["doc_type"].isin(doc_types)]
        if courses:
            d = d[d["course_id"].isin(courses)]
        if terms:
            d = d[d["term"].isin(terms)]
        if departments:
            d = d[d["department"].isin(departments)]
        if d.empty:
            return d.assign(score=[], snippet=[])
        if query.strip():
            self._index()
            qv = self._vec.transform([query])
            kw = (self._mat @ qv.T).toarray().ravel()
            if mode != "keyword" and self._lsa is not None:
                sem = self._lsa @ normalize(self._svd.transform(qv)).ravel()
                sem = np.clip(sem, 0, None)
                sims = sem if mode == "semantic" else 0.5 * kw / (kw.max() or 1) + 0.5 * sem / (sem.max() or 1)
            else:
                sims = kw
            pos = {i: s for i, s in zip(self._ids, sims)}
            d = d.assign(score=d["doc_id"].map(pos))
            d = d[d["score"] > (0.02 if mode != "keyword" else 0)].sort_values("score", ascending=False)
            d["snippet"] = d["text"].map(lambda t: self._snippet(t, query))
        else:
            d = d.assign(score=np.nan, snippet=d["text"].str.slice(0, 160)).sort_values(
                ["year", "doc_id"], ascending=False)
        return d.drop(columns="text").head(top_k)

    def similar(self, doc_id: str, role: str, k: int = 5) -> pd.DataFrame:
        self._index()
        if doc_id not in self._ids:
            return pd.DataFrame()
        i = self._ids.index(doc_id)
        sims = (self._mat @ self._mat[i].T).toarray().ravel()
        order = np.argsort(-sims)
        d = self.all_docs().set_index("doc_id")
        allowed = ROLES.get(role, ["Public"])
        out = []
        for j in order:
            if self._ids[j] == doc_id:
                continue
            r = d.loc[self._ids[j]]
            if r["confidentiality"] in allowed:
                out.append(dict(doc_id=self._ids[j], title=r["title"], doc_type=r["doc_type"], similarity=sims[j]))
            if len(out) >= k:
                break
        return pd.DataFrame(out)

    def top_terms(self, doc_type: str | None = None, n: int = 15) -> pd.DataFrame:
        d = self.all_docs(with_text=True)
        if doc_type:
            d = d[d["doc_type"] == doc_type]
        if d.empty:
            return pd.DataFrame(columns=["term", "weight"])
        v = TfidfVectorizer(stop_words="english", max_features=2000, sublinear_tf=True)
        m = v.fit_transform(d["text"].fillna(""))
        w = np.asarray(m.mean(0)).ravel()
        idx = np.argsort(-w)[:n]
        names = np.array(v.get_feature_names_out())
        return pd.DataFrame({"term": names[idx], "weight": w[idx]})

    # --------------------------------------------------------- compliance
    def compliance(self, n_terms: int = 6):
        """Returns (matrix, missing) – which required documents are missing per course and term."""
        bl = self.ds.bylaws
        req = bl.qa_requirements
        docs = self.all_docs()
        e = self.ds.enr[["course_id", "term", "term_order"]].drop_duplicates()
        terms = (e[["term", "term_order"]].drop_duplicates().sort_values("term_order").tail(n_terms)["term"].tolist())
        have = set(zip(docs["course_id"], docs["term"], docs["doc_type"]))
        have_once = set(zip(docs["course_id"], docs["doc_type"]))
        rows, miss = [], []
        offered = e[e["term"].isin(terms)]
        for _, r in offered.iterrows():
            need = len(req["per_course_term"])
            got = 0
            for t in req["per_course_term"]:
                if (r.course_id, r.term, t) in have:
                    got += 1
                else:
                    miss.append(dict(course_id=r.course_id, course=bl.name(r.course_id), term=r.term, missing=t))
            rows.append(dict(course_id=r.course_id, term=r.term, coverage=got / need if need else 1.0))
        for cid in offered["course_id"].unique():
            for t in req["per_course_once"]:
                if (cid, t) not in have_once:
                    miss.append(dict(course_id=cid, course=bl.name(cid), term="(any)", missing=t))
        mat = pd.DataFrame(rows)
        if not mat.empty:
            mat = mat.pivot(index="course_id", columns="term", values="coverage").reindex(columns=terms)
        return mat, pd.DataFrame(miss, columns=["course_id", "course", "term", "missing"])
