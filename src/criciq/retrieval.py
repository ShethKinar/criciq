"""Search: exact words (BM25), meaning (vectors), or both merged by rank.

Without a key, "auto" uses BM25: on our test questions the offline vectors (TF-IDF + SVD) made results
slightly worse, not better. With Gemini embeddings (python -m criciq.embed) "auto" uses the hybrid.
"""

import re
from collections import defaultdict

import joblib
import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer

from .config import MODEL_DIR, SEED
from .documents import Document

INDEX_PATH = MODEL_DIR / "search_index.joblib"
RRF_K = 60  # standard constant of reciprocal rank fusion
STOP = set(
    "a an and are as at be by did do does for from had has have he how i in is it its me of on or she that the "
    "their there they this to was were what when where which who why with you".split()
)


def tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    # Light plural stripping, so "wides" finds "wide".
    return [
        w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in words if w not in STOP
    ]


class SearchIndex:
    def __init__(self, documents: list[Document]):
        self.documents = documents
        texts = [f"{d.title}. {d.text}" for d in documents]
        self.bm25 = BM25Okapi([tokens(t) for t in texts])
        self.vectorizer = make_pipeline(
            TfidfVectorizer(tokenizer=tokens, token_pattern=None, sublinear_tf=True),
            TruncatedSVD(min(200, len(documents) - 1), random_state=SEED),
            Normalizer(copy=False),
        )
        self.vectors = self.vectorizer.fit_transform(texts)
        self.embeddings: np.ndarray | None = None  # filled by add_embeddings

    def add_embeddings(self, embed) -> None:
        """embed: list of texts -> array, e.g. agent.gemini_embedder()."""
        self.embeddings = _unit(embed([f"{d.title}. {d.text}" for d in self.documents]))

    def _rankings(self, query: str, mode: str, embed) -> list[np.ndarray]:
        words = tokens(query)
        rankings = []
        if mode in ("bm25", "hybrid"):
            rankings.append(self.bm25.get_scores(words))
        if mode in ("vector", "hybrid"):
            if self.embeddings is not None and embed is not None:
                rankings.append(self.embeddings @ _unit(embed([query]))[0])
            else:
                rankings.append(self.vectors @ self.vectorizer.transform([query])[0])
        return rankings

    def search(self, query: str, k: int = 5, kind: str | None = None, mode="auto", embed=None) -> list[Document]:
        if not tokens(query):
            return []
        if mode == "auto":
            mode = "hybrid" if self.embeddings is not None and embed is not None else "bm25"
        fused: dict[int, float] = defaultdict(float)
        for scores in self._rankings(query, mode, embed):
            order = [i for i in np.argsort(-scores, kind="stable") if kind in (None, self.documents[i].kind)]
            for rank, i in enumerate(order[:50]):
                if scores[i] > 0:
                    fused[i] += 1 / (RRF_K + rank)
        return [self.documents[i] for i in sorted(fused, key=lambda i: -fused[i])[:k]]


def _unit(x) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-9)


def save(index: SearchIndex) -> None:
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(index, INDEX_PATH)


def load_index() -> SearchIndex:
    return joblib.load(INDEX_PATH)


def evaluate(index: SearchIndex, questions: list[dict], k: int = 5, embed=None) -> dict:
    """Share of questions whose right document is in the top k, and mean reciprocal rank."""
    report = {}
    for mode in ("bm25", "vector", "hybrid"):
        ranks = []
        for q in questions:
            ids = [d.id for d in index.search(q["question"], k, mode=mode, embed=embed)]
            ranks.append(ids.index(q["document"]) + 1 if q["document"] in ids else None)
        report[mode] = {
            f"recall@{k}": round(sum(r is not None for r in ranks) / len(ranks), 3),
            "mrr": round(sum(1 / r for r in ranks if r) / len(ranks), 3),
        }
    return {"questions": len(questions), **report}
