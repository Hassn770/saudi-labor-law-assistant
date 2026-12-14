"""Keyword (BM25), semantic (embeddings) and hybrid retrieval over articles."""
import json
from functools import cached_property

import numpy as np
from rank_bm25 import BM25Okapi

from app.arabic import expand_query, tokenize
from app.config import ARTICLES_PATH, EMBEDDINGS_PATH

REWRITE_WEIGHT = 0.8


def _doc_text(a: dict) -> str:
    return f"{a['law']} - {a['label']} - {a['section']}\n{a['text']}"


class Retriever:
    def __init__(self, articles: list[dict] | None = None):
        if articles is None:
            if not ARTICLES_PATH.exists():
                raise FileNotFoundError("No index yet. Run: python -m app.ingest <file> --law <name>")
            articles = json.loads(ARTICLES_PATH.read_text("utf-8"))
        # Texts no longer in force (merged into other articles or repealed) are kept on disk only.
        self.articles = [a for a in articles if a.get("status") != "superseded"]
        self.bm25 = BM25Okapi([tokenize(_doc_text(a)) for a in self.articles])

    # ---------- semantic ----------
    @cached_property
    def _encoder(self):
        try:
            from app.embedder import Embedder

            return Embedder()
        except Exception as e:  # missing package or model download failed: keyword search still works
            print(f"[retrieve] semantic search unavailable: {e}")
            return None

    @cached_property
    def _embeddings(self) -> np.ndarray | None:
        if self._encoder is None:
            return None
        ids = [a["id"] for a in self.articles]
        if EMBEDDINGS_PATH.exists():  # precomputed and committed, so servers never re-encode 240 articles
            saved = np.load(EMBEDDINGS_PATH, allow_pickle=False)
            if list(saved["ids"]) == ids:
                return saved["vectors"]
        emb = self._encoder.encode(["passage: " + _doc_text(a) for a in self.articles])
        try:
            EMBEDDINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
            np.savez(EMBEDDINGS_PATH, ids=np.array(ids), vectors=emb)
        except OSError:
            pass  # read-only filesystem (e.g. Vercel): keep it in memory
        return emb

    @property
    def dense_available(self) -> bool:
        return self._embeddings is not None

    # ---------- ranking ----------
    def _rank_bm25(self, query: str) -> list[int]:
        scores = self.bm25.get_scores(tokenize(expand_query(query)))
        return [int(i) for i in np.argsort(-scores) if scores[i] > 0]

    def _rank_dense(self, query: str) -> list[int]:
        q = self._encoder.encode(["query: " + query])[0]
        return [int(i) for i in np.argsort(-(self._embeddings @ q))]

    def search(self, query: str, k: int = 5, mode: str = "hybrid", rewritten: str | None = None) -> list[dict]:
        """`rewritten`: optional formal rewording of the query; its rankings are fused with the original's."""
        if mode in ("dense", "hybrid") and not self.dense_available:
            mode = "bm25"
        # The rewrite varies between calls, so it counts a little less than the user's own words.
        # 0.8 was picked on evals/questions.jsonl with 3 rewrite samples per question (72/72 at top 8).
        queries = [(query, 1.0)] + ([(rewritten, REWRITE_WEIGHT)] if rewritten else [])
        rankings = []
        for q, w in queries:
            if mode in ("bm25", "hybrid"):
                rankings.append((self._rank_bm25(q)[:50], w))
            if mode in ("dense", "hybrid"):
                rankings.append((self._rank_dense(q)[:50], w))
        if len(rankings) == 1:
            ranked = rankings[0][0]
        else:  # weighted Reciprocal Rank Fusion
            fused: dict[int, float] = {}
            for ranking, w in rankings:
                for r, i in enumerate(ranking):
                    fused[i] = fused.get(i, 0.0) + w / (60 + r)
            ranked = sorted(fused, key=fused.get, reverse=True)
        return [self.articles[i] for i in ranked[:k]]
