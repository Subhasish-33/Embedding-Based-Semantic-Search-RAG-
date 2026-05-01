"""
BM25 Baseline Retriever Module.

Implements a BM25Okapi keyword-based retriever using the rank_bm25 library.
Used as the baseline for comparison against semantic search.
"""

import logging
import re
from typing import List, Dict, Optional

from rank_bm25 import BM25Okapi

from src.config import TOP_K

logger = logging.getLogger(__name__)


def tokenize(text: str) -> List[str]:
    """Simple tokenizer: lowercase, remove non-alphanumeric, split whitespace."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return [t for t in text.split() if len(t) > 1]


class BM25Retriever:
    """BM25-based keyword retriever for baseline comparison."""

    def __init__(self):
        self.bm25: Optional[BM25Okapi] = None
        self.corpus: List[Dict] = []

    def build_index(self, corpus: List[Dict]):
        self.corpus = corpus
        logger.info(f"Tokenizing {len(corpus):,} documents for BM25...")
        tokenized = [tokenize(doc["text"]) for doc in corpus]
        self.bm25 = BM25Okapi(tokenized)
        logger.info("BM25 index built successfully.")

    def search(self, query: str, top_k: int = TOP_K) -> List[Dict]:
        if self.bm25 is None:
            raise ValueError("BM25 index not built. Call build_index() first.")

        scores = self.bm25.get_scores(tokenize(query))
        top_indices = scores.argsort()[::-1][:top_k]

        results = []
        for rank, idx in enumerate(top_indices):
            doc = self.corpus[idx]
            results.append({
                "rank": rank + 1,
                "chunk_id": doc["chunk_id"],
                "source_doc_id": doc["source_doc_id"],
                "text": doc["text"],
                "score": float(scores[idx]),
            })
        return results
