"""
Embedding Generation & FAISS Indexing Module.

Uses sentence-transformers/all-MiniLM-L6-v2 to generate 384-dimensional
dense embeddings and stores them in a FAISS index for similarity search.
"""

import logging
import pickle
from typing import List, Dict, Tuple, Optional

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from src.config import (
    EMBEDDING_MODEL, EMBEDDING_DIM, ENCODE_BATCH_SIZE,
    FAISS_INDEX_PATH, METADATA_PATH, TOP_K,
    USE_IVF, NLIST, NPROBE,
)

logger = logging.getLogger(__name__)


class SemanticSearchEngine:
    """
    End-to-end semantic search engine using Sentence-Transformers + FAISS.

    Handles encoding, indexing, persistence, and search.
    """

    def __init__(self, model_name: str = EMBEDDING_MODEL):
        """Load the sentence-transformer model."""
        logger.info(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.index: Optional[faiss.Index] = None
        self.metadata: List[Dict] = []

    def encode_corpus(self, texts: List[str]) -> np.ndarray:
        """
        Batch-encode all texts into 384-dimensional dense vectors.

        Args:
            texts: List of text strings to encode.

        Returns:
            NumPy array of shape (n_texts, 384).
        """
        logger.info(f"Encoding {len(texts):,} texts with batch_size={ENCODE_BATCH_SIZE}...")
        embeddings = self.model.encode(
            texts,
            batch_size=ENCODE_BATCH_SIZE,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,  # L2 normalize for cosine similarity
        )
        logger.info(f"Encoded embeddings shape: {embeddings.shape}")
        return embeddings.astype(np.float32)

    def build_index(self, embeddings: np.ndarray, use_ivf: bool = USE_IVF) -> faiss.Index:
        """
        Build a FAISS index from embeddings.

        Args:
            embeddings: NumPy array of shape (n, dim).
            use_ivf: If True, use IndexIVFFlat for approximate search.
                     If False, use IndexFlatIP for exact search (cosine sim
                     since vectors are normalized).

        Returns:
            The built FAISS index.
        """
        n_vectors, dim = embeddings.shape
        assert dim == EMBEDDING_DIM, f"Expected dim={EMBEDDING_DIM}, got {dim}"

        if use_ivf and n_vectors > NLIST * 40:
            # IVF requires training with a sufficient number of vectors
            logger.info(
                f"Building IndexIVFFlat with nlist={NLIST} for {n_vectors:,} vectors..."
            )
            quantizer = faiss.IndexFlatIP(dim)
            self.index = faiss.IndexIVFFlat(quantizer, dim, NLIST, faiss.METRIC_INNER_PRODUCT)
            self.index.nprobe = NPROBE

            # Train the index
            logger.info("Training IVF index...")
            self.index.train(embeddings)
            self.index.add(embeddings)
        else:
            # Exact search with Inner Product (equivalent to cosine sim for
            # L2-normalized vectors)
            logger.info(f"Building IndexFlatIP for {n_vectors:,} vectors...")
            self.index = faiss.IndexFlatIP(dim)
            self.index.add(embeddings)

        logger.info(f"Index built. Total vectors: {self.index.ntotal:,}")
        return self.index

    def save_index(
        self,
        index_path: str = FAISS_INDEX_PATH,
        metadata_path: str = METADATA_PATH,
    ):
        """Persist the FAISS index and metadata to disk."""
        if self.index is None:
            raise ValueError("No index to save. Build the index first.")

        faiss.write_index(self.index, index_path)
        logger.info(f"FAISS index saved to {index_path}")

        with open(metadata_path, "wb") as f:
            pickle.dump(self.metadata, f)
        logger.info(f"Metadata saved to {metadata_path} ({len(self.metadata):,} entries)")

    def load_index(
        self,
        index_path: str = FAISS_INDEX_PATH,
        metadata_path: str = METADATA_PATH,
    ):
        """Load a persisted FAISS index and metadata from disk."""
        self.index = faiss.read_index(index_path)
        logger.info(f"FAISS index loaded from {index_path} ({self.index.ntotal:,} vectors)")

        with open(metadata_path, "rb") as f:
            self.metadata = pickle.load(f)
        logger.info(f"Metadata loaded: {len(self.metadata):,} entries")

    def search(
        self,
        query: str,
        top_k: int = TOP_K,
    ) -> List[Dict]:
        """
        Perform semantic search for a query.

        Args:
            query: Natural language query string.
            top_k: Number of results to return.

        Returns:
            List of dicts with keys: 'chunk_id', 'text', 'score', 'source_doc_id'
        """
        if self.index is None:
            raise ValueError("No index loaded. Build or load an index first.")

        # Encode the query
        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)

        # Search
        scores, indices = self.index.search(query_embedding, top_k)

        # Build results
        results = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx == -1:  # FAISS returns -1 for not-found
                continue
            meta = self.metadata[idx]
            results.append({
                "rank": rank + 1,
                "chunk_id": meta["chunk_id"],
                "source_doc_id": meta["source_doc_id"],
                "text": meta["text"],
                "score": float(score),
            })

        return results

    def build_full_pipeline(self, corpus: List[Dict]):
        """
        Run the full embedding + indexing pipeline.

        Args:
            corpus: List of dicts from data_loader.prepare_corpus()
        """
        self.metadata = corpus
        texts = [chunk["text"] for chunk in corpus]

        # Encode
        embeddings = self.encode_corpus(texts)

        # Build index
        self.build_index(embeddings)

        # Persist
        self.save_index()

        logger.info("Full pipeline complete.")
