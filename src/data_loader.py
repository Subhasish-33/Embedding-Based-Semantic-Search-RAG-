"""
Data Loading & Chunking Module.

Loads the wiki_snippets dataset from HuggingFace and splits documents
into overlapping chunks using a Recursive Character Text Splitter.
"""

import logging
from typing import List, Dict, Optional
from tqdm import tqdm
from datasets import load_dataset
from src.config import (
    DATASET_NAME, DATASET_CONFIG, MAX_DOCUMENTS, MAX_DOCUMENTS_FULL,
    TEXT_COLUMN, CHUNK_SIZE, CHUNK_OVERLAP, SEPARATORS
)

logger = logging.getLogger(__name__)


class RecursiveCharacterTextSplitter:
    """
    Splits text into chunks by recursively trying separators.
    
    Attempts to split on the most semantically meaningful separator first
    (paragraph breaks), then falls back to less meaningful ones (sentences,
    words, characters) to maintain context within each chunk.
    """

    def __init__(
        self,
        chunk_size: int = CHUNK_SIZE,
        chunk_overlap: int = CHUNK_OVERLAP,
        separators: Optional[List[str]] = None,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or SEPARATORS

    def split_text(self, text: str) -> List[str]:
        """Split a single text into overlapping chunks."""
        chunks = self._recursive_split(text, self.separators)
        # Merge small chunks and apply overlap
        return self._merge_with_overlap(chunks)

    def _recursive_split(self, text: str, separators: List[str]) -> List[str]:
        """Recursively split text using the separator hierarchy."""
        if not text:
            return []

        # Base case: text fits in one chunk
        if len(text) <= self.chunk_size:
            return [text]

        # Try each separator in order of preference
        for i, separator in enumerate(separators):
            if separator == "":
                # Last resort: split by character
                return self._split_by_chars(text)

            if separator in text:
                parts = text.split(separator)
                result = []
                current = ""

                for part in parts:
                    candidate = (current + separator + part) if current else part

                    if len(candidate) <= self.chunk_size:
                        current = candidate
                    else:
                        if current:
                            result.append(current)
                        # If this single part is too large, recurse with
                        # the next level of separators
                        if len(part) > self.chunk_size:
                            remaining_separators = separators[i + 1:]
                            result.extend(
                                self._recursive_split(part, remaining_separators)
                            )
                            current = ""
                        else:
                            current = part

                if current:
                    result.append(current)

                return result

        return self._split_by_chars(text)

    def _split_by_chars(self, text: str) -> List[str]:
        """Hard split by character count (last resort)."""
        chunks = []
        for i in range(0, len(text), self.chunk_size):
            chunks.append(text[i : i + self.chunk_size])
        return chunks

    def _merge_with_overlap(self, chunks: List[str]) -> List[str]:
        """Merge adjacent chunks with overlap for context continuity."""
        if not chunks:
            return []

        merged = []
        for i, chunk in enumerate(chunks):
            if i == 0:
                merged.append(chunk.strip())
            else:
                # Prepend overlap from previous chunk
                prev = chunks[i - 1]
                overlap_text = prev[-self.chunk_overlap :] if len(prev) > self.chunk_overlap else prev
                merged_chunk = (overlap_text + " " + chunk).strip()

                # Trim to chunk_size if the overlap made it too long
                if len(merged_chunk) > self.chunk_size + self.chunk_overlap:
                    merged_chunk = merged_chunk[: self.chunk_size + self.chunk_overlap]

                merged.append(merged_chunk)

        return merged


def load_dataset_from_hf(full_mode: bool = False) -> List[str]:
    """
    Load the wiki_snippets dataset from HuggingFace using streaming.

    Uses streaming mode to avoid downloading the entire dataset (~7GB).
    Only fetches the number of records needed.

    Args:
        full_mode: If True, loads MAX_DOCUMENTS_FULL (60k) documents.
                   Otherwise loads MAX_DOCUMENTS (10k) for fast iteration.

    Returns:
        List of raw document text strings.
    """
    max_docs = MAX_DOCUMENTS_FULL if full_mode else MAX_DOCUMENTS
    logger.info(f"Loading {max_docs:,} documents from {DATASET_NAME}/{DATASET_CONFIG} (streaming)...")

    dataset = load_dataset(
        DATASET_NAME,
        DATASET_CONFIG,
        split="train",
        streaming=True,
    )

    documents = []
    for record in tqdm(dataset, desc="Streaming documents", total=max_docs):
        text = record.get(TEXT_COLUMN, "")
        if text and len(text.strip()) > 50:  # Filter out very short/empty snippets
            documents.append(text.strip())
        if len(documents) >= max_docs:
            break

    logger.info(f"Loaded {len(documents):,} valid documents.")
    return documents


def prepare_corpus(full_mode: bool = False) -> List[Dict]:
    """
    Full data preparation pipeline: load → chunk → index.

    Args:
        full_mode: Whether to use the full 60k dataset.

    Returns:
        List of dicts with keys: 'chunk_id', 'source_doc_id', 'text'
    """
    # Step 1: Load raw documents
    documents = load_dataset_from_hf(full_mode=full_mode)

    # Step 2: Chunk each document
    splitter = RecursiveCharacterTextSplitter()
    corpus = []
    chunk_id = 0

    for doc_id, doc_text in enumerate(
        tqdm(documents, desc="Chunking documents")
    ):
        chunks = splitter.split_text(doc_text)
        for chunk_text in chunks:
            corpus.append({
                "chunk_id": chunk_id,
                "source_doc_id": doc_id,
                "text": chunk_text,
            })
            chunk_id += 1

    logger.info(
        f"Prepared {len(corpus):,} chunks from {len(documents):,} documents. "
        f"Avg chunks/doc: {len(corpus) / max(len(documents), 1):.1f}"
    )
    return corpus
