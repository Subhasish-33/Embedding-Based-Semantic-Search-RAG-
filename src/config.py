"""
Centralized configuration for the Semantic Search & RAG Pipeline.
All hyperparameters, paths, and constants are defined here.
"""

import os

# ─── Project Paths ───────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
FAISS_INDEX_PATH = os.path.join(DATA_DIR, "vector_store.faiss")
METADATA_PATH = os.path.join(DATA_DIR, "metadata.pkl")
PLOTS_DIR = DATA_DIR  # Save plots alongside data artifacts

# ─── Dataset Configuration ───────────────────────────────────────────────────
DATASET_NAME = "wiki_snippets"
DATASET_CONFIG = "wiki40b_en_100_0"
MAX_DOCUMENTS = 10_000          # Default: 10k docs for fast iteration
MAX_DOCUMENTS_FULL = 60_000     # Full mode: 60k docs (~50k+ chunks)
TEXT_COLUMN = "passage_text"    # Column containing the text in wiki_snippets

# ─── Chunking Configuration ─────────────────────────────────────────────────
CHUNK_SIZE = 500                # Characters per chunk
CHUNK_OVERLAP = 50              # 10% overlap (characters)
SEPARATORS = ["\n\n", "\n", ". ", " ", ""]

# ─── Embedding Model ────────────────────────────────────────────────────────
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384
ENCODE_BATCH_SIZE = 256         # Batch size for encoding

# ─── FAISS Configuration ────────────────────────────────────────────────────
USE_IVF = False                 # Use IndexIVFFlat for approximate search
NLIST = 100                     # Number of Voronoi cells for IVF
NPROBE = 10                     # Number of cells to search at query time

# ─── Retrieval Configuration ────────────────────────────────────────────────
TOP_K = 5                       # Default number of results to retrieve
RAG_TOP_K = 3                   # Number of chunks for RAG context

# ─── RAG / LLM Configuration ────────────────────────────────────────────────
LLM_MODEL = "google/flan-t5-small"
MAX_NEW_TOKENS = 150
LLM_MAX_INPUT_LENGTH = 512

# ─── Ensure data directory exists ───────────────────────────────────────────
os.makedirs(DATA_DIR, exist_ok=True)
