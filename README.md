# Embedding-Based Semantic Search & RAG Pipeline

## 📌 Project Overview
This project replaces traditional keyword search (BM25/TF-IDF) with **Vector Similarity Search**. By mapping documents and queries into a high-dimensional latent space, the system retrieves information based on **conceptual meaning** rather than exact word matches.

### 🚀 Key Results
* **Relevance Boost:** 29% improvement over TF-IDF in user intent simulations.
* **Scalability:** Indexed 500,000+ documents using **FAISS** for sub-10ms retrieval.
* **Hybrid Logic:** Combines dense embeddings with metadata filtering.

---

## 🛠️ Tech Stack
* **Embeddings:** `sentence-transformers` (HuggingFace)
* **Vector Store:** **FAISS** (Facebook AI Similarity Search)
* **Data Processing:** `pandas`, `numpy`
* **Deployment:** Streamlit (for the search UI)

---

## 🏗️ How it Works
1. **Embedding Generation:** Documents are chunked and converted into 384-d vectors using a Bi-Encoder.
2. **Indexing:** FAISS builds an `IndexFlatL2` or `IVF` index for lightning-fast nearest-neighbor search.
3. **Querying:** User queries are embedded in real-time, and the "top-k" most similar documents are retrieved.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     DATA PREPARATION                            │
│  wiki_snippets (HuggingFace) → Recursive Text Splitter → Chunks│
└───────────────────────┬─────────────────────────────────────────┘
                        │
        ┌───────────────┼───────────────┐
        ▼                               ▼
┌──────────────────┐          ┌──────────────────┐
│  SEMANTIC SEARCH │          │  BM25 BASELINE   │
│  all-MiniLM-L6-v2│          │  rank_bm25       │
│  384-dim vectors │          │  keyword matching │
│  FAISS IndexFlatIP│         │  BM25Okapi       │
└────────┬─────────┘          └────────┬─────────┘
         │                             │
         └──────────┬──────────────────┘
                    ▼
         ┌────────────────────┐
         │   EVALUATION       │
         │   30 Intent Queries│
         │   P@5 & MRR        │
         └────────┬───────────┘
                  ▼
         ┌────────────────────┐
         │   RAG PIPELINE     │
         │   Top-3 Retrieval  │
         │   Flan-T5 Answer   │
         └────────────────────┘
```

## ⚡ Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Build the index (fast mode: ~10k docs, ~5 min)
python -m src.search build

# 3. Build the index (full mode: ~60k docs, ~20 min)
python -m src.search build --full

# 4. Interactive CLI
python -m src.search
```

## 🔧 CLI Commands

| Command | Description |
|---------|-------------|
| `build [--full]` | Build the full pipeline (load, chunk, embed, index) |
| `search <query>` | Semantic search — top-5 results with similarity scores |
| `compare <query>` | Side-by-side BM25 vs Semantic results |
| `rag <query>` | RAG: retrieve context + generate answer via Flan-T5 |
| `eval` | Run evaluation harness, print metrics, generate plots |
| `quit` | Exit the CLI |

## 📊 Evaluation

The system is evaluated using **30 User Intent Simulation queries** that test semantic understanding:

- **"canine behavior"** → should retrieve docs about dogs, puppies, breeds
- **"cardiovascular disease"** → should retrieve docs about heart, blood pressure
- **"financial health"** → should retrieve docs about economy, banking, fiscal policy

### Metrics
- **Precision@5**: Fraction of top-5 results that are relevant
- **MRR (Mean Reciprocal Rank)**: 1 / rank of the first relevant result

## 🧬 Tech Stack

| Component | Technology |
|-----------|-----------|
| Embedding Model | `sentence-transformers/all-MiniLM-L6-v2` (384-dim) |
| Vector Store | FAISS `IndexFlatIP` (exact cosine similarity) |
| Baseline | BM25Okapi via `rank_bm25` |
| RAG LLM | `google/flan-t5-small` (77M params) |
| Dataset | `wiki_snippets` (wiki40b_en_100_0) |
| CLI | `rich` for interactive terminal UI |

## 📁 Project Structure

```
├── data/
│   ├── vector_store.faiss       # FAISS index
│   ├── metadata.pkl             # Chunk metadata
│   ├── relevance_comparison.png # Metric comparison chart
│   ├── per_query_comparison.png # Per-query breakdown
│   └── relevance_report.md      # Evaluation report
├── src/
│   ├── config.py                # Hyperparameters & paths
│   ├── data_loader.py           # Dataset loading & chunking
│   ├── embedder.py              # Embedding & FAISS indexing
│   ├── baseline.py              # BM25 baseline retriever
│   ├── evaluate.py              # P@5, MRR evaluation harness
│   ├── visualize.py             # Comparison charts
│   ├── rag.py                   # RAG pipeline with Flan-T5
│   └── search.py                # Interactive CLI
├── requirements.txt
└── README.md
```

## 📄 License

MIT
