"""
Evaluation Harness Module.

Implements Precision@K and Mean Reciprocal Rank metrics with a suite of
30 User Intent Simulation queries to compare BM25 vs Semantic Search.
"""

import logging
from typing import List, Dict, Set, Tuple

logger = logging.getLogger(__name__)


# ─── Evaluation Queries ──────────────────────────────────────────────────────
# Each query is a dict with:
#   - "query": the semantic query the user types
#   - "relevant_keywords": keywords that MUST appear in a truly relevant chunk
#
# This simulates user intent: the query uses different words than what
# appears in the documents, testing semantic understanding.

EVAL_QUERIES = [
    {"query": "canine behavior and training", "relevant_keywords": ["dog", "puppy", "breed"]},
    {"query": "financial health indicators", "relevant_keywords": ["bank", "economy", "fiscal", "gdp", "revenue"]},
    {"query": "cardiovascular disease prevention", "relevant_keywords": ["heart", "blood", "cardiac", "artery"]},
    {"query": "artificial intelligence applications", "relevant_keywords": ["machine learning", "neural", "algorithm", "computer"]},
    {"query": "global warming effects", "relevant_keywords": ["climate", "temperature", "carbon", "greenhouse"]},
    {"query": "ancient civilizations", "relevant_keywords": ["rome", "egypt", "greek", "mesopotamia", "dynasty"]},
    {"query": "space exploration missions", "relevant_keywords": ["nasa", "rocket", "orbit", "astronaut", "satellite"]},
    {"query": "renewable energy sources", "relevant_keywords": ["solar", "wind", "hydro", "energy", "power"]},
    {"query": "infectious disease outbreaks", "relevant_keywords": ["virus", "pandemic", "epidemic", "infection", "disease"]},
    {"query": "automobile engineering innovations", "relevant_keywords": ["car", "vehicle", "engine", "motor", "automotive"]},
    {"query": "marine ecosystem biodiversity", "relevant_keywords": ["ocean", "sea", "fish", "coral", "marine"]},
    {"query": "political governance systems", "relevant_keywords": ["government", "democracy", "parliament", "political", "election"]},
    {"query": "musical composition theory", "relevant_keywords": ["music", "melody", "harmony", "rhythm", "composer"]},
    {"query": "pharmaceutical drug development", "relevant_keywords": ["drug", "medicine", "clinical", "pharma", "treatment"]},
    {"query": "educational pedagogy methods", "relevant_keywords": ["school", "teaching", "student", "education", "learning"]},
    {"query": "military conflicts and warfare", "relevant_keywords": ["war", "battle", "army", "military", "soldier"]},
    {"query": "culinary arts and gastronomy", "relevant_keywords": ["food", "cook", "recipe", "cuisine", "chef"]},
    {"query": "telecommunications infrastructure", "relevant_keywords": ["phone", "network", "wireless", "telecom", "signal"]},
    {"query": "literary fiction analysis", "relevant_keywords": ["novel", "book", "author", "literature", "story"]},
    {"query": "athletic competition records", "relevant_keywords": ["sport", "olympic", "champion", "athlete", "competition"]},
    {"query": "geological formation processes", "relevant_keywords": ["rock", "mineral", "earthquake", "volcanic", "geology"]},
    {"query": "neurological brain disorders", "relevant_keywords": ["brain", "neuron", "cognitive", "neuro", "mental"]},
    {"query": "economic trade agreements", "relevant_keywords": ["trade", "export", "import", "tariff", "commerce"]},
    {"query": "architectural design principles", "relevant_keywords": ["building", "architect", "structure", "design", "construction"]},
    {"query": "aviation safety protocols", "relevant_keywords": ["aircraft", "flight", "aviation", "pilot", "airport"]},
    {"query": "botanical plant classification", "relevant_keywords": ["plant", "flower", "species", "botanical", "leaf"]},
    {"query": "digital photography techniques", "relevant_keywords": ["camera", "photo", "image", "lens", "exposure"]},
    {"query": "quantum mechanics fundamentals", "relevant_keywords": ["quantum", "particle", "physics", "electron", "wave"]},
    {"query": "legal jurisprudence concepts", "relevant_keywords": ["law", "court", "legal", "judge", "justice"]},
    {"query": "agricultural crop management", "relevant_keywords": ["farm", "crop", "agriculture", "harvest", "soil"]},
]


def _is_relevant(text: str, keywords: List[str]) -> bool:
    """Check if a chunk is relevant by keyword presence."""
    text_lower = text.lower()
    return any(kw.lower() in text_lower for kw in keywords)


def precision_at_k(retrieved: List[Dict], relevant_keywords: List[str], k: int = 5) -> float:
    """Fraction of top-k results that are relevant."""
    top_k = retrieved[:k]
    if not top_k:
        return 0.0
    relevant_count = sum(1 for r in top_k if _is_relevant(r["text"], relevant_keywords))
    return relevant_count / k


def mean_reciprocal_rank(retrieved: List[Dict], relevant_keywords: List[str]) -> float:
    """1 / rank of the first relevant result."""
    for i, r in enumerate(retrieved):
        if _is_relevant(r["text"], relevant_keywords):
            return 1.0 / (i + 1)
    return 0.0


def run_evaluation(
    semantic_engine,
    bm25_retriever,
    top_k: int = 5,
) -> Dict:
    """
    Run the full evaluation harness.

    Args:
        semantic_engine: SemanticSearchEngine instance (loaded with index).
        bm25_retriever: BM25Retriever instance (with built index).
        top_k: Number of results to retrieve per query.

    Returns:
        Dict with per-query and aggregated metrics.
    """
    results = {
        "queries": [],
        "semantic": {"p_at_k": [], "mrr": []},
        "bm25": {"p_at_k": [], "mrr": []},
    }

    for q in EVAL_QUERIES:
        query = q["query"]
        keywords = q["relevant_keywords"]

        # Semantic search
        sem_results = semantic_engine.search(query, top_k=top_k)
        sem_p = precision_at_k(sem_results, keywords, k=top_k)
        sem_mrr = mean_reciprocal_rank(sem_results, keywords)

        # BM25 search
        bm25_results = bm25_retriever.search(query, top_k=top_k)
        bm25_p = precision_at_k(bm25_results, keywords, k=top_k)
        bm25_mrr = mean_reciprocal_rank(bm25_results, keywords)

        results["queries"].append({
            "query": query,
            "semantic_p_at_k": sem_p,
            "semantic_mrr": sem_mrr,
            "bm25_p_at_k": bm25_p,
            "bm25_mrr": bm25_mrr,
        })
        results["semantic"]["p_at_k"].append(sem_p)
        results["semantic"]["mrr"].append(sem_mrr)
        results["bm25"]["p_at_k"].append(bm25_p)
        results["bm25"]["mrr"].append(bm25_mrr)

    # Aggregate
    n = len(EVAL_QUERIES)
    results["summary"] = {
        "semantic_avg_p_at_k": sum(results["semantic"]["p_at_k"]) / n,
        "semantic_avg_mrr": sum(results["semantic"]["mrr"]) / n,
        "bm25_avg_p_at_k": sum(results["bm25"]["p_at_k"]) / n,
        "bm25_avg_mrr": sum(results["bm25"]["mrr"]) / n,
    }

    s = results["summary"]
    bm25_p = s["bm25_avg_p_at_k"]
    sem_p = s["semantic_avg_p_at_k"]
    improvement = ((sem_p - bm25_p) / bm25_p * 100) if bm25_p > 0 else float("inf")
    results["summary"]["p_at_k_improvement_pct"] = improvement

    bm25_m = s["bm25_avg_mrr"]
    sem_m = s["semantic_avg_mrr"]
    mrr_improvement = ((sem_m - bm25_m) / bm25_m * 100) if bm25_m > 0 else float("inf")
    results["summary"]["mrr_improvement_pct"] = mrr_improvement

    logger.info(
        f"Evaluation complete | Semantic P@{top_k}: {sem_p:.3f} | BM25 P@{top_k}: {bm25_p:.3f} | "
        f"Improvement: {improvement:.1f}%"
    )
    return results
