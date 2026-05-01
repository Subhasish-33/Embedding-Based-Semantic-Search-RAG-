"""
RAG (Retrieval-Augmented Generation) Module.

Retrieves top-k chunks from FAISS and generates answers using
google/flan-t5-small to demonstrate the RAG pipeline.
"""

import logging
from typing import Tuple, List, Dict

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

from src.config import LLM_MODEL, MAX_NEW_TOKENS, LLM_MAX_INPUT_LENGTH, RAG_TOP_K

logger = logging.getLogger(__name__)


class RAGPipeline:
    """
    Retrieval-Augmented Generation pipeline.

    1. Retrieve top-k chunks from FAISS via SemanticSearchEngine.
    2. Format context + question into a prompt.
    3. Generate answer using Flan-T5.
    """

    def __init__(self, semantic_engine):
        """
        Args:
            semantic_engine: A loaded SemanticSearchEngine instance.
        """
        self.engine = semantic_engine
        self.tokenizer = None
        self.model = None

    def load_llm(self):
        """Load the Flan-T5 model and tokenizer."""
        logger.info(f"Loading LLM: {LLM_MODEL}")
        self.tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(LLM_MODEL)
        logger.info("LLM loaded successfully.")

    def _build_prompt(self, query: str, chunks: List[Dict]) -> str:
        """Build the RAG prompt from retrieved chunks."""
        context_parts = []
        for i, chunk in enumerate(chunks, 1):
            context_parts.append(f"[{i}] {chunk['text']}")

        context = "\n\n".join(context_parts)

        prompt = (
            "Using only the following context, answer the question. "
            "If the answer is not in the context, say 'I cannot answer "
            "this based on the provided context.'\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {query}\n\n"
            "Answer:"
        )
        return prompt

    def generate_answer(self, query: str, top_k: int = RAG_TOP_K) -> Tuple[str, List[Dict]]:
        """
        Full RAG pipeline: retrieve + generate.

        Args:
            query: User's natural language question.
            top_k: Number of chunks to retrieve for context.

        Returns:
            Tuple of (generated_answer, retrieved_chunks).
        """
        if self.model is None:
            self.load_llm()

        # Step 1: Retrieve
        chunks = self.engine.search(query, top_k=top_k)

        # Step 2: Build prompt
        prompt = self._build_prompt(query, chunks)

        # Step 3: Generate
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=LLM_MAX_INPUT_LENGTH,
        )

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            num_beams=2,
            early_stopping=True,
        )

        answer = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        return answer, chunks
