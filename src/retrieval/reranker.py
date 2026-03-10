"""
Cross-encoder re-ranker for second-stage retrieval refinement.

Takes query + retrieved chunks, scores each pair with a cross-encoder,
and re-sorts by relevance score. This provides much higher quality
ranking than bi-encoder similarity alone.
"""

from typing import List, Dict, Optional
from sentence_transformers import CrossEncoder


class CrossEncoderReranker:
    """
    Re-rank retrieved chunks using a multilingual cross-encoder.

    The cross-encoder processes (query, chunk) pairs jointly,
    producing more accurate relevance scores than separate embeddings.
    """

    def __init__(
        self,
        model_name: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
    ):
        print(f"  Loading cross-encoder: {model_name}")
        self.model = CrossEncoder(model_name)

    def rerank(
        self,
        query: str,
        chunks: List[Dict],
        top_k: Optional[int] = None,
    ) -> List[Dict]:
        """
        Re-rank retrieved chunks by relevance to query.

        Args:
            query: Original user question
            chunks: List of chunk dicts (must have 'text' field)
            top_k: If set, return only top-k after reranking

        Returns:
            Re-ranked chunks with 'rerank_score' field added
        """
        if not chunks:
            return chunks

        # Build (query, chunk_text) pairs
        pairs = [(query, chunk["text"]) for chunk in chunks]

        # Score all pairs
        scores = self.model.predict(pairs)

        # Attach scores to chunks
        for i, chunk in enumerate(chunks):
            chunk["rerank_score"] = float(scores[i])

        # Sort by rerank score descending
        chunks_sorted = sorted(chunks, key=lambda x: x["rerank_score"], reverse=True)

        if top_k:
            return chunks_sorted[:top_k]
        return chunks_sorted
