"""
Threshold-based retriever.
Queries ChromaDB, filters results by similarity score,
and returns only chunks above the confidence threshold.

Key principle: Better to return nothing than return wrong information.
"""

from typing import List, Dict, Optional
from sentence_transformers import SentenceTransformer


class ThresholdRetriever:
    """
    Retrieve relevant chunks with strict confidence filtering.

    If no chunks pass the similarity threshold, signals "not found"
    so downstream components can return the appropriate message
    without ever calling the LLM.
    """

    def __init__(
        self,
        collection,
        embedding_model: SentenceTransformer,
        similarity_threshold: float = 0.35,
        top_k: int = 5,
    ):
        self.collection = collection
        self.model = embedding_model
        self.similarity_threshold = similarity_threshold
        self.top_k = top_k

    def retrieve(self, query: str, language_filter: Optional[str] = None) -> Dict:
        """
        Retrieve relevant document chunks for a query.

        Args:
            query: User question text
            language_filter: Optional source name ('english' or 'persian') to
                             filter chunks by document source

        Returns:
            {
                'retrieved_chunks': List[Dict],  # Chunks above threshold
                'has_relevant_results': bool,
                'num_results': int,
                'top_score': float,              # Highest similarity
                'all_scores': List[float],       # For debugging
            }
        """
        # Encode query with e5 query prefix
        query_embedding = self.model.encode(
            f"query: {query}",
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).tolist()

        # Build ChromaDB where clause for source language filtering
        # Filters by 'source' metadata field ('english' or 'persian')
        where_clause = None
        if language_filter:
            where_clause = {"source": language_filter}

        # Query ChromaDB
        try:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=self.top_k,
                where=where_clause,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as e:
            print(f"Retrieval error: {e}")
            return {
                "retrieved_chunks": [],
                "has_relevant_results": False,
                "num_results": 0,
                "top_score": 0.0,
                "all_scores": [],
            }

        # ChromaDB with cosine space returns distances where
        # distance = 1 - cosine_similarity, so similarity = 1 - distance
        distances = results["distances"][0] if results["distances"] else []
        similarities = [1.0 - d for d in distances]

        # Filter by threshold
        retrieved_chunks = []
        all_scores = []

        for idx, sim_score in enumerate(similarities):
            all_scores.append(sim_score)

            if sim_score >= self.similarity_threshold:
                chunk = {
                    "text": results["documents"][0][idx],
                    "similarity_score": round(sim_score, 4),
                    "page_num": results["metadatas"][0][idx].get("page_num", "?"),
                    "section_header": results["metadatas"][0][idx].get("section_header", "General"),
                    "language": results["metadatas"][0][idx].get("language", "unknown"),
                    "source": results["metadatas"][0][idx].get("source", "unknown"),
                    "chunk_id": results["ids"][0][idx],
                }
                retrieved_chunks.append(chunk)

        # Sort by similarity score descending
        retrieved_chunks.sort(key=lambda x: x["similarity_score"], reverse=True)

        return {
            "retrieved_chunks": retrieved_chunks,
            "has_relevant_results": len(retrieved_chunks) > 0,
            "num_results": len(retrieved_chunks),
            "top_score": max(all_scores) if all_scores else 0.0,
            "all_scores": all_scores,
        }
