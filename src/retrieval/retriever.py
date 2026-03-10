"""
Retrieval modules for the RAG Q&A system.

ThresholdRetriever: Dense-only retrieval via ChromaDB (original).
HybridRetriever: Dense + BM25 keyword search with optional cross-encoder reranking.

Key principle: Better to return nothing than return wrong information.
"""

from typing import List, Dict, Optional
from sentence_transformers import SentenceTransformer


class ThresholdRetriever:
    """
    Retrieve relevant chunks with strict confidence filtering.
    Dense (semantic) retrieval only — via ChromaDB cosine similarity.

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
                'retrieved_chunks': List[Dict],
                'has_relevant_results': bool,
                'num_results': int,
                'top_score': float,
                'all_scores': List[float],
            }
        """
        # Encode query with e5 query prefix
        query_embedding = self.model.encode(
            f"query: {query}",
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).tolist()

        where_clause = None
        if language_filter:
            where_clause = {"source": language_filter}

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

        distances = results["distances"][0] if results["distances"] else []
        similarities = [1.0 - d for d in distances]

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

        retrieved_chunks.sort(key=lambda x: x["similarity_score"], reverse=True)

        return {
            "retrieved_chunks": retrieved_chunks,
            "has_relevant_results": len(retrieved_chunks) > 0,
            "num_results": len(retrieved_chunks),
            "top_score": max(all_scores) if all_scores else 0.0,
            "all_scores": all_scores,
        }


class HybridRetriever:
    """
    Hybrid retriever combining dense (ChromaDB) + lexical (BM25) search.

    Optionally applies cross-encoder reranking as a second stage.
    Falls back to dense-only if BM25 index is not available.

    Score combination: hybrid_score = alpha * dense + (1-alpha) * bm25
    where scores are normalized to [0, 1] before combining.
    """

    def __init__(
        self,
        collection,
        embedding_model: SentenceTransformer,
        bm25_index,
        similarity_threshold: float = 0.35,
        top_k: int = 5,
        dense_weight: float = 0.6,
        bm25_weight: float = 0.4,
        reranker=None,
    ):
        self.collection = collection
        self.model = embedding_model
        self.bm25_index = bm25_index
        self.similarity_threshold = similarity_threshold
        self.top_k = top_k
        self.dense_weight = dense_weight
        self.bm25_weight = bm25_weight
        self.reranker = reranker

    def retrieve(self, query: str, language_filter: Optional[str] = None) -> Dict:
        """
        Retrieve using hybrid dense + BM25, then optionally rerank.

        Same interface as ThresholdRetriever for drop-in replacement.
        """
        source_to_lang = {"english": "en", "persian": "fa"}
        bm25_lang = source_to_lang.get(language_filter, "en")

        # --- Dense retrieval (ChromaDB) ---
        query_embedding = self.model.encode(
            f"query: {query}",
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).tolist()

        where_clause = None
        if language_filter:
            where_clause = {"source": language_filter}

        n_candidates = self.top_k * 2

        try:
            dense_results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=n_candidates,
                where=where_clause,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as e:
            print(f"Dense retrieval error: {e}")
            return {
                "retrieved_chunks": [],
                "has_relevant_results": False,
                "num_results": 0,
                "top_score": 0.0,
                "all_scores": [],
            }

        # Build chunk map from dense results
        chunk_map = {}
        distances = dense_results["distances"][0] if dense_results["distances"] else []

        for idx, dist in enumerate(distances):
            sim = 1.0 - dist
            chunk_id = dense_results["ids"][0][idx]
            chunk_map[chunk_id] = {
                "text": dense_results["documents"][0][idx],
                "page_num": dense_results["metadatas"][0][idx].get("page_num", "?"),
                "section_header": dense_results["metadatas"][0][idx].get("section_header", "General"),
                "language": dense_results["metadatas"][0][idx].get("language", "unknown"),
                "source": dense_results["metadatas"][0][idx].get("source", "unknown"),
                "chunk_id": chunk_id,
                "dense_score": sim,
                "bm25_score": 0.0,
            }

        # --- BM25 retrieval ---
        if self.bm25_index and self.bm25_index.is_built():
            bm25_results = self.bm25_index.search(query, bm25_lang, top_k=n_candidates)

            if bm25_results:
                bm25_scores = [s for _, s in bm25_results]
                max_bm25 = max(bm25_scores)
                min_bm25 = min(bm25_scores)
                score_range = max_bm25 - min_bm25 if max_bm25 != min_bm25 else 1.0

                for chunk_id, raw_score in bm25_results:
                    normalized = (raw_score - min_bm25) / score_range

                    if chunk_id in chunk_map:
                        chunk_map[chunk_id]["bm25_score"] = normalized
                    else:
                        bm25_chunk = self.bm25_index.get_chunk_by_id(chunk_id, bm25_lang)
                        if bm25_chunk:
                            chunk_map[chunk_id] = {
                                "text": bm25_chunk.get("text", ""),
                                "page_num": bm25_chunk.get("page_num", "?"),
                                "section_header": bm25_chunk.get("section_header", "General"),
                                "language": bm25_chunk.get("language", "unknown"),
                                "source": bm25_chunk.get("source", "unknown"),
                                "chunk_id": chunk_id,
                                "dense_score": 0.0,
                                "bm25_score": normalized,
                            }

        # --- Combine scores ---
        for chunk in chunk_map.values():
            chunk["similarity_score"] = round(
                self.dense_weight * chunk["dense_score"]
                + self.bm25_weight * chunk["bm25_score"],
                4,
            )

        all_chunks = sorted(chunk_map.values(), key=lambda x: x["similarity_score"], reverse=True)
        candidates = all_chunks[:n_candidates]

        # --- Optional cross-encoder reranking ---
        if self.reranker and candidates:
            candidates = self.reranker.rerank(query, candidates, top_k=self.top_k)

        # --- Apply threshold filter ---
        all_scores = [c["similarity_score"] for c in candidates]
        retrieved_chunks = []

        for chunk in candidates[:self.top_k]:
            if chunk["similarity_score"] >= self.similarity_threshold:
                retrieved_chunks.append(chunk)
            elif self.reranker and chunk.get("rerank_score", 0) > 0:
                # Reranker gave it a positive score even if hybrid was below threshold
                retrieved_chunks.append(chunk)

        return {
            "retrieved_chunks": retrieved_chunks,
            "has_relevant_results": len(retrieved_chunks) > 0,
            "num_results": len(retrieved_chunks),
            "top_score": max(all_scores) if all_scores else 0.0,
            "all_scores": all_scores,
        }
