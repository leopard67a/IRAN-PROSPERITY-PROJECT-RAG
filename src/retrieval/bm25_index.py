"""
BM25 keyword/lexical search index.

Provides term-frequency based retrieval alongside dense embeddings.
Maintains separate indexes per language for bilingual support.
"""

import re
import numpy as np
from typing import List, Dict, Tuple, Optional
from rank_bm25 import BM25Okapi


class BM25Index:
    """
    Lightweight BM25 keyword search index.

    Builds one BM25 index per language (EN/FA) for language-aware retrieval.
    Used alongside dense retrieval in the HybridRetriever.
    """

    def __init__(self):
        self.indexes: Dict[str, Optional[BM25Okapi]] = {"en": None, "fa": None}
        self.chunk_maps: Dict[str, List[Dict]] = {"en": [], "fa": []}

    def build(self, chunks: List[Dict]):
        """
        Build BM25 indexes from chunked documents.

        Args:
            chunks: List of chunk dicts with 'text', 'language', 'chunk_id' fields
        """
        for lang in ["en", "fa"]:
            lang_chunks = [c for c in chunks if c.get("language") == lang]
            if not lang_chunks:
                continue

            # Tokenize documents
            tokenized = [self._tokenize(c["text"], lang) for c in lang_chunks]

            # Build BM25
            self.indexes[lang] = BM25Okapi(tokenized)
            self.chunk_maps[lang] = lang_chunks

        en_count = len(self.chunk_maps["en"])
        fa_count = len(self.chunk_maps["fa"])
        print(f"  BM25 index built: {en_count} EN + {fa_count} FA chunks")

    def search(
        self, query: str, language: str, top_k: int = 10
    ) -> List[Tuple[str, float]]:
        """
        Search the BM25 index for a language.

        Args:
            query: User question text
            language: 'en' or 'fa'
            top_k: Number of results to return

        Returns:
            List of (chunk_id, bm25_score) tuples, sorted by score descending
        """
        index = self.indexes.get(language)
        if index is None:
            return []

        tokens = self._tokenize(query, language)
        scores = index.get_scores(tokens)

        # Get top-k indices
        if len(scores) == 0:
            return []

        top_indices = np.argsort(scores)[-top_k:][::-1]

        results = []
        for idx in top_indices:
            idx = int(idx)
            if idx < len(self.chunk_maps[language]) and scores[idx] > 0:
                chunk_id = self.chunk_maps[language][idx].get("chunk_id", "")
                results.append((chunk_id, float(scores[idx])))

        return results

    def _tokenize(self, text: str, language: str) -> List[str]:
        """
        Simple tokenization: lowercase, split on non-alphanumeric, remove short tokens.

        No stemming or heavy NLP — keeps it fast and dependency-light.
        """
        text = text.lower()
        # Split on whitespace and punctuation
        tokens = re.split(r'[\s\-/\\:;,.()\[\]{}"\'!?؟،٫]+', text)
        # Remove very short tokens (< 2 chars for EN, < 2 for FA)
        min_len = 2
        tokens = [t for t in tokens if len(t) >= min_len]
        return tokens

    def get_chunk_by_id(self, chunk_id: str, language: str) -> Optional[Dict]:
        """Look up a chunk by its ID within a language index."""
        for chunk in self.chunk_maps.get(language, []):
            if chunk.get("chunk_id") == chunk_id:
                return chunk
        return None

    def is_built(self) -> bool:
        """Check if at least one language index is built."""
        return any(idx is not None for idx in self.indexes.values())
