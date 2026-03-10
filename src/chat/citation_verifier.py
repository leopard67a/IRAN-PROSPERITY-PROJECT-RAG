"""
Citation verification layer.

After the LLM generates an answer, verifies that each [Page X] citation
actually matches a page in the retrieved chunks. Flags hallucinated
citations that reference pages NOT in the retrieval context.
"""

import re
from typing import List, Dict


class CitationVerifier:
    """
    Verify that LLM-generated citations match retrieved context.

    This is a deterministic check — no LLM needed.
    Catches cases where the model fabricates page references.
    """

    def verify(self, answer: str, retrieved_chunks: List[Dict]) -> Dict:
        """
        Verify citations in the answer against retrieved chunk pages.

        Args:
            answer: LLM-generated answer text
            retrieved_chunks: List of chunk dicts with 'page_num' field

        Returns:
            {
                'total_citations': int,
                'verified': int,
                'hallucinated': int,
                'coverage': float (0-1),
                'has_hallucinations': bool,
                'verified_pages': list,
                'hallucinated_pages': list,
                'warnings': list,
            }
        """
        # Extract cited pages from answer
        en_pages = [int(p) for p in re.findall(r'\[Page\s+(\d+)', answer)]
        fa_pages = [int(p) for p in re.findall(r'\[صفحه\s+(\d+)', answer)]
        cited_pages = en_pages + fa_pages

        if not cited_pages:
            # No citations at all
            has_chunks = len(retrieved_chunks) > 0
            return {
                "total_citations": 0,
                "verified": 0,
                "hallucinated": 0,
                "coverage": 1.0 if not has_chunks else 0.0,
                "has_hallucinations": False,
                "verified_pages": [],
                "hallucinated_pages": [],
                "warnings": ["No citations found in answer"] if has_chunks else [],
            }

        # Pages present in retrieved chunks
        retrieved_pages = set()
        for chunk in retrieved_chunks:
            page = chunk.get("page_num")
            if page is not None:
                retrieved_pages.add(int(page))

        # Classify each citation
        verified_pages = []
        hallucinated_pages = []

        for page in cited_pages:
            if page in retrieved_pages:
                verified_pages.append(page)
            else:
                hallucinated_pages.append(page)

        total = len(cited_pages)
        num_verified = len(verified_pages)
        num_hallucinated = len(hallucinated_pages)

        warnings = []
        if num_hallucinated > 0:
            warnings.append(
                f"Found {num_hallucinated} citation(s) referencing pages not in "
                f"retrieved context: {sorted(set(hallucinated_pages))}"
            )

        return {
            "total_citations": total,
            "verified": num_verified,
            "hallucinated": num_hallucinated,
            "coverage": round(num_verified / total, 4) if total > 0 else 1.0,
            "has_hallucinations": num_hallucinated > 0,
            "verified_pages": sorted(set(verified_pages)),
            "hallucinated_pages": sorted(set(hallucinated_pages)),
            "warnings": warnings,
        }
