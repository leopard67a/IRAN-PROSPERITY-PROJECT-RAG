"""
Main QA orchestration chain.
Connects retrieval, prompting, and LLM generation into a single pipeline.

Key design: If retrieval returns nothing, we short-circuit and return
"not discussed" WITHOUT calling the LLM at all — no chance of hallucination.
"""

import re
from typing import List, Dict, Optional

from src.llm.ollama_client import OllamaClient
from src.llm import prompts
from src.chat.language_detector import LanguageDetector
from src.chat.citation_verifier import CitationVerifier


class RAGQAChain:
    """
    Full RAG pipeline: detect language → retrieve → prompt → generate → cite → verify.

    Anti-hallucination safeguards:
    1. No chunks retrieved → immediate "not discussed" (LLM never called)
    2. Strict system prompt forbids generation beyond excerpts
    3. Low temperature (0.1) minimizes creativity
    4. Citations are required in every answer
    5. Citation verification flags hallucinated page references
    """

    def __init__(
        self,
        retriever,  # ThresholdRetriever or HybridRetriever (same interface)
        ollama_client: OllamaClient,
        language_detector: LanguageDetector = None,
        citation_verifier: Optional[CitationVerifier] = None,
    ):
        self.retriever = retriever
        self.llm = ollama_client
        self.lang_detector = language_detector or LanguageDetector()
        self.citation_verifier = citation_verifier

    def answer(self, query: str) -> Dict:
        """
        Process a user question through the full RAG pipeline.

        Returns:
            {
                'query': str,
                'language': str,
                'answer': str,
                'citations': List[str],
                'retrieved_chunks': List[Dict],
                'num_sources': int,
                'has_answer': bool,
                'citation_verification': Optional[Dict],
            }
        """
        # 1. Detect language
        language = self.lang_detector.detect(query)

        # 2. Retrieve relevant chunks — filtered by language
        lang_to_source = {"en": "english", "fa": "persian"}
        source_filter = lang_to_source.get(language)
        retrieval_result = self.retriever.retrieve(query, language_filter=source_filter)
        retrieved_chunks = retrieval_result["retrieved_chunks"]

        # 3. SHORT-CIRCUIT: No relevant chunks → "not discussed"
        if not retrieval_result["has_relevant_results"]:
            not_found_msg = prompts.get_not_found_message(language)
            return {
                "query": query,
                "language": language,
                "answer": not_found_msg,
                "citations": [],
                "retrieved_chunks": [],
                "num_sources": 0,
                "has_answer": False,
                "citation_verification": None,
            }

        # 4. Build prompts
        system_prompt = prompts.get_system_prompt(language)
        user_prompt = prompts.build_user_prompt(
            query=query,
            retrieved_chunks=retrieved_chunks,
            language=language,
        )

        # 5. Generate answer via LLM
        answer = self.llm.generate(system_prompt, user_prompt)

        # 6. Extract citations from the answer
        citations = self._extract_citations(answer)

        # 7. Verify citations (if verifier is enabled)
        citation_check = None
        if self.citation_verifier:
            citation_check = self.citation_verifier.verify(answer, retrieved_chunks)
            if citation_check["has_hallucinations"]:
                for warning in citation_check["warnings"]:
                    print(f"  ⚠️  {warning}")

        # 8. Build source summary for display
        sources_summary = self._build_sources_summary(retrieved_chunks, language)

        if sources_summary:
            answer = f"{answer}\n\n{sources_summary}"

        return {
            "query": query,
            "language": language,
            "answer": answer,
            "citations": citations,
            "retrieved_chunks": retrieved_chunks,
            "num_sources": len(retrieved_chunks),
            "has_answer": True,
            "citation_verification": citation_check,
        }

    def _extract_citations(self, text: str) -> List[str]:
        """Parse [Page X, Section: Y] citation patterns from answer text."""
        en_pattern = r"\[Page \d+,?\s*Section:\s*[^\]]+\]"
        fa_pattern = r"\[صفحه \d+,?\s*بخش:\s*[^\]]+\]"
        citations = re.findall(en_pattern, text)
        citations += re.findall(fa_pattern, text)
        return citations

    def _build_sources_summary(self, chunks: List[Dict], language: str) -> str:
        """Build a compact sources reference for display under the answer."""
        if not chunks:
            return ""

        if language == "fa":
            header = "📄 منابع:"
            lines = []
            for chunk in chunks:
                page = chunk.get("page_num", "?")
                section = chunk.get("section_header", "General")
                score = chunk.get("similarity_score", 0)
                source = chunk.get("source", "")
                lines.append(f"  • صفحه {page} — {section} ({source}, امتیاز: {score})")
        else:
            header = "📄 Sources:"
            lines = []
            for chunk in chunks:
                page = chunk.get("page_num", "?")
                section = chunk.get("section_header", "General")
                score = chunk.get("similarity_score", 0)
                source = chunk.get("source", "")
                lines.append(f"  • Page {page} — {section} ({source}, score: {score})")

        return header + "\n" + "\n".join(lines)
