"""
Intelligent text chunking with section context preservation.
Splits extracted PDF pages into overlapping chunks while keeping
section headers and page numbers attached to each chunk.

Uses fixed-size windows with overlap but respects natural text boundaries
(paragraphs, sentences, bullet points) when choosing where to split.
"""

from typing import List, Dict


class IntelligentChunker:
    """
    Chunk documents preserving:
    - Section headers (prepended to each chunk for context)
    - Page numbers (for citations)
    - Semantic coherence (overlap between chunks)
    - Natural boundaries (splits at paragraphs/sentences, not mid-word)
    """

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 100,
        min_chunk_size: int = 50,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size

    def chunk_documents(self, documents: List[Dict]) -> List[Dict]:
        """
        Split documents into overlapping chunks with metadata.

        Input: list of page-level dicts from PDFExtractor
        Output: list of chunk dicts with metadata for indexing

        Each chunk dict contains:
            chunk_id, text, page_num, page_range, section_header,
            language, source
        """
        all_chunks = []
        chunk_counter = 0

        for doc in documents:
            text = doc["text"]
            if not text or len(text.strip()) < self.min_chunk_size:
                continue

            # Split this page's text into chunks
            page_chunks = self._split_text(text)

            for chunk_text in page_chunks:
                if len(chunk_text.strip()) < self.min_chunk_size:
                    continue

                # Prepend section header for context
                section = doc.get("section_header", "")
                context_prefix = f"[Section: {section}]\n" if section else ""
                full_text = context_prefix + chunk_text.strip()

                lang_prefix = doc.get("language", "xx")
                all_chunks.append({
                    "chunk_id": f"{lang_prefix}_chunk_{chunk_counter:05d}",
                    "text": full_text,
                    "raw_text": chunk_text.strip(),  # Without header prefix
                    "page_num": doc["page_num"],
                    "section_header": section or "General",
                    "language": doc.get("language", "unknown"),
                    "source": doc.get("source", "unknown"),
                })
                chunk_counter += 1

        print(f"Created {len(all_chunks)} chunks from {len(documents)} pages")
        return all_chunks

    def _split_text(self, text: str) -> List[str]:
        """
        Split text into chunks of approximately chunk_size tokens.
        Uses word-level splitting with overlap.

        Approximation: 1 token ~ 4 characters (works for both EN and FA).
        """
        # Approximate token count via characters
        char_limit = self.chunk_size * 4
        overlap_chars = self.chunk_overlap * 4

        if len(text) <= char_limit:
            return [text]

        chunks = []
        start = 0

        while start < len(text):
            end = start + char_limit

            # Try to break at a sentence boundary or newline
            if end < len(text):
                # Look for natural break points near the end
                break_point = self._find_break_point(text, start, end)
                if break_point > start:
                    end = break_point

            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)

            # Move start forward, keeping overlap
            start = end - overlap_chars
            if start <= (end - char_limit):
                # Prevent infinite loop
                start = end

        return chunks

    def _find_break_point(self, text: str, start: int, end: int) -> int:
        """
        Find the best break point near `end` — prefer sentence boundaries,
        then paragraph breaks, then word boundaries.
        """
        search_start = max(start, end - 200)  # Look back up to 200 chars
        segment = text[search_start:end]

        # Prefer paragraph breaks
        for sep in ["\n\n", "\n", ". ", "؟ ", "۔ ", "。"]:
            last_break = segment.rfind(sep)
            if last_break > 0:
                return search_start + last_break + len(sep)

        # Fall back to any whitespace
        last_space = segment.rfind(" ")
        if last_space > 0:
            return search_start + last_space + 1

        return end
