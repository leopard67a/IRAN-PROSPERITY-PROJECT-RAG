"""
PDF text extraction with metadata preservation.
Extracts text page-by-page, preserving page numbers and detecting section headers.
Handles RTL (Persian/Arabic) text that may be stored in reverse order by some PDFs.
"""

import re
import unicodedata
import pdfplumber
from pathlib import Path
from typing import List, Dict, Optional


class PDFExtractor:
    """Extract text from PDFs with page numbers and section header detection."""

    # Unicode ranges for Persian/Arabic characters
    RTL_RANGES = [
        (0x0600, 0x06FF),  # Arabic
        (0x0750, 0x077F),  # Arabic Supplement
        (0xFB50, 0xFDFF),  # Arabic Presentation Forms-A
        (0xFE70, 0xFEFF),  # Arabic Presentation Forms-B
    ]

    def __init__(self, pdf_path: str):
        self.pdf_path = Path(pdf_path)
        if not self.pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {self.pdf_path}")

    def extract_with_metadata(self, language: str = "en", source: str = "unknown") -> List[Dict]:
        """
        Extract all pages with metadata.

        Returns list of dicts:
            {
                'page_num': int,
                'text': str,
                'section_header': Optional[str],
                'language': str,
                'source': str,
            }
        """
        results = []
        is_rtl = language == "fa"

        with pdfplumber.open(self.pdf_path) as pdf:
            current_section = None

            for page_idx, page in enumerate(pdf.pages, start=1):
                text = page.extract_text() or ""
                text = text.strip()

                if not text:
                    continue

                # Fix RTL text ordering if needed
                if is_rtl:
                    text = self._fix_rtl_text(text)

                # Clean up common extraction artifacts
                text = self._clean_text(text, language)

                # Detect section header from this page
                if is_rtl:
                    detected_header = self._detect_header_from_fixed_text(text, language)
                else:
                    detected_header = self._detect_header(page, text, is_rtl=False)
                if detected_header:
                    current_section = detected_header

                results.append({
                    "page_num": page_idx,
                    "text": text,
                    "section_header": current_section,
                    "language": language,
                    "source": source,
                })

        print(f"Extracted {len(results)} pages from {self.pdf_path.name}")
        return results

    def _fix_rtl_text(self, text: str) -> str:
        """
        Fix RTL text that was extracted in reverse character order.

        Many PDF generators store Persian/Arabic text in visual (LTR) order.
        pdfplumber extracts it as-is, resulting in reversed text.
        This method:
        1. Normalizes Arabic Presentation Forms to standard Unicode (NFKC)
        2. Detects and reverses each RTL line to restore logical order.
        """
        text = unicodedata.normalize("NFKC", text)

        lines = text.split("\n")
        fixed_lines = []

        for line in lines:
            stripped = line.strip()
            if not stripped:
                fixed_lines.append(line)
                continue

            if self._is_rtl_line(stripped):
                fixed_lines.append(stripped[::-1])
            else:
                fixed_lines.append(line)

        return "\n".join(fixed_lines)

    def _clean_text(self, text: str, language: str) -> str:
        """Clean common PDF extraction artifacts."""
        # Remove excessive whitespace within lines (but preserve newlines)
        lines = text.split("\n")
        cleaned = []
        for line in lines:
            # Collapse multiple spaces to single
            line = re.sub(r'  +', ' ', line)
            # Remove leading/trailing whitespace per line
            line = line.strip()
            if line:
                cleaned.append(line)

        text = "\n".join(cleaned)

        # Remove page number artifacts (standalone numbers at top/bottom)
        text = re.sub(r'^\d{1,3}\s*$', '', text, flags=re.MULTILINE)

        # For Persian: normalize various dash/hyphen characters
        if language == "fa":
            text = text.replace('\u200c', '\u200c')  # Keep zero-width non-joiner (ZWNJ)
            # Normalize various Persian punctuation
            text = text.replace('ي', 'ی')  # Arabic Ya → Persian Ya
            text = text.replace('ك', 'ک')  # Arabic Kaf → Persian Kaf

        return text.strip()

    def _is_rtl_line(self, line: str) -> bool:
        """Check if a line is primarily RTL (Persian/Arabic) text."""
        if not line:
            return False

        rtl_count = 0
        total_alpha = 0

        for char in line:
            code = ord(char)
            is_rtl = any(start <= code <= end for start, end in self.RTL_RANGES)
            if is_rtl:
                rtl_count += 1
                total_alpha += 1
            elif char.isalpha():
                total_alpha += 1

        if total_alpha == 0:
            return False

        return (rtl_count / total_alpha) > 0.5

    def _detect_header_from_fixed_text(self, fixed_text: str, language: str = "fa") -> Optional[str]:
        """
        Detect section header from already-fixed text.
        Improved: checks multiple patterns for Persian documents.
        """
        lines = [line.strip() for line in fixed_text.split("\n") if line.strip()]
        if not lines:
            return None

        first_line = lines[0]

        # Short first line that doesn't end with sentence-ending punctuation
        if (len(first_line) < 120 and
            len(lines) > 1 and
            not re.search(r'[.،؟!:؛]$', first_line)):
            return first_line

        # Check if first line is significantly shorter than average content lines
        if len(lines) > 3:
            content_lens = [len(l) for l in lines[1:4]]
            avg_content = sum(content_lens) / len(content_lens)
            if len(first_line) < avg_content * 0.5 and len(first_line) > 5:
                return first_line

        return None

    def _detect_header(self, page, text: str, is_rtl: bool = False) -> Optional[str]:
        """
        Heuristic section header detection using font size analysis.
        """
        if is_rtl:
            return None

        try:
            chars = page.chars
            if not chars:
                return None

            font_sizes = [c.get("size", 0) for c in chars if c.get("size")]
            if not font_sizes:
                return None

            median_size = sorted(font_sizes)[len(font_sizes) // 2]

            header_chars = []
            for c in chars:
                size = c.get("size", 0)
                if size > median_size * 1.3:
                    header_chars.append(c)
                elif header_chars:
                    break

            if header_chars:
                header_text = "".join(c.get("text", "") for c in header_chars).strip()
                if 3 <= len(header_text) <= 200:
                    return header_text

        except Exception:
            pass

        # Fallback: ALL-CAPS first line (common in policy documents)
        lines = [line.strip() for line in text.split("\n") if line.strip()]
        if lines:
            first = lines[0]
            alpha = [c for c in first if c.isalpha()]
            if (alpha and all(c.isupper() for c in alpha) and
                len(first) < 200 and len(first) > 5 and len(lines) > 1):
                return first

        # Fallback: short first line
        if lines and len(lines[0]) < 100 and len(lines) > 1:
            return lines[0]

        return None
