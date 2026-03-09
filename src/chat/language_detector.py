"""
Simple Persian/English language detector.
Uses Unicode character ranges to determine the input language.
"""


class LanguageDetector:
    """
    Detect whether text is Persian (Farsi) or English.
    Uses Unicode character ranges — no external dependencies.
    """

    # Unicode ranges for Arabic/Persian script
    PERSIAN_RANGES = [
        (0x0600, 0x06FF),  # Arabic (shared with Persian)
        (0x0750, 0x077F),  # Arabic Supplement
        (0xFB50, 0xFDFF),  # Arabic Presentation Forms-A
        (0xFE70, 0xFEFF),  # Arabic Presentation Forms-B
    ]

    def detect(self, text: str) -> str:
        """
        Detect language of input text.

        Returns:
            'fa' for Persian/Farsi
            'en' for English (default)
        """
        if not text or not text.strip():
            return "en"

        # Count characters in Persian Unicode ranges
        persian_count = 0
        total_alpha = 0

        for char in text:
            if char.isalpha() or self._is_persian_char(char):
                total_alpha += 1
                if self._is_persian_char(char):
                    persian_count += 1

        if total_alpha == 0:
            return "en"

        ratio = persian_count / total_alpha
        return "fa" if ratio > 0.3 else "en"

    def _is_persian_char(self, char: str) -> bool:
        """Check if a character falls in Persian/Arabic Unicode ranges."""
        code = ord(char)
        return any(start <= code <= end for start, end in self.PERSIAN_RANGES)
