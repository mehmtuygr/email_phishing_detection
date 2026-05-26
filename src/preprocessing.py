"""Ham e-posta metinlerini temizler ve normalize eder."""

from __future__ import annotations

import re
import html
import unicodedata
from dataclasses import dataclass
from typing import Optional

from bs4 import BeautifulSoup


URL_REGEX = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
EMAIL_REGEX = re.compile(r"\b[\w._%+-]+@[\w.-]+\.[a-zA-Z]{2,}\b")
WHITESPACE_REGEX = re.compile(r"\s+")
CONTROL_CHAR_REGEX = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
NUMBER_REGEX = re.compile(r"\b\d{4,}\b")


@dataclass
class CleaningStats:
    n_urls: int = 0
    n_emails: int = 0
    n_long_numbers: int = 0
    original_length: int = 0
    cleaned_length: int = 0


class EmailPreprocessor:
    def __init__(
        self,
        lowercase: bool = True,
        mask_urls: bool = True,
        mask_emails: bool = True,
        min_length: int = 5,
    ) -> None:
        self.lowercase = lowercase
        self.mask_urls = mask_urls
        self.mask_emails = mask_emails
        self.min_length = min_length

    def clean(self, text: str) -> tuple[Optional[str], CleaningStats]:
        if text is None:
            return None, CleaningStats()

        stats = CleaningStats(original_length=len(text))

        text = html.unescape(text)
        text = self._strip_html(text)
        text = unicodedata.normalize("NFKC", text)

        stats.n_urls = len(URL_REGEX.findall(text))
        stats.n_emails = len(EMAIL_REGEX.findall(text))
        stats.n_long_numbers = len(NUMBER_REGEX.findall(text))

        if self.mask_urls:
            text = URL_REGEX.sub(" [URL] ", text)
        if self.mask_emails:
            text = EMAIL_REGEX.sub(" [EMAIL] ", text)

        text = CONTROL_CHAR_REGEX.sub(" ", text)
        text = WHITESPACE_REGEX.sub(" ", text).strip()

        if self.lowercase:
            text = text.lower()

        stats.cleaned_length = len(text)

        if stats.cleaned_length < self.min_length:
            return None, stats
        return text, stats

    def clean_batch(self, texts: list[str]) -> tuple[list[Optional[str]], list[CleaningStats]]:
        cleaned, all_stats = [], []
        for t in texts:
            c, s = self.clean(t)
            cleaned.append(c)
            all_stats.append(s)
        return cleaned, all_stats

    @staticmethod
    def _strip_html(text: str) -> str:
        if "<" not in text:
            return text
        try:
            soup = BeautifulSoup(text, "html.parser")
            for tag in soup(["script", "style"]):
                tag.decompose()
            return soup.get_text(separator=" ")
        except Exception:
            return re.sub(r"<[^>]+>", " ", text)
