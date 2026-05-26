"""E-posta metninden stilometrik özellikler çıkarır (26 boyut)."""

from __future__ import annotations

import re
import math
from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np

from preprocessing import CleaningStats


URGENCY_LEXICON = frozenset({
    "urgent", "immediately", "verify", "suspend", "suspended",
    "limited", "expire", "expires", "expired", "click", "confirm",
    "account", "password", "alert", "warning", "security",
    "unauthorized", "won", "winner", "free", "prize", "claim",
    "act", "now", "today", "deadline", "important", "attention",
    "update", "validate", "locked", "restore", "reset",
})

SENTENCE_SPLIT = re.compile(r"[.!?]+\s+")
WORD_SPLIT = re.compile(r"[A-Za-zÇĞİÖŞÜçğıöşü']+")
PUNCT_CHARS = ".,;:!?\"'()[]{}-—–…"


@dataclass
class StylometricFeatures:
    # Karakter düzeyi
    n_chars: float = 0.0
    avg_word_length: float = 0.0
    std_word_length: float = 0.0
    uppercase_ratio: float = 0.0
    digit_ratio: float = 0.0
    whitespace_ratio: float = 0.0
    # Kelime düzeyi
    n_words: float = 0.0
    n_unique_words: float = 0.0
    type_token_ratio: float = 0.0
    long_word_ratio: float = 0.0
    short_word_ratio: float = 0.0
    # Cümle düzeyi
    n_sentences: float = 0.0
    avg_sentence_length: float = 0.0
    std_sentence_length: float = 0.0
    # Noktalama
    exclamation_count: float = 0.0
    question_count: float = 0.0
    period_count: float = 0.0
    comma_count: float = 0.0
    punct_density: float = 0.0
    special_char_density: float = 0.0
    # Phishing-spesifik
    url_count: float = 0.0
    email_addr_count: float = 0.0
    long_number_count: float = 0.0
    urgency_word_count: float = 0.0
    all_caps_word_ratio: float = 0.0
    avg_word_entropy: float = 0.0

    def to_array(self) -> np.ndarray:
        return np.array(list(asdict(self).values()), dtype=np.float32)

    @classmethod
    def feature_names(cls) -> list[str]:
        return list(asdict(cls()).keys())


class StylometricExtractor:
    def extract(
        self,
        clean_text: str,
        stats: Optional[CleaningStats] = None,
    ) -> StylometricFeatures:
        f = StylometricFeatures()

        if not clean_text:
            return f

        f.n_chars = float(len(clean_text))
        n_upper = sum(1 for c in clean_text if c.isupper())
        n_digit = sum(1 for c in clean_text if c.isdigit())
        n_space = sum(1 for c in clean_text if c.isspace())
        f.uppercase_ratio = self._safe_div(n_upper, f.n_chars)
        f.digit_ratio = self._safe_div(n_digit, f.n_chars)
        f.whitespace_ratio = self._safe_div(n_space, f.n_chars)

        words = WORD_SPLIT.findall(clean_text)
        word_lengths = [len(w) for w in words]
        f.n_words = float(len(words))
        f.n_unique_words = float(len(set(w.lower() for w in words)))
        f.type_token_ratio = self._safe_div(f.n_unique_words, f.n_words)
        if word_lengths:
            f.avg_word_length = float(np.mean(word_lengths))
            f.std_word_length = float(np.std(word_lengths))
            f.long_word_ratio = self._safe_div(sum(1 for L in word_lengths if L > 6), f.n_words)
            f.short_word_ratio = self._safe_div(sum(1 for L in word_lengths if L <= 3), f.n_words)

        sentences = [s for s in SENTENCE_SPLIT.split(clean_text) if s.strip()]
        f.n_sentences = float(len(sentences))
        if sentences:
            sentence_word_counts = [len(WORD_SPLIT.findall(s)) for s in sentences]
            f.avg_sentence_length = float(np.mean(sentence_word_counts))
            f.std_sentence_length = float(np.std(sentence_word_counts))

        f.exclamation_count = float(clean_text.count("!"))
        f.question_count = float(clean_text.count("?"))
        f.period_count = float(clean_text.count("."))
        f.comma_count = float(clean_text.count(","))
        f.punct_density = self._safe_div(sum(1 for c in clean_text if c in PUNCT_CHARS), f.n_chars)
        f.special_char_density = self._safe_div(sum(1 for c in clean_text if c in "$#%&*+=/\\"), f.n_chars)

        if stats is not None:
            f.url_count = float(stats.n_urls)
            f.email_addr_count = float(stats.n_emails)
            f.long_number_count = float(stats.n_long_numbers)
        else:
            f.url_count = float(clean_text.count("[url]") + clean_text.count("[URL]"))
            f.email_addr_count = float(clean_text.count("[email]") + clean_text.count("[EMAIL]"))

        lower_words = [w.lower() for w in words]
        f.urgency_word_count = float(sum(1 for w in lower_words if w in URGENCY_LEXICON))
        n_all_caps = sum(1 for w in words if len(w) >= 2 and w.isupper())
        f.all_caps_word_ratio = self._safe_div(n_all_caps, f.n_words)

        if words:
            f.avg_word_entropy = float(np.mean([self._char_entropy(w) for w in words]))

        return f

    @staticmethod
    def _safe_div(a: float, b: float) -> float:
        return float(a) / float(b) if b else 0.0

    @staticmethod
    def _char_entropy(word: str) -> float:
        if not word:
            return 0.0
        counts: dict[str, int] = {}
        for c in word:
            counts[c] = counts.get(c, 0) + 1
        total = len(word)
        return -sum((n / total) * math.log2(n / total) for n in counts.values())
