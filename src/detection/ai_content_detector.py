"""Transparent, uncalibrated surface-pattern indicator for AI-like text.

This module does not identify authorship and does not estimate a calibrated
probability. Its deterministic score summarizes a few measurable text
characteristics for reviewer triage only; it is separate from plagiarism and
similarity evidence.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import re
from typing import Mapping

from src.core.config import load_project_config
from src.preprocessing.normalizer import TextNormalizer


@dataclass(frozen=True)
class AIContentFeatures:
    """Measured text features used by the heuristic, not model predictions."""

    word_count: int
    sentence_count: int
    lexical_diversity: float
    sentence_length_coefficient_of_variation: float
    repeated_ngram_rate: float
    token_repetition_rate: float


@dataclass(frozen=True)
class AIContentAssessment:
    """An uncalibrated indicator with an explicit evidence status."""

    status: str
    indicator_score: float | None
    indicator_band: str | None
    features: AIContentFeatures
    explanation: str


class AIContentDetector:
    """Compute a reproducible rule-based text-surface-pattern indicator.

    The score is a weighted average of three values in [0, 1]:

    * low sentence-length coefficient of variation (more uniform lengths),
    * repeated n-gram frequency, and
    * token repetition rate (one minus lexical diversity).

    Each feature is scaled to [0, 1] by its configured saturation value. The
    resulting 0–100 indicator has not been calibrated against labeled human/
    AI writing, so it must not be interpreted as an AI probability or verdict.
    Short texts or texts with too few sentence-like units return
    ``insufficient_evidence`` and no score.
    """

    _WORD_PATTERN = re.compile(r"[\w']+", flags=re.UNICODE)

    def __init__(
        self,
        *,
        min_words: int | None = None,
        min_sentences: int | None = None,
        sentence_cv_saturation: float | None = None,
        repeated_ngram_saturation: float | None = None,
        token_repetition_saturation: float | None = None,
        repetition_ngram_size: int | None = None,
        weights: Mapping[str, float] | None = None,
        low_max: float | None = None,
        high_min: float | None = None,
    ) -> None:
        config = load_project_config()["thresholds"]["ai_likelihood"]
        self.min_words = config.get("min_words", 100) if min_words is None else min_words
        self.min_sentences = (
            config.get("min_sentences", 3) if min_sentences is None else min_sentences
        )
        self.sentence_cv_saturation = (
            config.get("sentence_length_cv_saturation", 1.0)
            if sentence_cv_saturation is None
            else sentence_cv_saturation
        )
        self.repeated_ngram_saturation = (
            config.get("repeated_trigram_saturation", 0.20)
            if repeated_ngram_saturation is None
            else repeated_ngram_saturation
        )
        self.token_repetition_saturation = (
            config.get("token_repetition_saturation", 0.55)
            if token_repetition_saturation is None
            else token_repetition_saturation
        )
        self.repetition_ngram_size = (
            config.get("repetition_ngram_size", 3)
            if repetition_ngram_size is None
            else repetition_ngram_size
        )
        configured_weights = config.get("weights", {})
        self.weights = dict(
            weights
            if weights is not None
            else {
                "sentence_length_regularity": configured_weights.get(
                    "sentence_length_regularity", 0.35
                ),
                "repeated_ngram_rate": configured_weights.get(
                    "repeated_ngram_rate", 0.40
                ),
                "token_repetition_rate": configured_weights.get(
                    "token_repetition_rate", 0.25
                ),
            }
        )
        self.low_max = config.get("low_max", 35.0) if low_max is None else low_max
        self.high_min = config.get("high_min", 70.0) if high_min is None else high_min
        self._validate_configuration()

    def _validate_configuration(self) -> None:
        if not isinstance(self.min_words, int) or isinstance(self.min_words, bool) or self.min_words < 1:
            raise ValueError("min_words must be a positive integer.")
        if not isinstance(self.min_sentences, int) or isinstance(self.min_sentences, bool) or self.min_sentences < 1:
            raise ValueError("min_sentences must be a positive integer.")
        if (
            not isinstance(self.repetition_ngram_size, int)
            or isinstance(self.repetition_ngram_size, bool)
            or self.repetition_ngram_size < 1
        ):
            raise ValueError("repetition_ngram_size must be a positive integer.")
        for name, value in (
            ("sentence_cv_saturation", self.sentence_cv_saturation),
            ("repeated_ngram_saturation", self.repeated_ngram_saturation),
            ("token_repetition_saturation", self.token_repetition_saturation),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a finite positive number.")
            if not math.isfinite(float(value)) or value <= 0:
                raise ValueError(f"{name} must be a finite positive number.")
        if set(self.weights) != {
            "sentence_length_regularity",
            "repeated_ngram_rate",
            "token_repetition_rate",
        }:
            raise ValueError("weights must define all three heuristic feature weights.")
        for name, value in self.weights.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or value < 0
            ):
                raise ValueError(f"weight '{name}' must be finite and non-negative.")
        if sum(self.weights.values()) <= 0:
            raise ValueError("At least one heuristic feature weight must be positive.")
        for name, value in (("low_max", self.low_max), ("high_min", self.high_min)):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or not 0 <= value <= 100
            ):
                raise ValueError(f"{name} must be a finite number in [0, 100].")
        if self.low_max >= self.high_min:
            raise ValueError("low_max must be less than high_min.")

    def _features(self, normalized_text: str) -> AIContentFeatures:
        words = self._WORD_PATTERN.findall(normalized_text)
        sentence_strings = re.split(r"(?<=[.!?])\s+", normalized_text.strip())
        sentence_lengths = [
            len(self._WORD_PATTERN.findall(sentence))
            for sentence in sentence_strings
            if self._WORD_PATTERN.search(sentence)
        ]

        word_count = len(words)
        unique_word_count = len(set(words))
        lexical_diversity = unique_word_count / word_count if word_count else 0.0
        if sentence_lengths:
            mean_length = sum(sentence_lengths) / len(sentence_lengths)
            variance = sum((length - mean_length) ** 2 for length in sentence_lengths) / len(
                sentence_lengths
            )
            sentence_cv = math.sqrt(variance) / mean_length if mean_length else 0.0
        else:
            sentence_cv = 0.0

        n = self.repetition_ngram_size
        ngrams = [tuple(words[index : index + n]) for index in range(max(0, word_count - n + 1))]
        ngram_counts = Counter(ngrams)
        repeated_ngram_occurrences = sum(
            count for count in ngram_counts.values() if count > 1
        )
        repeated_ngram_rate = (
            repeated_ngram_occurrences / len(ngrams) if ngrams else 0.0
        )
        token_repetition_rate = 1.0 - lexical_diversity if word_count else 0.0

        return AIContentFeatures(
            word_count=word_count,
            sentence_count=len(sentence_lengths),
            lexical_diversity=lexical_diversity,
            sentence_length_coefficient_of_variation=sentence_cv,
            repeated_ngram_rate=repeated_ngram_rate,
            token_repetition_rate=token_repetition_rate,
        )

    @staticmethod
    def _saturate(value: float, saturation: float) -> float:
        return min(1.0, max(0.0, value / saturation))

    def analyze(self, text: str) -> AIContentAssessment:
        """Return measured features and, when sufficient, an uncalibrated score."""
        if not isinstance(text, str):
            raise TypeError("text must be a string.")
        normalized = TextNormalizer.normalize(text)
        features = self._features(normalized)
        if (
            features.word_count < self.min_words
            or features.sentence_count < self.min_sentences
        ):
            return AIContentAssessment(
                status="insufficient_evidence",
                indicator_score=None,
                indicator_band=None,
                features=features,
                explanation=(
                    "Insufficient evidence for this heuristic: need at least "
                    f"{self.min_words} words and {self.min_sentences} sentence-like "
                    "units. This is not a calibrated probability or an authorship verdict."
                ),
            )

        feature_scores = {
            "sentence_length_regularity": 1.0
            - self._saturate(
                features.sentence_length_coefficient_of_variation,
                self.sentence_cv_saturation,
            ),
            "repeated_ngram_rate": self._saturate(
                features.repeated_ngram_rate,
                self.repeated_ngram_saturation,
            ),
            "token_repetition_rate": self._saturate(
                features.token_repetition_rate,
                self.token_repetition_saturation,
            ),
        }
        weight_total = sum(self.weights.values())
        score = 100.0 * sum(
            self.weights[name] * feature_scores[name] for name in feature_scores
        ) / weight_total
        score = round(min(100.0, max(0.0, score)), 4)
        band = (
            "lower"
            if score <= self.low_max
            else "higher"
            if score >= self.high_min
            else "middle"
        )
        return AIContentAssessment(
            status="indicator_available",
            indicator_score=score,
            indicator_band=band,
            features=features,
            explanation=(
                "This deterministic surface-pattern indicator is uncalibrated and "
                "must not be read as an AI probability or proof of authorship. "
                "It is independent of plagiarism matching."
            ),
        )
