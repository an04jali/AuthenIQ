
import re
from collections import Counter
from typing import Dict, Iterable, Set

from src.preprocessing.normalizer import TextNormalizer


class BoilerplateDetector:
    """
    Detects common boilerplate lines across a collection of documents.

    A line is considered boilerplate when it appears in enough distinct
    documents, not merely because it repeats within one document.
    """

    def __init__(
        self,
        min_document_ratio: float = 0.60,
        min_documents: int = 3,
        min_line_length: int = 12,
    ):
        if not 0 < min_document_ratio <= 1:
            raise ValueError("min_document_ratio must be between 0 and 1.")

        if min_documents < 2:
            raise ValueError("min_documents must be at least 2.")

        if min_line_length < 1:
            raise ValueError("min_line_length must be positive.")

        self.min_document_ratio = min_document_ratio
        self.min_documents = min_documents
        self.min_line_length = min_line_length

    @staticmethod
    def _normalize_line(line: str) -> str:
        normalized = TextNormalizer.normalize(line)
        normalized = re.sub(r"\s+", " ", normalized)
        return normalized.strip()

    def detect(self, documents: Dict[str, str]) -> Set[str]:
        """
        Identify lines appearing in a sufficient proportion of documents.

        Args:
            documents: Mapping of document IDs to extracted text.

        Returns:
            Set of normalized boilerplate lines.
        """
        if not isinstance(documents, dict):
            raise TypeError("documents must be a dictionary.")

        if not documents:
            return set()

        document_frequency = Counter()

        for document_text in documents.values():
            if not isinstance(document_text, str):
                raise TypeError("Every document's text must be a string.")

            # Count a line only once per document.
            unique_lines = {
                self._normalize_line(line)
                for line in document_text.splitlines()
            }

            for line in unique_lines:
                if len(line) >= self.min_line_length:
                    document_frequency[line] += 1

        total_documents = len(documents)

        required_documents = max(
            self.min_documents,
            int(total_documents * self.min_document_ratio + 0.999999),
        )

        return {
            line
            for line, count in document_frequency.items()
            if count >= required_documents
        }

    def remove(
        self,
        text: str,
        boilerplate_lines: Iterable[str],
    ) -> str:
        """
        Remove detected boilerplate lines from a document.

        Original non-boilerplate text and its casing are preserved.
        """
        if not isinstance(text, str):
            raise TypeError("text must be a string.")

        normalized_boilerplate = {
            self._normalize_line(line)
            for line in boilerplate_lines
        }

        remaining_lines = []

        for line in text.splitlines():
            normalized_line = self._normalize_line(line)

            if normalized_line not in normalized_boilerplate:
                remaining_lines.append(line)

        return "\n".join(remaining_lines).strip()

    def process(self, documents: Dict[str, str]) -> dict:
        """
        Detect boilerplate and return cleaned documents with audit metadata.
        """
        boilerplate_lines = self.detect(documents)

        cleaned_documents = {
            document_id: self.remove(text, boilerplate_lines)
            for document_id, text in documents.items()
        }

        return {
            "boilerplate_lines": sorted(boilerplate_lines),
            "cleaned_documents": cleaned_documents,
            "boilerplate_count": len(boilerplate_lines),
        }
