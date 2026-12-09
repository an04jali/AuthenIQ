"""Turn explainable evidence into concise reviewer-facing explanations."""

from __future__ import annotations

from typing import Sequence

from src.explainability.evidence_extractor import ExplainableEvidence


class ExplanationEngine:
    """Generate cautious explanations tied to recorded passages and locations."""

    @staticmethod
    def _excerpt(text: str, limit: int = 180) -> str:
        compact = " ".join(text.split())
        if len(compact) <= limit:
            return compact
        return compact[: limit - 1].rstrip() + "…"

    def explain(self, evidence: Sequence[ExplainableEvidence]) -> list[str]:
        """Create one concise explanation per deduplicated evidence item."""
        if isinstance(evidence, (str, bytes)) or not isinstance(evidence, Sequence):
            raise TypeError("evidence must be a sequence of ExplainableEvidence.")
        explanations: list[str] = []
        for index, item in enumerate(evidence):
            if not isinstance(item, ExplainableEvidence):
                raise TypeError(f"evidence[{index}] must be ExplainableEvidence.")
            match = item.match
            score = f"{match.similarity_score * 100:.1f}%"
            if item.category == "exact_match":
                lead = "Exact normalized passage match"
            elif item.category == "semantic_candidate":
                lead = "Semantic similarity candidate"
            elif item.category == "cross_modal":
                lead = "Written-to-spoken cross-modal candidate"
            elif item.category == "external_reference":
                lead = "External reference match"
            else:
                lead = "Similarity candidate"

            statement = (
                f"{lead} ({score}): {item.query_citation} contains "
                f"“{self._excerpt(match.query_passage)}”; compared with "
                f"{item.matched_citation} containing “{self._excerpt(match.matched_passage)}”."
            )
            if match.source_name and item.category == "external_reference":
                statement += f" Reference source: {match.source_name}."
            if match.explanation:
                statement += f" {match.explanation}"
            if item.category == "cross_modal":
                statement += (
                    " Speech-recognition transcription may contain wording errors, and the "
                    "semantic match may cover only part of either passage."
                )
            if (
                "source location unavailable" in item.query_citation.lower()
                or "source location unavailable" in item.matched_citation.lower()
            ):
                statement += " One or more source locations were absent from extracted metadata."
            explanations.append(statement)
        return explanations
