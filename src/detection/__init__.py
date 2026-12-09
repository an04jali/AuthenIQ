"""Exact, semantic, peer, and cross-modal content comparison."""

from src.detection.ai_content_detector import (
    AIContentAssessment,
    AIContentDetector,
    AIContentFeatures,
)
from src.detection.cross_modal_match import CrossModalMatchDetector
from src.detection.external_similarity import (
    ExternalSimilarityDetector,
    ExternalSimilarityMatch,
    ReferenceSourceMetadata,
)
from src.detection.exact_match import ExactMatchDetector
from src.detection.peer_similarity import (
    PeerDocumentSimilarity,
    PeerSimilarityAnalyzer,
    PeerSimilarityResult,
)
from src.detection.semantic_match import SemanticMatchDetector

__all__ = [
    "AIContentAssessment",
    "AIContentDetector",
    "AIContentFeatures",
    "CrossModalMatchDetector",
    "ExternalSimilarityDetector",
    "ExternalSimilarityMatch",
    "ExactMatchDetector",
    "PeerDocumentSimilarity",
    "PeerSimilarityAnalyzer",
    "PeerSimilarityResult",
    "ReferenceSourceMetadata",
    "SemanticMatchDetector",
]
