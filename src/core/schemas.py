
"""
AuthenIQ - Core Data Schemas

Defines standardized, validated data structures used throughout
the multimodal content integrity and plagiarism detection pipeline.

These schemas ensure consistent communication between:
- PDF, DOCX and MP4 extraction engines
- Text preprocessing and chunking
- Embedding generation and vector indexing
- Similarity and integrity detection engines
- Explainability and reporting modules
"""

from datetime import datetime, timezone
from enum import Enum
from typing import Literal
from uuid import uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)


# ============================================================
# ENUMERATIONS
# ============================================================

class FileType(str, Enum):
    """Supported submission file formats."""

    PDF = "pdf"
    DOCX = "docx"
    MP4 = "mp4"


class SourceType(str, Enum):
    """Identifies the origin of extracted text."""

    DOCUMENT_PAGE = "document_page"
    VIDEO_TIMESTAMP = "video_timestamp"
    DOCUMENT_PARAGRAPH = "document_paragraph"
    UNKNOWN = "unknown"


class RiskLevel(str, Enum):
    """Overall integrity risk classification."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


# ============================================================
# SOURCE LOCATION
# ============================================================

class SourceLocation(BaseModel):
    """
    Identifies the exact location from which text was extracted.

    Supports:
    - PDF page numbers
    - DOCX paragraph indexes
    - MP4 start and end timestamps
    """

    model_config = ConfigDict(extra="forbid")

    source_type: SourceType = SourceType.UNKNOWN

    page_number: int | None = Field(
        default=None,
        ge=1,
    )

    paragraph_index: int | None = Field(
        default=None,
        ge=0,
    )

    start_seconds: float | None = Field(
        default=None,
        ge=0,
    )

    end_seconds: float | None = Field(
        default=None,
        ge=0,
    )

    @model_validator(mode="after")
    def validate_location(self):
        """Validate source-specific location information."""

        if (
            self.start_seconds is not None
            and self.end_seconds is not None
            and self.end_seconds < self.start_seconds
        ):
            raise ValueError(
                "Video end timestamp cannot precede start timestamp."
            )

        if (
            self.source_type == SourceType.DOCUMENT_PAGE
            and self.page_number is None
        ):
            raise ValueError(
                "Document page location requires page_number."
            )

        if (
            self.source_type == SourceType.DOCUMENT_PARAGRAPH
            and self.paragraph_index is None
        ):
            raise ValueError(
                "Document paragraph location requires paragraph_index."
            )

        if self.source_type == SourceType.VIDEO_TIMESTAMP:
            if (
                self.start_seconds is None
                or self.end_seconds is None
            ):
                raise ValueError(
                    "Video location requires start and end timestamps."
                )

        return self


# ============================================================
# EXTRACTED SEGMENT
# ============================================================

class ExtractedSegment(BaseModel):
    """
    Represents text extracted from one identifiable source location.

    Every segment maintains its original source metadata,
    allowing the explainability engine to identify exact matches.
    """

    model_config = ConfigDict(extra="forbid")

    text: str = Field(
        min_length=1,
    )

    location: SourceLocation

    metadata: dict = Field(
        default_factory=dict,
    )


# ============================================================
# EXTRACTED DOCUMENT
# ============================================================

class ExtractedDocument(BaseModel):
    """
    Standardized representation of an extracted submission.

    All extraction engines return this common structure,
    regardless of whether the input is PDF, DOCX or MP4.
    """

    model_config = ConfigDict(extra="forbid")

    document_id: str = Field(
        default_factory=lambda: str(uuid4())
    )

    file_name: str

    file_type: FileType

    file_path: str

    extracted_text: str = ""

    # Individual text segments with source locations.
    segments: list[ExtractedSegment] = Field(
        default_factory=list
    )

    # Document-level source location references.
    locations: list[SourceLocation] = Field(
        default_factory=list
    )

    metadata: dict = Field(
        default_factory=dict
    )

    extraction_success: bool = True

    error_message: str | None = None

    extracted_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    @model_validator(mode="after")
    def validate_extraction(self):
        """Ensure extraction status and error information agree."""

        if self.extraction_success and self.error_message:
            raise ValueError(
                "Successful extraction cannot contain an error message."
            )

        if not self.extraction_success and not self.error_message:
            raise ValueError(
                "Failed extraction must contain an error message."
            )

        return self


# ============================================================
# TEXT CHUNK
# ============================================================

class TextChunk(BaseModel):
    """
    Represents a searchable text segment created during preprocessing.

    Chunks are converted into embeddings and stored in the
    vector index for similarity comparison.
    """

    model_config = ConfigDict(extra="forbid")

    chunk_id: str = Field(
        default_factory=lambda: str(uuid4())
    )

    document_id: str

    file_name: str

    file_type: FileType

    text: str = Field(
        min_length=1
    )

    chunk_index: int = Field(
        ge=0
    )

    location: SourceLocation = Field(
        default_factory=SourceLocation
    )

    token_count: int = Field(
        default=0,
        ge=0,
    )

    embedding_id: str | None = None


# ============================================================
# SIMILARITY MATCH
# ============================================================

class SimilarityMatch(BaseModel):
    """
    Stores evidence of similarity between two content chunks.

    Includes the original passages, similarity score and
    source locations for human verification.
    """

    model_config = ConfigDict(extra="forbid")

    query_document_id: str

    matched_document_id: str

    query_chunk_id: str

    matched_chunk_id: str

    similarity_score: float = Field(
        ge=0.0,
        le=1.0,
    )

    query_passage: str

    matched_passage: str

    query_location: SourceLocation

    matched_location: SourceLocation

    match_type: str

    explanation: str = ""

    # Report-layer labels are optional so existing detector callers keep the
    # same constructor interface. They are filled only from known metadata.
    query_document_name: str | None = None

    matched_document_name: str | None = None

    source_name: str | None = None


# ============================================================
# INTEGRITY SCORES
# ============================================================

class IntegrityScores(BaseModel):
    """
    Stores independent integrity detection signals.

    Similarity scores and the optional AI surface indicator range from 0 to
    100. ``ai_generated_probability`` is retained for compatibility with older
    calibrated systems; the current heuristic must use the explicitly named
    ``ai_content_indicator_score`` field instead.
    """

    model_config = ConfigDict(extra="forbid")

    peer_similarity_percentage: float = Field(
        ge=0,
        le=100,
    )

    external_similarity_percentage: float = Field(
        ge=0,
        le=100,
    )

    ai_generated_probability: float | None = Field(default=None, ge=0, le=100)

    ai_content_indicator_score: float | None = Field(default=None, ge=0, le=100)

    ai_content_indicator_status: Literal[
        "not_assessed", "insufficient_evidence", "indicator_available"
    ] = "not_assessed"

    @model_validator(mode="after")
    def validate_ai_score_semantics(self):
        """Keep a calibrated probability distinct from a heuristic indicator."""
        if (
            self.ai_generated_probability is not None
            and self.ai_content_indicator_score is not None
        ):
            raise ValueError(
                "Provide a legacy AI probability or an AI content indicator, not both."
            )
        if (
            self.ai_content_indicator_status == "indicator_available"
            and self.ai_content_indicator_score is None
        ):
            raise ValueError(
                "indicator_available status requires ai_content_indicator_score."
            )
        if (
            self.ai_content_indicator_status != "indicator_available"
            and self.ai_content_indicator_score is not None
        ):
            raise ValueError(
                "An AI content indicator score requires indicator_available status."
            )
        return self


# ============================================================
# INTEGRITY REPORT
# ============================================================

class IntegrityReport(BaseModel):
    """
    Final structured integrity assessment for a submission.

    Contains independent scores, matching evidence,
    multimodal matches and human-readable explanations.
    """

    model_config = ConfigDict(extra="forbid")

    document_id: str

    total_integrity_risk: RiskLevel

    scores: IntegrityScores

    peer_matches: list[SimilarityMatch] = Field(
        default_factory=list
    )

    external_matches: list[SimilarityMatch] = Field(
        default_factory=list
    )

    multimodal_matches: list[SimilarityMatch] = Field(
        default_factory=list
    )

    explanations: list[str] = Field(
        default_factory=list
    )

    metadata: dict = Field(default_factory=dict)

    generated_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
