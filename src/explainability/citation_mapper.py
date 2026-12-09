"""Format only source locations explicitly present in extracted metadata."""

from __future__ import annotations

import math
from typing import Mapping

from src.core.schemas import SourceLocation, SourceType


class CitationMapper:
    """Create human-readable document and passage citations without inference."""

    @staticmethod
    def document_name(
        document_id: str,
        document_names: Mapping[str, str] | None = None,
    ) -> str:
        """Resolve a known name or clearly mark the absent name metadata."""
        name = (document_names or {}).get(document_id)
        if isinstance(name, str) and name.strip():
            return name.strip()
        return f"Document name unavailable (ID: {document_id})"

    @staticmethod
    def format_timestamp(seconds: float) -> str:
        """Format a non-negative timestamp as HH:MM:SS.mmm."""
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("timestamp must be finite and non-negative.")
        milliseconds_total = round(seconds * 1000)
        hours, remainder = divmod(milliseconds_total, 3_600_000)
        minutes, remainder = divmod(remainder, 60_000)
        whole_seconds, milliseconds = divmod(remainder, 1000)
        return f"{hours:02d}:{minutes:02d}:{whole_seconds:02d}.{milliseconds:03d}"

    def format_location(
        self,
        location: SourceLocation | None,
        document_name: str,
    ) -> str:
        """Format known PDF, DOCX, or video locations, otherwise state unknown."""
        name = document_name.strip() or "Document name unavailable"
        if location is None:
            return f"{name}; source location unavailable in extracted metadata"
        if location.source_type == SourceType.DOCUMENT_PAGE:
            if location.page_number is not None:
                return f"{name}, page {location.page_number}"
        elif location.source_type == SourceType.DOCUMENT_PARAGRAPH:
            if location.paragraph_index is not None:
                return f"{name}, paragraph index {location.paragraph_index}"
        elif location.source_type == SourceType.VIDEO_TIMESTAMP:
            if (
                location.start_seconds is not None
                and location.end_seconds is not None
                and math.isfinite(location.start_seconds)
                and math.isfinite(location.end_seconds)
                and 0 <= location.start_seconds <= location.end_seconds
            ):
                start = self.format_timestamp(location.start_seconds)
                end = self.format_timestamp(location.end_seconds)
                return f"{name}, {start}–{end}"
        return f"{name}; source location unavailable in extracted metadata"
