
"""
AuthenIQ - PDF Extraction Engine

Extracts text page by page while preserving source locations.
"""

from pathlib import Path

import pymupdf

from src.core.schemas import (
    ExtractedDocument,
    ExtractedSegment,
    FileType,
    SourceLocation,
    SourceType,
)


class PDFExtractionError(Exception):
    """Raised when a PDF cannot be processed."""


class PDFExtractor:
    """Extracts text and metadata from PDF documents."""

    def extract(self, file_path: str | Path) -> ExtractedDocument:
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {path}")

        if not path.is_file():
            raise PDFExtractionError(f"Not a regular file: {path}")

        if path.suffix.lower() != ".pdf":
            raise PDFExtractionError(f"Unsupported file type: {path.suffix}")

        segments = []
        locations = []
        page_count = 0
        skipped_pages = 0

        try:
            with pymupdf.open(path) as pdf:
                if pdf.is_encrypted:
                    raise PDFExtractionError(
                        "Password-protected PDF is not supported."
                    )

                if pdf.page_count == 0:
                    raise PDFExtractionError("PDF contains no pages.")

                page_count = pdf.page_count

                for page_index, page in enumerate(pdf):
                    text = page.get_text("text").strip()

                    if not text:
                        skipped_pages += 1
                        continue

                    location = SourceLocation(
                        source_type=SourceType.DOCUMENT_PAGE,
                        page_number=page_index + 1,
                    )

                    segments.append(
                        ExtractedSegment(
                            text=text,
                            location=location,
                            metadata={
                                "page_index": page_index,
                            },
                        )
                    )

                    locations.append(location)

        except PDFExtractionError:
            raise
        except Exception as exc:
            raise PDFExtractionError(
                f"Unable to extract PDF '{path.name}': {exc}"
            ) from exc

        if not segments:
            raise PDFExtractionError(
                "No extractable text found. The PDF may be scanned or empty."
            )

        extracted_text = "\n\n".join(
            segment.text for segment in segments
        )

        return ExtractedDocument(
            file_name=path.name,
            file_type=FileType.PDF,
            file_path=str(path.resolve()),
            extracted_text=extracted_text,
            segments=segments,
            locations=locations,
            metadata={
                "page_count": page_count,
                "extracted_page_count": len(segments),
                "skipped_page_count": skipped_pages,
                "extraction_method": "PyMuPDF",
                "is_scanned_pdf": False,
            },
        )
