
from pathlib import Path

from docx import Document
from docx.opc.exceptions import PackageNotFoundError

from src.core.schemas import (
    ExtractedDocument,
    ExtractedSegment,
    FileType,
    SourceLocation,
    SourceType,
)


class DOCXExtractionError(Exception):
    """Raised when a DOCX document cannot be extracted."""


class DOCXExtractor:
    """Extract paragraphs and tables from DOCX documents."""

    def extract(self, file_path: str | Path) -> ExtractedDocument:
        path = Path(file_path)

        if not path.exists():
            raise DOCXExtractionError(f"File not found: {path}")

        if not path.is_file():
            raise DOCXExtractionError(f"Path is not a file: {path}")

        if path.suffix.lower() != ".docx":
            raise DOCXExtractionError("Unsupported file type. Expected .docx")

        try:
            document = Document(str(path))
        except (PackageNotFoundError, ValueError, OSError) as exc:
            raise DOCXExtractionError(
                f"Unable to open DOCX document: {exc}"
            ) from exc

        segments = []
        paragraph_count = 0
        table_count = 0

        # Extract paragraphs in document order.
        for index, paragraph in enumerate(document.paragraphs):
            text = paragraph.text.strip()

            if not text:
                continue

            paragraph_count += 1

            segments.append(
                ExtractedSegment(
                    text=text,
                    location=SourceLocation(
                        source_type=SourceType.DOCUMENT_PARAGRAPH,
                        paragraph_index=index,
                    ),
                    metadata={"content_type": "paragraph"},
                )
            )

        # Extract table cells.
        for table_index, table in enumerate(document.tables):
            for row_index, row in enumerate(table.rows):
                for cell_index, cell in enumerate(row.cells):
                    text = cell.text.strip()

                    if not text:
                        continue

                    table_count += 1

                    segments.append(
                        ExtractedSegment(
                            text=text,
                            location=SourceLocation(
                                source_type=SourceType.DOCUMENT_PARAGRAPH,
                                paragraph_index=(
                                    len(document.paragraphs)
                                    + table_index * 1000
                                    + row_index * 10
                                    + cell_index
                                ),
                            ),
                            metadata={
                                "content_type": "table_cell",
                                "table_index": table_index,
                                "row_index": row_index,
                                "cell_index": cell_index,
                            },
                        )
                    )

        if not segments:
            raise DOCXExtractionError(
                "No extractable text found in the DOCX document."
            )

        extracted_text = "\n".join(segment.text for segment in segments)

        return ExtractedDocument(
            document_id=path.stem,
            file_name=path.name,
            file_type=FileType.DOCX,
            file_path=str(path.resolve()),
            extracted_text=extracted_text,
            segments=segments,
            locations=[segment.location for segment in segments],
            metadata={
                "paragraph_count": paragraph_count,
                "table_cell_count": table_count,
                "table_count": len(document.tables),
            },
            extraction_success=True,
        )
