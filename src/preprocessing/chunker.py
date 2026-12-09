
import re
from typing import List

from src.core.schemas import ExtractedDocument, TextChunk


class TextChunker:
    """
    Splits extracted document segments into overlapping text chunks.

    Each chunk retains the source location of its original segment.
    Word counts are used as a lightweight approximation of token counts.
    """

    def __init__(
        self,
        max_words: int = 300,
        overlap_words: int = 50,
        min_words: int = 1,
    ):
        if max_words < 1:
            raise ValueError("max_words must be positive.")

        if overlap_words < 0:
            raise ValueError("overlap_words cannot be negative.")

        if overlap_words >= max_words:
            raise ValueError("overlap_words must be smaller than max_words.")

        if min_words < 1:
            raise ValueError("min_words must be positive.")

        self.max_words = max_words
        self.overlap_words = overlap_words
        self.min_words = min_words

    @staticmethod
    def _split_words(text: str) -> List[str]:
        """Split text into whitespace-separated words."""
        return re.findall(r"\S+", text.strip())

    def chunk_text(self, text: str) -> List[str]:
        """
        Split a string into overlapping chunks.

        Short text is retained as a single chunk.
        """
        if not isinstance(text, str):
            raise TypeError("text must be a string.")

        words = self._split_words(text)

        if not words:
            return []

        if len(words) <= self.max_words:
            return [" ".join(words)]

        chunks = []
        step = self.max_words - self.overlap_words

        for start in range(0, len(words), step):
            chunk_words = words[start:start + self.max_words]

            if not chunk_words:
                break

            if len(chunk_words) < self.min_words and chunks:
                break

            chunks.append(" ".join(chunk_words))

            if start + self.max_words >= len(words):
                break

        return chunks

    def chunk_document(
        self,
        document: ExtractedDocument,
    ) -> List[TextChunk]:
        """
        Convert an extracted document into source-aware TextChunk objects.

        Each extracted segment is chunked independently so that its original
        page, paragraph, or video timestamp metadata is preserved.
        """
        if not isinstance(document, ExtractedDocument):
            raise TypeError("document must be an ExtractedDocument.")

        if not document.extraction_success:
            return []

        result = []
        chunk_index = 0

        for segment_index, segment in enumerate(document.segments):
            segment_chunks = self.chunk_text(segment.text)

            for local_index, chunk_text in enumerate(segment_chunks):
                token_count = len(self._split_words(chunk_text))

                chunk = TextChunk(
                    chunk_id=(
                        f"{document.document_id}_"
                        f"{segment_index}_{local_index}"
                    ),
                    document_id=document.document_id,
                    file_name=document.file_name,
                    file_type=document.file_type,
                    text=chunk_text,
                    chunk_index=chunk_index,
                    location=segment.location,
                    token_count=token_count,
                    embedding_id=None,
                )

                result.append(chunk)
                chunk_index += 1

        return result

    def chunk_documents(
        self,
        documents: List[ExtractedDocument],
    ) -> List[TextChunk]:
        """Chunk multiple extracted documents."""
        if not isinstance(documents, list):
            raise TypeError("documents must be a list.")

        all_chunks = []

        for document in documents:
            all_chunks.extend(self.chunk_document(document))

        return all_chunks
