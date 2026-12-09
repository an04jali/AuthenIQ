"""End-to-end, isolated-batch AuthenIQ processing orchestration."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import re
from pathlib import Path
import tempfile
from typing import Callable, Sequence
from uuid import uuid4

import numpy as np

from src.core.config import PROJECT_ROOT, load_project_config
from src.core.schemas import ExtractedDocument, FileType, SimilarityMatch, TextChunk
from src.detection.ai_content_detector import AIContentAssessment, AIContentDetector
from src.detection.cross_modal_match import CrossModalMatchDetector
from src.detection.exact_match import ExactMatchDetector
from src.detection.external_similarity import (
    ExternalSimilarityDetector,
    ExternalSimilarityMatch,
    ReferenceSourceMetadata,
)
from src.detection.peer_similarity import PeerSimilarityAnalyzer, PeerSimilarityResult
from src.detection.semantic_match import SemanticMatchDetector
from src.embeddings.embedder import EmbeddingBatch, TextChunkEmbedder
from src.indexing.index_manager import IndexManager
from src.indexing.retriever import Retriever
from src.ingestion.docx_extractor import DOCXExtractor
from src.ingestion.pdf_extractor import PDFExtractor
from src.ingestion.video_extractor import VideoExtractor
from src.pipeline.reporting_pipeline import DocumentReportPipeline
from src.preprocessing.boilerplate_detector import BoilerplateDetector
from src.preprocessing.chunker import TextChunker
from src.preprocessing.normalizer import TextNormalizer
from src.reporting.batch_reporter import (
    BatchReportArtifacts,
    BatchReporter,
    ProcessedDocumentReport,
)


ProgressCallback = Callable[[str], None]


@dataclass(frozen=True)
class IntegrityRunResult:
    """Outputs and counts from one isolated submission batch."""

    artifacts: BatchReportArtifacts
    extracted_document_count: int
    failed_document_count: int
    chunk_count: int
    warnings: tuple[str, ...]
    index_directory: Path | None


class IntegrityPipeline:
    """Run extraction through reporting for one input batch.

    Every call builds fresh FAISS indexes, so prior runs cannot contaminate
    candidate retrieval. Supplying ``index_dir`` retains a run-specific index
    generation for inspection; otherwise temporary index files are removed at
    the end of the run. Document IDs are derived from relative paths and file
    bytes, giving stable chunk IDs for unchanged inputs.
    """

    def __init__(
        self,
        *,
        embedder: TextChunkEmbedder | None = None,
        video_extractor: VideoExtractor | None = None,
        batch_reporter: BatchReporter | None = None,
        progress: ProgressCallback | None = None,
    ) -> None:
        self.embedder = embedder or TextChunkEmbedder()
        self.video_extractor = video_extractor
        self.batch_reporter = batch_reporter or BatchReporter()
        self.progress = progress or (lambda message: None)
        config = load_project_config()
        settings = config["settings"]
        threshold_settings = config["thresholds"]
        chunk_settings = settings["chunking"]
        self.chunker = TextChunker(
            max_words=int(chunk_settings["max_words"]),
            overlap_words=int(chunk_settings["overlap_words"]),
            min_words=int(chunk_settings["min_words"]),
        )
        bp = threshold_settings["boilerplate"]
        self.boilerplate_settings = {
            "min_document_ratio": float(bp["min_document_ratio"]),
            "min_documents": int(bp["min_documents"]),
            "min_line_length": int(bp["min_line_length"]),
        }
        self._pdf_extractor = PDFExtractor()
        self._docx_extractor = DOCXExtractor()
        self._video_extractor = video_extractor
        self._document_report_pipeline = DocumentReportPipeline()
        self._ai_detector = AIContentDetector()
        self._exact_detector = ExactMatchDetector()
        self.last_extraction_errors: dict[str, str] = {}

    @staticmethod
    def _stable_document_id(path: Path, base_dir: Path | None) -> str:
        identity = path.name
        if base_dir is not None:
            try:
                identity = path.resolve().relative_to(base_dir.resolve()).as_posix()
            except ValueError:
                identity = path.resolve().as_posix()
        digest = hashlib.sha256()
        digest.update(identity.casefold().encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
        return "doc_" + digest.hexdigest()[:24]

    def _extract(self, path: Path, document_id: str) -> ExtractedDocument:
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            document = self._pdf_extractor.extract(path)
        elif suffix == ".docx":
            document = self._docx_extractor.extract(path)
        elif suffix == ".mp4":
            if self._video_extractor is None:
                self._video_extractor = VideoExtractor()
            document = self._video_extractor.extract(path)
        else:
            raise ValueError(f"Unsupported submission extension: {path.suffix}")
        payload = document.model_dump(mode="python")
        payload["document_id"] = document_id
        return ExtractedDocument.model_validate(payload)

    @staticmethod
    def _paragraph_units(text: str) -> list[str]:
        """Split paragraphs and sentence-like units for cross-format matching."""
        return [
            part.strip()
            for part in re.split(r"(?<=[.!?:;])\s+|\n\s*\n", text)
            if part.strip()
        ]

    def _remove_common_boilerplate(
        self, documents: Sequence[ExtractedDocument]
    ) -> tuple[list[ExtractedDocument], list[str]]:
        by_type: dict[FileType, list[ExtractedDocument]] = {}
        for document in documents:
            by_type.setdefault(document.file_type, []).append(document)
        boilerplate: set[str] = set()
        for typed_documents in by_type.values():
            if len(typed_documents) < 2:
                continue
            units_by_document = {
                document.document_id: "\n".join(
                    TextNormalizer.normalize(unit)
                    for segment in document.segments
                    for unit in self._paragraph_units(segment.text)
                )
                for document in typed_documents
            }
            detector = BoilerplateDetector(**self.boilerplate_settings)
            boilerplate.update(detector.detect(units_by_document))
        cleaned: list[ExtractedDocument] = []
        for document in documents:
            segments = []
            for segment in document.segments:
                kept = [
                    unit
                    for unit in self._paragraph_units(segment.text)
                    if TextNormalizer.normalize(unit) not in boilerplate
                ]
                text = "\n".join(kept).strip()
                if text:
                    segments.append(
                        segment.model_copy(update={"text": text})
                    )
            payload = document.model_dump(mode="python")
            payload["segments"] = segments
            payload["extracted_text"] = "\n\n".join(segment.text for segment in segments)
            cleaned.append(ExtractedDocument.model_validate(payload))
        return cleaned, sorted(boilerplate)

    @staticmethod
    def _embedding_subset(chunks: Sequence[TextChunk], embeddings: EmbeddingBatch) -> EmbeddingBatch:
        rows = {chunk_id: index for index, chunk_id in enumerate(embeddings.chunk_ids)}
        indices = [rows[chunk.chunk_id] for chunk in chunks]
        vectors = (
            embeddings.vectors[indices]
            if indices
            else np.empty((0, embeddings.dimension), dtype=np.float32)
        )
        return EmbeddingBatch(
            chunk_ids=tuple(chunk.chunk_id for chunk in chunks),
            vectors=np.ascontiguousarray(vectors, dtype=np.float32),
        )

    @staticmethod
    def _reverse_cross_modal(match: SimilarityMatch) -> SimilarityMatch:
        return match.model_copy(
            update={
                "query_document_id": match.matched_document_id,
                "matched_document_id": match.query_document_id,
                "query_chunk_id": match.matched_chunk_id,
                "matched_chunk_id": match.query_chunk_id,
                "query_passage": match.matched_passage,
                "matched_passage": match.query_passage,
                "query_location": match.matched_location,
                "matched_location": match.query_location,
                "query_document_name": match.matched_document_name,
                "matched_document_name": match.query_document_name,
            }
        )

    def _extract_reference_documents(
        self, reference_dir: Path | None, warnings: list[str]
    ) -> list[ExtractedDocument]:
        if reference_dir is None:
            return []
        references: list[ExtractedDocument] = []
        if not reference_dir.is_dir():
            warnings.append(f"Reference directory is unavailable: {reference_dir}")
            return references
        for path in sorted(reference_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in {".pdf", ".docx", ".mp4"}:
                continue
            document_id = "ref_" + self._stable_document_id(path, reference_dir)[4:]
            try:
                references.append(self._extract(path, document_id))
            except Exception as exc:
                warnings.append(f"Reference skipped ({path.name}): {exc}")
        return references

    def run(
        self,
        files: Sequence[str | Path],
        output_dir: str | Path,
        *,
        reference_dir: str | Path | None = None,
        index_dir: str | Path | None = None,
    ) -> IntegrityRunResult:
        """Process a batch and emit per-document plus aggregate reports."""
        if not files:
            raise ValueError("At least one input file is required.")
        input_paths = [Path(item).expanduser().resolve() for item in files]
        if any(not path.is_file() for path in input_paths):
            missing = next(path for path in input_paths if not path.is_file())
            raise FileNotFoundError(f"Input file does not exist or is not a file: {missing}")
        input_paths = sorted(set(input_paths), key=lambda path: str(path).casefold())
        output_path = Path(output_dir).expanduser().resolve()
        output_path.mkdir(parents=True, exist_ok=True)
        run_id = uuid4().hex[:12]
        reference_path = Path(reference_dir).expanduser().resolve() if reference_dir else None
        common_base = None
        if len({path.parent for path in input_paths}) == 1:
            common_base = input_paths[0].parent

        warnings: list[str] = []
        processed: list[ProcessedDocumentReport] = []
        extracted: list[ExtractedDocument] = []
        names_by_id: dict[str, str] = {}
        self.last_extraction_errors = {}
        for position, path in enumerate(input_paths, 1):
            name = path.name
            document_id = self._stable_document_id(path, common_base)
            names_by_id[document_id] = name
            self.progress(f"[{position}/{len(input_paths)}] Extracting {name}")
            try:
                document = self._extract(path, document_id)
                extracted.append(document)
            except Exception as exc:
                message = str(exc)
                self.last_extraction_errors[name] = message
                processed.append(
                    ProcessedDocumentReport(
                        document_id=document_id,
                        document_name=name,
                        error_message=message,
                    )
                )

        extracted, boilerplate = self._remove_common_boilerplate(extracted) if extracted else ([], [])
        if boilerplate:
            self.progress(f"Removed {len(boilerplate)} corpus-level boilerplate unit(s).")
        chunks_by_document = {
            document.document_id: self.chunker.chunk_document(document)
            for document in extracted
        }
        all_chunks = [chunk for chunks in chunks_by_document.values() for chunk in chunks]
        reference_documents = self._extract_reference_documents(reference_path, warnings)
        reference_chunks = [
            chunk
            for document in reference_documents
            for chunk in self.chunker.chunk_document(document)
        ]
        all_index_chunks = [*all_chunks, *reference_chunks]

        if all_index_chunks:
            self.progress(f"Embedding {len(all_index_chunks)} text chunk(s)")
            try:
                all_embeddings = self.embedder.encode(all_index_chunks)
            except Exception as exc:
                error = f"Embedding stage unavailable; no integrity score was produced: {exc}"
                warnings.append(error)
                for document in extracted:
                    processed.append(
                        ProcessedDocumentReport(
                            document_id=document.document_id,
                            document_name=document.file_name,
                            error_message=error,
                        )
                    )
                artifacts = self.batch_reporter.generate(
                    processed, output_path, batch_id=run_id
                )
                return IntegrityRunResult(
                    artifacts=artifacts,
                    extracted_document_count=len(extracted),
                    failed_document_count=len(processed),
                    chunk_count=len(all_chunks),
                    warnings=tuple(warnings),
                    index_directory=None,
                )
        else:
            all_embeddings = EmbeddingBatch((), np.empty((0, 0), dtype=np.float32))

        retained_index: Path | None = None
        if index_dir is not None:
            retained_index = Path(index_dir).expanduser().resolve() / run_id
            retained_index.mkdir(parents=True, exist_ok=False)
            index_context = None
            index_root = retained_index
        else:
            index_context = tempfile.TemporaryDirectory(prefix="autheniq-index-")
            index_root = Path(index_context.name)

        try:
            submission_index = IndexManager(index_root / "submissions").load()
            all_index = IndexManager(index_root / "all_sources").load()
            if all_chunks:
                submission_index.add(all_chunks, self._embedding_subset(all_chunks, all_embeddings))
            if all_index_chunks:
                all_index.add(all_index_chunks, all_embeddings)

            peer_analyzer = PeerSimilarityAnalyzer(
                SemanticMatchDetector(Retriever(submission_index))
            )
            cross_detector = CrossModalMatchDetector(Retriever(submission_index))
            cross_matches = (
                cross_detector.find_matches(all_chunks, self._embedding_subset(all_chunks, all_embeddings))
                if all_chunks
                else []
            )
            external_results: dict[str, list[ExternalSimilarityMatch]] = {
                document.document_id: [] for document in extracted
            }
            if reference_chunks and all_chunks:
                source_metadata = {
                    doc.document_id: ReferenceSourceMetadata(
                        source_name=doc.file_name,
                        source_uri=doc.file_path,
                        metadata={"source_type": "local_reference"},
                    )
                    for doc in reference_documents
                }
                external_detector = ExternalSimilarityDetector(
                    Retriever(all_index),
                    reference_document_ids={doc.document_id for doc in reference_documents},
                    reference_sources=source_metadata,
                )
                for result in external_detector.find_matches(
                    all_chunks, self._embedding_subset(all_chunks, all_embeddings)
                ):
                    external_results.setdefault(result.evidence.query_document_id, []).append(result)

            reports_by_id: dict[str, ProcessedDocumentReport] = {
                item.document_id: item for item in processed
            }
            document_by_id = {doc.document_id: doc for doc in extracted}
            for position, (document_id, document) in enumerate(document_by_id.items(), 1):
                self.progress(f"[{position}/{len(document_by_id)}] Scoring {document.file_name}")
                document_chunks = chunks_by_document[document_id]
                subset = self._embedding_subset(document_chunks, all_embeddings)
                peer_result: PeerSimilarityResult | None = None
                if document_chunks:
                    peer_result = peer_analyzer.analyze(document_chunks, subset)
                matching_cross: list[SimilarityMatch] = []
                for match in cross_matches:
                    if document_id == match.query_document_id:
                        matching_cross.append(match)
                    elif document_id == match.matched_document_id:
                        matching_cross.append(self._reverse_cross_modal(match))
                ai_assessment: AIContentAssessment = self._ai_detector.analyze(document.extracted_text)
                try:
                    report = self._document_report_pipeline.build_report(
                        document,
                        document_chunks,
                        peer_result=peer_result,
                        external_matches=external_results.get(document_id, []),
                        multimodal_matches=matching_cross,
                        ai_assessment=ai_assessment,
                        document_names=names_by_id,
                        metadata={
                            "pipeline_run_id": run_id,
                            "boilerplate_units_removed": len(boilerplate),
                            "pipeline_warnings": warnings.copy(),
                            "thresholds": load_project_config()["thresholds"]["similarity"],
                        },
                    )
                    reports_by_id[document_id] = ProcessedDocumentReport(
                        document_id=document_id,
                        document_name=document.file_name,
                        report=report,
                    )
                except Exception as exc:
                    reports_by_id[document_id] = ProcessedDocumentReport(
                        document_id=document_id,
                        document_name=document.file_name,
                        error_message=f"Report assembly failed: {exc}",
                    )

            processed = [reports_by_id[key] for key in [*document_by_id, *[item.document_id for item in processed]]]
            artifacts = self.batch_reporter.generate(
                processed, output_path, batch_id=run_id
            )
        finally:
            if index_context is not None:
                index_context.cleanup()

        return IntegrityRunResult(
            artifacts=artifacts,
            extracted_document_count=len(extracted),
            failed_document_count=sum(item.report is None for item in processed),
            chunk_count=len(all_chunks),
            warnings=tuple(warnings),
            index_directory=retained_index,
        )
