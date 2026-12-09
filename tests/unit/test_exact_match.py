import pytest

from src.core.schemas import FileType, SourceLocation, SourceType, TextChunk
from src.detection.exact_match import ExactMatchDetector


def chunk(chunk_id, document_id, text, page=1):
    return TextChunk(
        chunk_id=chunk_id,
        document_id=document_id,
        file_name=f"{document_id}.pdf",
        file_type=FileType.PDF,
        text=text,
        chunk_index=page - 1,
        location=SourceLocation(source_type=SourceType.DOCUMENT_PAGE, page_number=page),
    )


def test_exact_copy_matches_across_different_documents_and_preserves_originals():
    original = "A sufficiently long passage copied across submissions."
    copied = "  A SUFFICIENTLY long passage copied across submissions.  "

    matches = ExactMatchDetector(min_characters=30).find_matches(
        [chunk("a", "doc-a", original), chunk("b", "doc-b", copied, page=3)]
    )

    assert len(matches) == 1
    assert matches[0].similarity_score == 1.0
    assert matches[0].query_passage == original
    assert matches[0].matched_passage == copied
    assert matches[0].query_location.page_number == 1
    assert matches[0].matched_location.page_number == 3
    assert "exact normalized passage" in matches[0].explanation


def test_different_passages_do_not_match():
    matches = ExactMatchDetector(min_characters=25).find_matches(
        [
            chunk("a", "doc-a", "Original passage about apples and orchards."),
            chunk("b", "doc-b", "Different passage about oceans and weather."),
        ]
    )

    assert matches == []


def test_exact_passage_inside_different_surrounding_text_is_detected():
    shared = "This particular passage is copied exactly between documents."
    left = chunk("left", "doc-left", f"Opening context. {shared} Additional notes.")
    right = chunk("right", "doc-right", f"Unrelated start. {shared} Different ending.")

    matches = ExactMatchDetector(min_characters=30).find_matches([left, right])

    assert len(matches) == 1
    assert matches[0].query_passage == left.text
    assert matches[0].matched_passage == right.text
    assert shared.lower() in matches[0].explanation


def test_normalization_ignores_whitespace_and_case():
    matches = ExactMatchDetector(min_characters=10).find_matches(
        [
            chunk("a", "doc-a", "AuthenIQ   compares\ncontent across files."),
            chunk("b", "doc-b", "autheniq compares content across files."),
        ]
    )

    assert len(matches) == 1


def test_self_matches_and_short_common_fragments_are_excluded():
    detector = ExactMatchDetector(min_characters=25)
    matches = detector.find_matches(
        [
            chunk("a", "same-doc", "A very short phrase."),
            chunk("b", "same-doc", "A very short phrase."),
            chunk("c", "other-doc", "A very short phrase."),
            chunk("d", "third-doc", "Page 1"),
        ]
    )

    assert matches == []


def test_repeated_passage_inside_one_document_is_not_duplicated():
    repeated = "The same substantive paragraph repeats in this document."
    matches = ExactMatchDetector(min_characters=20).find_matches(
        [
            chunk("a1", "doc-a", repeated, page=1),
            chunk("a2", "doc-a", repeated, page=2),
            chunk("b1", "doc-b", repeated),
        ]
    )

    assert len(matches) == 1
    assert matches[0].query_chunk_id == "a1"


def test_empty_and_invalid_inputs():
    detector = ExactMatchDetector()
    assert detector.find_matches([]) == []
    with pytest.raises(TypeError, match="sequence of TextChunk"):
        detector.find_matches("not chunks")
    with pytest.raises(TypeError, match=r"chunks\[0\]"):
        detector.find_matches(["not a chunk"])
    with pytest.raises(ValueError, match="Duplicate chunk_id"):
        detector.find_matches([chunk("x", "a", "Long enough passage."), chunk("x", "b", "Long enough passage.")])


def test_invalid_minimum_length():
    with pytest.raises(ValueError, match="min_characters"):
        ExactMatchDetector(min_characters=0)
