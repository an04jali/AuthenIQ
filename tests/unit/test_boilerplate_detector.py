
import pytest

from src.preprocessing.boilerplate_detector import BoilerplateDetector


@pytest.fixture
def detector():
    return BoilerplateDetector(
        min_document_ratio=0.60,
        min_documents=3,
        min_line_length=12,
    )


def test_detect_common_line_across_documents(detector):
    documents = {
        "doc1": "University Case Study Instructions\nOriginal analysis one.",
        "doc2": "University Case Study Instructions\nOriginal analysis two.",
        "doc3": "University Case Study Instructions\nOriginal analysis three.",
        "doc4": "Completely different content here.",
    }

    result = detector.detect(documents)
    assert "university case study instructions" in result


def test_does_not_flag_line_repeated_in_one_document(detector):
    documents = {
        "doc1": (
            "Repeated institutional instructions\n"
            "Repeated institutional instructions\n"
            "Original analysis."
        ),
        "doc2": "Different content for this submission.",
        "doc3": "Another independent submission.",
    }

    result = detector.detect(documents)
    assert "repeated institutional instructions" not in result


def test_detect_is_case_insensitive(detector):
    documents = {
        "doc1": "UNIVERSITY SUBMISSION GUIDELINES",
        "doc2": "University Submission Guidelines",
        "doc3": "university submission guidelines",
    }

    result = detector.detect(documents)
    assert "university submission guidelines" in result


def test_short_lines_are_ignored(detector):
    documents = {
        "doc1": "Page 1",
        "doc2": "Page 1",
        "doc3": "Page 1",
    }

    result = detector.detect(documents)
    assert "page 1" not in result


def test_remove_boilerplate_preserves_original_content(detector):
    text = (
        "University Submission Guidelines\n"
        "My original research is about AI systems."
    )

    cleaned = detector.remove(
        text,
        {"university submission guidelines"},
    )

    assert "University Submission Guidelines" not in cleaned
    assert "My original research is about AI systems." in cleaned


def test_remove_preserves_non_boilerplate_casing(detector):
    text = "My Original Research Is Important."

    cleaned = detector.remove(text, set())
    assert cleaned == text


def test_process_returns_audit_metadata(detector):
    documents = {
        "doc1": "Common assignment instructions\nOriginal content one.",
        "doc2": "Common assignment instructions\nOriginal content two.",
        "doc3": "Common assignment instructions\nOriginal content three.",
    }

    result = detector.process(documents)

    assert result["boilerplate_count"] >= 1
    assert "common assignment instructions" in result["boilerplate_lines"]
    assert "Original content one." in result["cleaned_documents"]["doc1"]


def test_empty_input_returns_empty_results(detector):
    result = detector.process({})

    assert result["boilerplate_lines"] == []
    assert result["cleaned_documents"] == {}
    assert result["boilerplate_count"] == 0


def test_invalid_document_input_raises_error(detector):
    with pytest.raises(TypeError):
        detector.detect(["not", "a", "dictionary"])


def test_invalid_document_text_raises_error(detector):
    with pytest.raises(TypeError):
        detector.detect({"doc1": 123})


def test_invalid_threshold_raises_error():
    with pytest.raises(ValueError):
        BoilerplateDetector(min_document_ratio=0)


def test_invalid_minimum_documents_raises_error():
    with pytest.raises(ValueError):
        BoilerplateDetector(min_documents=1)
