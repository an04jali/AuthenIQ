import pytest

from src.detection.ai_content_detector import AIContentDetector


def test_short_text_returns_insufficient_evidence_without_score():
    assessment = AIContentDetector(min_words=20, min_sentences=3).analyze(
        "A short sentence with too little evidence."
    )

    assert assessment.status == "insufficient_evidence"
    assert assessment.indicator_score is None
    assert assessment.indicator_band is None
    assert "not a calibrated probability" in assessment.explanation


def test_repetitive_text_has_measurable_repetition_and_high_indicator():
    sentence = "the same words repeat in a regular sentence."
    text = " ".join(sentence for _ in range(8))
    assessment = AIContentDetector(min_words=20, min_sentences=3).analyze(text)

    assert assessment.status == "indicator_available"
    assert assessment.features.repeated_ngram_rate > 0.5
    assert assessment.features.token_repetition_rate > 0.5
    assert assessment.indicator_score > 70
    assert "uncalibrated" in assessment.explanation


def test_varied_sentence_lengths_lower_uniformity_feature():
    varied = (
        "One short sentence. "
        "This medium sentence contains several distinct words and a surprising phrase. "
        "Now another sentence. "
        "Additionally this extraordinarily long final sentence contains a number of "
        "unique terms which substantially increases the sentence length compared "
        "with the first sentence."
    )
    repetitive = " ".join(
        "Different terms occur regularly throughout this balanced sentence."
        for _ in range(8)
    )
    detector = AIContentDetector(min_words=20, min_sentences=3)
    varied_assessment = detector.analyze(varied)
    repetitive_assessment = detector.analyze(repetitive)

    assert varied_assessment.features.sentence_length_coefficient_of_variation > (
        repetitive_assessment.features.sentence_length_coefficient_of_variation
    )
    assert varied_assessment.indicator_score < repetitive_assessment.indicator_score


def test_reproducible_score_and_bounded_output():
    text = " ".join(
        f"Sentence number {index} adds distinct vocabulary and detail."
        for index in range(12)
    )
    detector = AIContentDetector(min_words=20, min_sentences=3)

    first = detector.analyze(text)
    second = detector.analyze(text)

    assert first == second
    assert 0 <= first.indicator_score <= 100


def test_empty_and_invalid_text():
    detector = AIContentDetector()
    assert detector.analyze("").status == "insufficient_evidence"
    with pytest.raises(TypeError, match="text must be a string"):
        detector.analyze(42)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"min_words": 0}, "min_words"),
        ({"min_sentences": 0}, "min_sentences"),
        ({"sentence_cv_saturation": 0}, "sentence_cv_saturation"),
        ({"repetition_ngram_size": 0}, "repetition_ngram_size"),
        ({"weights": {"sentence_length_regularity": 0, "repeated_ngram_rate": 0, "token_repetition_rate": 0}}, "weight"),
        ({"low_max": 80, "high_min": 70}, "low_max"),
    ],
)
def test_invalid_thresholds_and_weights(kwargs, message):
    with pytest.raises(ValueError, match=message):
        AIContentDetector(**kwargs)
