import pytest

from src.evaluation.metrics import calculate_binary_metrics, canonical_pair


def test_pair_metrics_counts_and_confusion_matrix():
    truth = {("a.pdf", "b.docx"), ("a.pdf", "c.pdf")}
    predictions = {("a.pdf", "b.docx"), ("b.docx", "d.docx")}
    universe = {
        ("a.pdf", "b.docx"),
        ("a.pdf", "c.pdf"),
        ("a.pdf", "d.docx"),
        ("b.docx", "c.pdf"),
        ("b.docx", "d.docx"),
        ("c.pdf", "d.docx"),
    }
    result = calculate_binary_metrics(truth, predictions, universe)
    assert (result.true_positive, result.false_positive) == (1, 1)
    assert (result.false_negative, result.true_negative) == (1, 3)
    assert result.confusion_matrix == ((3, 1), (1, 1))
    assert result.precision == 0.5
    assert result.recall == 0.5
    assert result.f1 == 0.5


def test_ground_truth_must_be_inside_declared_candidate_universe():
    with pytest.raises(ValueError, match="outside candidate universe"):
        calculate_binary_metrics({("a", "b")}, set(), set())


def test_pair_canonicalization_is_order_independent():
    assert canonical_pair("z.docx", "a.pdf") == canonical_pair("a.pdf", "z.docx")


def test_zero_predicted_positives_reports_zero_precision_and_f1_when_truth_exists():
    result = calculate_binary_metrics(
        {("a.pdf", "b.pdf")},
        set(),
        {("a.pdf", "b.pdf"), ("a.pdf", "c.pdf")},
    )
    assert result.precision == 0.0
    assert result.recall == 0.0
    assert result.f1 == 0.0
