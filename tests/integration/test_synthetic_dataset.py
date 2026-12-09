"""Integration checks over the checked-in synthetic assessment data."""

from scripts.validate_synthetic_dataset import validate_dataset


def test_synthetic_dataset_manifest_and_files_validate():
    result = validate_dataset()

    assert result["status"] == "passed"
    assert result["counts"] == {"pdf": 5, "docx": 5, "mp4": 3}
    assert result["relationships"]["exact_relationships_declared"] >= 1
    assert result["relationships"]["paraphrase_relationships_declared"] >= 2
    assert result["relationships"]["cross_modal_relationships_declared"] >= 1
    assert result["relationships"]["original_samples_checked"] >= 2


def test_video_validation_records_external_ffmpeg_limitation_when_missing():
    result = validate_dataset()
    if result["existing_video_extractor"].startswith("blocked"):
        assert "FFmpeg executable not found" in result["existing_video_extractor"]
