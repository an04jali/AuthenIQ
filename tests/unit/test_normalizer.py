
import pytest

from src.preprocessing.normalizer import TextNormalizer


def test_lowercase_normalization():
    result = TextNormalizer.normalize("AuthenIQ CONTENT")
    assert result == "autheniq content"


def test_whitespace_normalization():
    result = TextNormalizer.normalize("Hello    World\n\nPython")
    assert result == "hello world python"


def test_unicode_normalization():
    result = TextNormalizer.normalize("cafe\u0301")
    assert result == "café"


def test_zero_width_characters_removed():
    result = TextNormalizer.normalize("Authen\u200bIQ")
    assert result == "autheniq"


def test_non_breaking_space_replaced():
    result = TextNormalizer.normalize("Hello\u00a0World")
    assert result == "hello world"


def test_empty_text():
    assert TextNormalizer.normalize("") == ""


def test_display_normalization_preserves_case():
    result = TextNormalizer.normalize_for_display("AuthenIQ   Engine")
    assert result == "AuthenIQ Engine"


def test_non_string_input_raises_error():
    with pytest.raises(TypeError):
        TextNormalizer.normalize(123)


def test_punctuation_is_preserved():
    result = TextNormalizer.normalize("Hello, World! It's AuthenIQ.")
    assert result == "hello, world! it's autheniq."
