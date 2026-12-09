
import re
import unicodedata


class TextNormalizer:
    """
    Normalize extracted document text for reliable comparison.

    Original extracted text is not modified. This class produces
    a separate normalized representation for downstream processing.
    """

    ZERO_WIDTH_CHARS = (
        "\u200b",
        "\u200c",
        "\u200d",
        "\ufeff",
        "\u00ad",
    )

    @staticmethod
    def normalize(text: str, lowercase: bool = True) -> str:
        if not isinstance(text, str):
            raise TypeError("Input text must be a string.")

        if not text:
            return ""

        # Standardize Unicode characters.
        text = unicodedata.normalize("NFKC", text)

        # Remove zero-width and invisible formatting characters.
        for char in TextNormalizer.ZERO_WIDTH_CHARS:
            text = text.replace(char, "")

        # Standardize common whitespace characters.
        text = text.replace("\u00a0", " ")
        text = text.replace("\r\n", "\n").replace("\r", "\n")

        # Remove unwanted control characters while retaining
        # line breaks and tabs.
        text = "".join(
            char
            for char in text
            if unicodedata.category(char) != "Cc"
            or char in "\n\t"
        )

        # Collapse repeated whitespace.
        text = re.sub(r"\s+", " ", text).strip()

        if lowercase:
            text = text.casefold()

        return text

    @staticmethod
    def normalize_for_display(text: str) -> str:
        """Normalize spacing and Unicode without changing case."""
        return TextNormalizer.normalize(text, lowercase=False)
