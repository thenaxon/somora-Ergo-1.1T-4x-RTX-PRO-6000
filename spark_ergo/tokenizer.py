"""Shared preflight for the SentencePiece file required by the Ergo tokenizer."""

from pathlib import Path


TOKENIZER_REMEDIATION = (
    "Copy tokenizer.model from an Ergo checkpoint whose tokenizer.json is byte-identical "
    "to this pack (compare with cmp first), or use a complete matching checkpoint."
)


def tokenizer_model_issue(checkpoint: Path) -> str | None:
    model = checkpoint / "tokenizer.model"
    try:
        if model.is_file():
            with model.open("rb") as stream:
                if stream.read(1):
                    return None
    except OSError:
        pass
    return f"Missing, unreadable or empty SentencePiece file: {model}"
