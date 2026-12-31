"""Exceptions raised by gena-optimizer."""


class GenaOptimizerError(Exception):
    """Base class for every error raised by this library."""


class ModelError(GenaOptimizerError):
    """A language-model API call failed or returned an unusable response."""


class TruncatedResponseError(ModelError):
    """A language-model reply was truncated by a token limit."""

    def __init__(self, message: str, *, partial_text: str | None = None) -> None:
        super().__init__(message)
        self.partial_text = partial_text


class CompactionError(GenaOptimizerError):
    """A conversation could not be compacted."""
