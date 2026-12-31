from dataclasses import dataclass
from typing import Literal

from languagemodelcommon.exceptions.rate_limit_exception import RateLimitException

# The OpenAI `ResponseError.code` values a failed turn can report.
TurnFailureCode = Literal["server_error", "rate_limit_exceeded"]


@dataclass(frozen=True, kw_only=True)
class TurnFailure:
    """Why a turn ended with an error message in place of a finished answer.

    Holds the exception's class name and never its text, which can carry user or
    provider data.
    """

    error_type: str
    code: TurnFailureCode

    @classmethod
    def from_exception(cls, *, error: Exception) -> "TurnFailure":
        """Name the original error when the converter wrapped it in one of its own."""
        return cls(
            error_type=type(error.__cause__ or error).__name__,
            code=(
                "rate_limit_exceeded"
                if isinstance(error, RateLimitException)
                else "server_error"
            ),
        )
