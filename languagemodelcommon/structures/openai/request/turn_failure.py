from dataclasses import dataclass

from languagemodelcommon.exceptions.rate_limit_exception import RateLimitException


@dataclass(frozen=True, kw_only=True)
class TurnFailure:
    """Why a turn ended with an error message in place of a finished answer.

    Holds an exception class name and never the exception's text, which can carry
    user or provider data.
    """

    error_type: str

    @classmethod
    def from_exception(cls, *, error: Exception) -> "TurnFailure":
        """Name the provider's error when the converter wrapped it in one of its own.

        A rate limit keeps its own name, because the provider's error for it is often
        a generic HTTP error.
        """
        if isinstance(error, RateLimitException):
            return cls(error_type=type(error).__name__)
        return cls(error_type=type(error.__cause__ or error).__name__)
