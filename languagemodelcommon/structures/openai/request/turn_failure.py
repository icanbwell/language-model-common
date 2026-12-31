from dataclasses import dataclass
from enum import StrEnum


class TurnFailureCategory(StrEnum):
    """What kind of failure ended a turn, in terms that do not depend on the vendor.

    More categories will be added. A reader must accept a value it does not know.
    """

    TIMEOUT = "timeout"
    RATE_LIMIT = "rate_limit"
    INPUT_TOO_LONG = "input_too_long"
    CREDENTIALS = "credentials"
    # No category fits yet. The converter logs the exception class name for these.
    UNKNOWN = "unknown"


@dataclass(frozen=True, kw_only=True)
class TurnFailure:
    """Why a turn ended with an error message in place of a finished answer."""

    category: TurnFailureCategory
