import re
from dataclasses import dataclass, field
from typing import Annotated, override

from pydantic import Field

from ..schema import Derived, derive, serializable
from ..typing import PairFunc

__all__ = [
    "RegexAdaptation",
]


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class RegexAdaptation(PairFunc[str, str]):
    r"""Replace parts of a string using regular expressions.

    The case pattern is only replaced if the query pattern matches the query.

    Args:
        case_pattern: Regular expression pattern to match against the case.
        query_pattern: Regular expression pattern to match against the query.
        replacement: Replacement of the case matches, which may refer to their groups like `re.sub`.
        count: Maximum number of replacements to make, all if None.
        pos: Position in the query to start searching.
        endpos: Position in the query to stop searching, the end if None.

    Examples:
        >>> func = RegexAdaptation(case_pattern="25", query_pattern="30", replacement="NUMBER")
        >>> func("Alice is 25 years old.", "Peter is 30 years old.")
        'Alice is NUMBER years old.'
        >>> RegexAdaptation(case_pattern=r"(\w+) is", query_pattern="Peter", replacement=r"\1 was")("Alice is 25.", "Peter")
        'Alice was 25.'
    """

    case_pattern: str
    query_pattern: str
    replacement: str
    count: Annotated[int, Field(ge=1)] | None = None
    pos: int = 0
    endpos: int | None = None
    _case: Derived[re.Pattern[str]] = field(init=False, repr=False, compare=False)
    _query: Derived[re.Pattern[str]] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        try:
            derive(
                self,
                _case=re.compile(self.case_pattern),
                _query=re.compile(self.query_pattern),
            )
        except re.error as error:
            raise ValueError(f"Invalid regular expression: {error}") from error

    @override
    def __call__(self, case: str, query: str) -> str:
        endpos = len(query) if self.endpos is None else self.endpos

        if self._query.search(query, self.pos, endpos) is None:
            return case

        # `re.sub` replaces all for a count of 0.
        return self._case.sub(self.replacement, case, count=self.count or 0)
