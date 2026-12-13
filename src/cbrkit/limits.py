"""Bounds of what a request to a system may cost and change, and of the case base it loads."""

from typing import Annotated

from pydantic import Field

from .errors import Refused
from .schema import Model

__all__ = ["Limits"]


def _stricter(own: int | None, cap: int | None) -> int | None:
    """The smaller of two bounds, where None is unbounded."""
    if own is None or cap is None:
        return cap if own is None else own

    return min(own, cap)


class Limits(Model):
    """Bounds of what a request to a `cbrkit.system.System` may cost and change, and of the case base it loads.

    A host holds the bounds of a specification it does not trust to its own with `capped`.

    Args:
        max_limit: Largest number of cases or solutions a request may ask for.
        max_node_pairs: Largest number of pairs of query and case nodes that a retrieval of a graph compares,
            summed over the stored cases, unbounded if None,
            two million by default, which bounds the work a graph query of a client causes on a host.
        dry_run: Plan the changes of retain and maintenance runs without changing the case base,
            which no request can override.
        max_bytes: Largest size of the files of a case base that `cbrkit.system.load` loads, unbounded if None,
            checked before decoding with `cbrkit.io.decoded_size` and again for the resulting table.
            The unpacked size of an xlsx file does not bound peak decoder memory.
        max_cases: Largest number of cases that `cbrkit.system.load` loads, unbounded if None.
        max_maintained: Largest number of cases that a maintenance run compares pairwise, unbounded if None.
    """

    max_limit: Annotated[int, Field(ge=1)] = 100
    max_node_pairs: Annotated[int, Field(ge=1)] | None = 2_000_000
    dry_run: bool = False
    max_bytes: Annotated[int, Field(ge=1)] | None = None
    max_cases: Annotated[int, Field(ge=1)] | None = None
    max_maintained: Annotated[int, Field(ge=1)] | None = None

    def capped(self, cap: Limits) -> Limits:
        """The limits that hold both these and those of a cap, whichever is stricter.

        Examples:
            >>> Limits(max_limit=100, max_cases=10).capped(Limits(max_limit=50, dry_run=True))
            Limits(max_limit=50, max_node_pairs=2000000, dry_run=True, max_bytes=None, max_cases=10, max_maintained=None)
        """
        return Limits(
            max_limit=min(self.max_limit, cap.max_limit),
            dry_run=self.dry_run or cap.dry_run,
            max_node_pairs=_stricter(self.max_node_pairs, cap.max_node_pairs),
            max_bytes=_stricter(self.max_bytes, cap.max_bytes),
            max_cases=_stricter(self.max_cases, cap.max_cases),
            max_maintained=_stricter(self.max_maintained, cap.max_maintained),
        )

    def check_bytes(self, size: float) -> None:
        """Refuses a case base of more bytes than `max_bytes`, as decoded.

        Raises:
            cbrkit.errors.Refused: If the size exceeds the bound.

        Examples:
            >>> Limits(max_bytes=10).check_bytes(11)
            Traceback (most recent call last):
            cbrkit.errors.Refused: The case base is larger than 10 bytes once decoded
        """
        if self.max_bytes is not None and size > self.max_bytes:
            raise Refused(
                f"The case base is larger than {self.max_bytes} bytes once decoded"
            )

    def check_cases(self, count: int) -> None:
        """Refuses a case base of more cases than `max_cases`.

        Raises:
            cbrkit.errors.Refused: If the number exceeds the bound.

        Examples:
            >>> Limits(max_cases=2).check_cases(3)
            Traceback (most recent call last):
            cbrkit.errors.Refused: The case base holds more than 2 cases
        """
        if self.max_cases is not None and count > self.max_cases:
            raise Refused(f"The case base holds more than {self.max_cases} cases")
