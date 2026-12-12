import math
from abc import ABC
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Annotated, Any, override

import numpy as np
import numpy.typing as npt
import scipy
from pydantic import Field

from ..schema import serializable
from ..typing import ColumnSimFunc, JsonEntry, NumpyArray

type Number = float | int
type Numbers = npt.NDArray[np.number]

__all__ = ["Exponential", "Linear", "LinearInterval", "Sigmoid", "Threshold"]


def _array(values: Sequence[Number]) -> Numbers:
    """The numbers as an array, where `bool` counts as `int` and big integers stay exact.

    Raises:
        TypeError: If a value is not a number, such as a string, a `Decimal` or None, like the scalar measures.
    """
    array = np.asarray(values)
    kind = array.dtype.kind

    if kind == "b":
        return array.astype(np.int64)

    if kind in "iuf" or (
        kind == "O" and all(isinstance(value, int | float) for value in values)
    ):
        return array

    raise TypeError(f"Expected numbers, got {array.dtype}")


def _arrays(
    cases: Sequence[Number], queries: Sequence[Number]
) -> tuple[Numbers, Numbers]:
    x, y = _array(cases), _array(queries)

    # A mixed column may already have rounded a large integer to the boundary.
    if any(
        np.any(column >= 2**53) or np.any(column <= -(2**53)) for column in (x, y)
    ):
        return np.asarray(cases, dtype=object), np.asarray(queries, dtype=object)

    return x, y


def _distance(x: Numbers, y: Numbers) -> NumpyArray:
    """The absolute differences, computed exactly for integers."""
    if "O" in (x.dtype.kind, y.dtype.kind):
        return np.abs(x - y).astype(np.float64)

    # The remaining integers are exactly representable and cannot overflow here.
    delta = np.subtract(x, y, dtype=np.float64)

    return np.abs(delta, out=delta)


def _distances(cases: Sequence[Number], queries: Sequence[Number]) -> NumpyArray:
    return _distance(*_arrays(cases, queries))


class _Numeric(ColumnSimFunc[Number], ABC):
    """The base of the numeric measures, which tell the range of the numbers they were observed on."""

    __slots__ = ()

    def observe(self, values: Iterable[Any], /) -> dict[str, JsonEntry] | None:
        """The smallest and largest of the observed numbers as examples."""
        numbers = [value for value in values if value is not None]

        if numbers and all(
            isinstance(value, int | float) and not isinstance(value, bool)
            for value in numbers
        ):
            return {"type": "number", "examples": [min(numbers), max(numbers)]}

        return None


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class LinearInterval(_Numeric):
    """Linear similarity function based on the distance between two values within a range.

    Args:
        lower: Lower bound of the interval. Should be the minimal value of the entire case base.
        upper: Upper bound of the interval. Should be the maximal value of the entire case base.

    Examples:
        >>> sim = LinearInterval(lower=1950, upper=2000)
        >>> sim(1950, 1975)
        0.5
    """

    lower: float
    upper: float

    def __post_init__(self) -> None:
        if self.upper < self.lower:
            raise ValueError("upper must not be smaller than lower")

    @override
    def __call__(self, case: Number, query: Number) -> float:
        if (
            case < self.lower
            or case > self.upper
            or query < self.lower
            or query > self.upper
        ):
            return 0.0

        if self.upper == self.lower:
            return 1.0

        return 1.0 - abs(case - query) / (self.upper - self.lower)

    @override
    def columns(self, cases: Sequence[Number], queries: Sequence[Number]) -> NumpyArray:
        x, y = _arrays(cases, queries)
        inside = (
            (x >= self.lower)
            & (x <= self.upper)
            & (y >= self.lower)
            & (y <= self.upper)
        ).astype(np.bool_)

        if self.upper == self.lower:
            return inside.astype(np.float64)

        return np.where(inside, 1.0 - _distance(x, y) / (self.upper - self.lower), 0.0)


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class Linear(_Numeric):
    """Linear similarity function based on the distance between two values.

    Args:
        max_distance: Distance at which the similarity reaches 0.0.
        min_distance: Distance up to which the similarity is 1.0.

    ![linear](/assets/numeric/linear.png)

    Examples:
        >>> sim = Linear(max_distance=100)
        >>> sim(50, 60)
        0.9
    """

    max_distance: Annotated[float, Field(gt=0)]
    min_distance: Annotated[float, Field(ge=0)] = 0.0

    def __post_init__(self) -> None:
        if self.max_distance < self.min_distance:
            raise ValueError("max_distance must not be smaller than min_distance")

    @override
    def __call__(self, case: Number, query: Number) -> float:
        dist = abs(case - query)

        if dist <= self.min_distance:
            return 1.0

        if dist >= self.max_distance:
            return 0.0

        return (self.max_distance - dist) / (self.max_distance - self.min_distance)

    @override
    def columns(self, cases: Sequence[Number], queries: Sequence[Number]) -> NumpyArray:
        dist = _distances(cases, queries)

        if self.max_distance == self.min_distance:
            return (dist <= self.min_distance).astype(np.float64)

        return np.clip(
            (self.max_distance - dist) / (self.max_distance - self.min_distance),
            0.0,
            1.0,
        )


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class Threshold(_Numeric):
    """Threshold similarity function.

    Args:
        value: If the absolute difference between the two values is less than or equal to this value, the similarity is 1.0, otherwise it is 0.0

    ![threshold](/assets/numeric/threshold.png)

    Examples:
        >>> sim = Threshold(value=10)
        >>> sim(50, 60)
        1.0
        >>> sim(50, 61)
        0.0
    """

    value: Annotated[float, Field(ge=0)]

    @override
    def __call__(self, case: Number, query: Number) -> float:
        return 1.0 if abs(case - query) <= self.value else 0.0

    @override
    def columns(self, cases: Sequence[Number], queries: Sequence[Number]) -> NumpyArray:
        return (_distances(cases, queries) <= self.value).astype(np.float64)


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class Exponential(_Numeric):
    """Exponential similarity function.

    Args:
        alpha: Controls the growth of the exponential function for the similarity. The larger alpha is, the faster the similarity decreases.

    ![exponential](/assets/numeric/exponential.png)

    Examples:
        >>> sim = Exponential(alpha=0.1)
        >>> sim(50, 60)
        0.36787944117144233
    """

    alpha: Annotated[float, Field(ge=0)] = 1.0

    @override
    def __call__(self, case: Number, query: Number) -> float:
        return math.exp(-self.alpha * abs(case - query))

    @override
    def columns(self, cases: Sequence[Number], queries: Sequence[Number]) -> NumpyArray:
        return np.exp(-self.alpha * _distances(cases, queries))


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class Sigmoid(_Numeric):
    """Sigmoid similarity function.

    Args:
        alpha: Specifies the steepness of the similarity decrease. The smaller alpha, the steeper is the decrease.
        theta: Specifies the point at which the similarity value is 0.5.

    ![sigmoid](/assets/numeric/sigmoid.png)

    Examples:
        >>> sim = Sigmoid(alpha=1, theta=10)
        >>> sim(50, 60)
        0.5
        >>> sim(50, 58)
        0.8807970779778823
    """

    alpha: Annotated[float, Field(gt=0)] = 1.0
    theta: Annotated[float, Field(ge=0)] = 1.0

    @override
    def __call__(self, case: Number, query: Number) -> float:
        return float(
            scipy.special.expit(
                np.float64((self.theta - abs(case - query)) / self.alpha)
            )
        )

    @override
    def columns(self, cases: Sequence[Number], queries: Sequence[Number]) -> NumpyArray:
        return scipy.special.expit(
            (self.theta - _distances(cases, queries)) / self.alpha
        )
