"""Heavy resources that a process loads once and shares, such as models, tokenizers, and converters."""

import threading
from collections import OrderedDict
from collections.abc import Callable, Hashable
from dataclasses import dataclass, field
from typing import cast

__all__ = ["Loader"]


@dataclass(slots=True)
class _Flight:
    lock: threading.Lock = field(default_factory=threading.Lock)
    users: int = 0


@dataclass(slots=True, eq=False)
class Loader:
    """A bounded cache of resources, each loaded under a lock of its own.

    Calls with the same factory and arguments share one resource, and only loads of the same resource wait for each other.
    The most recently used resources stay, up to a bound, and `release` drops all of them.
    A load that started before a `release` is returned to its caller but not kept.

    Args:
        maxsize: Resources that stay, the least recently used one dropped for another.

    Examples:
        >>> loader = Loader(maxsize=1)
        >>> loader(list, "ab") is loader(list, "ab")
        True
        >>> loader(list, "cd")
        ['c', 'd']
    """

    maxsize: int = 16
    _lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )
    _flights: dict[Hashable, _Flight] = field(
        default_factory=dict, init=False, repr=False
    )
    _resources: OrderedDict[Hashable, object] = field(
        default_factory=OrderedDict, init=False, repr=False
    )
    _epoch: int = field(default=0, init=False, repr=False)

    def __call__[**P, T](
        self, factory: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs
    ) -> T:
        """The resource `factory` returns for the arguments, called only if none is cached for them.

        Raises:
            TypeError: If an argument is unhashable.
        """
        key = (factory, args, tuple(sorted(kwargs.items())))

        try:
            _ = hash(key)
        except TypeError as error:
            name = getattr(factory, "__qualname__", repr(factory))

            raise TypeError(
                f"The arguments of {name} must be hashable to share what it loads"
            ) from error

        with self._lock:
            flight = self._flights.setdefault(key, _Flight())
            flight.users += 1

        try:
            with flight.lock:
                with self._lock:
                    if key in self._resources:
                        self._resources.move_to_end(key)

                        return cast(T, self._resources[key])

                    epoch = self._epoch

                resource = factory(*args, **kwargs)

                with self._lock:
                    if epoch == self._epoch:
                        self._resources[key] = resource

                        if len(self._resources) > self.maxsize:
                            _ = self._resources.popitem(last=False)

                return resource
        finally:
            with self._lock:
                flight.users -= 1

                if not flight.users:
                    del self._flights[key]

    def release(self) -> None:
        """Drops every cached resource."""
        with self._lock:
            self._epoch += 1
            self._resources.clear()
