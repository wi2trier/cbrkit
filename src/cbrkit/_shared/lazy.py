"""Hints at the extras that install optional dependencies, and lazy exports of the names that need them."""

import sys
from collections.abc import Callable, Collection, Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from importlib import import_module
from importlib.util import find_spec
from typing import Any

from .errors import MissingExtra

__all__ = ["Extras", "installed"]


@dataclass(slots=True, frozen=True, kw_only=True, eq=False)
class Extras:
    """The extras of a package, which name the optional dependencies to install.

    Args:
        package: Import name of the package, which is also the name it is installed by.
        mapping: Top-level import name of an optional dependency mapped to the extra that installs it.

    Examples:
        >>> extras = Extras(package="pkg", mapping={"missing_module": "extra"})
        >>> with extras.hint("pkg.feature"):
        ...     import missing_module
        Traceback (most recent call last):
        MissingExtra: pkg.feature requires 'missing_module', install it with `pip install 'pkg[extra]'`
    """

    package: str
    mapping: Mapping[str, str]

    @contextmanager
    def hint(self, feature: str, extra: str | None = None) -> Generator[None]:
        """Name the extra to install when an optional dependency is missing.

        Args:
            feature: The name that needs the dependency.
            extra: The extra that installs it, looked up by the import name of the dependency if None.
        """
        try:
            yield
        except MissingExtra:
            raise
        except ModuleNotFoundError as e:
            root = (e.name or "").partition(".")[0]

            if (
                root == self.package
                or (extra := extra or self.mapping.get(root)) is None
            ):
                raise

            raise self._missing(feature, root, extra, e.name) from e

    def require(self, feature: str, extra: str) -> None:
        """Checks that the dependencies of an extra are installed, without importing them.

        Args:
            feature: The name that needs the extra.
            extra: The extra.

        Raises:
            MissingExtra: If a dependency of the extra is missing.
        """
        for root, name in self.mapping.items():
            if name == extra and not installed(root):
                raise self._missing(feature, root, extra, root)

    def _missing(
        self, feature: str, root: str, extra: str, name: str | None
    ) -> MissingExtra:
        return MissingExtra(
            f"{feature} requires {root!r}, install it with `pip install '{self.package}[{extra}]'`",
            name=name,
        )

    def lazy(
        self,
        module_name: str,
        exports: Mapping[str, str] | None = None,
        *,
        submodules: Collection[str] = (),
    ) -> Callable[[str], Any]:
        """The PEP 562 `__getattr__` of a module that imports each of its exports on first access.

        So importing the package never loads an optional dependency,
        and a missing extra surfaces on attribute access as an `AttributeError` that names it, caused by a `MissingExtra`.
        A `from module import name` turns that into a plain `ImportError` without the hint,
        since the import statement discards the message of the `AttributeError`.
        Exported symbols and submodules must have distinct names.

        Args:
            module_name: `__name__` of the calling module.
            exports: The name of each export mapped to the module that defines it, relative to the calling module.
            submodules: Public module names, or __all__ when the other names are already bound.
        """
        module = sys.modules[module_name]
        symbols = exports or {}
        modules = set(submodules).difference(vars(module), symbols)

        def __dir__() -> list[str]:
            return sorted(vars(module).keys() | symbols.keys() | modules)

        module.__dir__ = __dir__

        def __getattr__(name: str) -> Any:
            if name not in symbols and name not in modules:
                raise AttributeError(
                    f"module {module_name!r} has no attribute {name!r}",
                    name=name,
                    obj=module,
                )

            try:
                with self.hint(f"{module_name}.{name}"):
                    if name in modules:
                        return import_module(f".{name}", module_name)

                    value = getattr(
                        import_module(symbols[name], module.__package__), name
                    )
            except MissingExtra as e:
                raise AttributeError(str(e), name=name, obj=module) from e

            setattr(module, name, value)

            return value

        return __getattr__


@lru_cache(maxsize=64)
def installed(root: str) -> bool:
    """Whether a top-level module can be imported."""
    return find_spec(root) is not None
