"""Functions of the host that serialized forms reference by name, and the names of functions."""

from collections.abc import Mapping
from dataclasses import KW_ONLY, dataclass, field, replace
from typing import Self

from pydantic import GetCoreSchemaHandler, ValidationInfo
from pydantic_core import CoreSchema, core_schema

from .errors import Unbound

__all__ = ["HostFunction", "get_name"]


def get_name(obj: object) -> str:
    """The name of an object, its `name` or `__name__` or else the name of its class, a string as it is, and empty for None.

    Examples:
        >>> import functools
        >>> get_name(len), get_name(functools.partial(len)), get_name(None)
        ('len', 'partial', '')
        >>> get_name(HostFunction("judge"))
        'judge'
    """
    if obj is None:
        return ""

    if isinstance(obj, str):
        return obj

    for attribute in ("name", "__name__"):
        name = getattr(obj, attribute, None)

        if isinstance(name, str):
            return name

    return type(obj).__name__


@dataclass(slots=True, frozen=True)
class HostFunction[F]:
    """A function of the host that serialized forms reference by its name only.

    Validating a name binds the function of the same name from the mapping that the pydantic validation context
    holds under the class, such as `{Embedder: embedders}`.
    With such a mapping, every name of the class has to be bound, otherwise validation raises `Unbound`.
    Subclasses add how the function is called.

    Args:
        name: Name of the function, the key of its mapping.
        func: The bound function, None until the host binds it.

    Examples:
        >>> from pydantic import TypeAdapter
        >>> adapter = TypeAdapter(HostFunction)
        >>> adapter.validate_python("f", context={HostFunction: {"f": print}}).func is print
        True
        >>> adapter.validate_python("g", context={HostFunction: {}})
        Traceback (most recent call last):
        Unbound: HostFunction 'g' is not bound to a function
    """

    name: str
    _: KW_ONLY
    func: F | None = field(default=None, compare=False)

    def bound(self) -> F:
        """The bound function.

        Raises:
            Unbound: If no function is bound to the name.
        """
        if self.func is None:
            raise Unbound(
                f"{type(self).__name__} {self.name!r} is not bound to a function"
            )

        return self.func

    @classmethod
    def __get_pydantic_core_schema__(
        cls, source: object, handler: GetCoreSchemaHandler
    ) -> CoreSchema:
        def bind(value: Self | str, info: ValidationInfo) -> Self:
            ref = cls(value) if isinstance(value, str) else value
            funcs: Mapping[str, F] | None = (info.context or {}).get(cls)

            if funcs is None or ref.func is not None:
                return ref

            bound = replace(ref, func=funcs.get(ref.name))
            _ = bound.bound()

            return bound

        name = core_schema.str_schema(min_length=1)

        return core_schema.json_or_python_schema(
            json_schema=core_schema.with_info_after_validator_function(bind, name),
            python_schema=core_schema.with_info_after_validator_function(
                bind,
                core_schema.union_schema([core_schema.is_instance_schema(cls), name]),
            ),
            serialization=core_schema.plain_serializer_function_ser_schema(
                lambda ref: ref.name
            ),
            ref=cls.__name__,
        )
