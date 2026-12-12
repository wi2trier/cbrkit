"""Descriptions of classes and functions from their Google-style docstrings, and the signatures of functions, for JSON Schemas and help texts."""

import inspect
from collections.abc import Callable
from types import FunctionType
from typing import Any

__all__ = [
    "class_docs",
    "describe",
    "parse_docstring",
    "with_signature",
]


def parse_docstring(doc: str) -> tuple[str, dict[str, str]]:
    """Split a Google-style docstring into its description and its argument descriptions.

    The description is the text and the admonitions, such as notes,
    while the other sections, such as returns and examples, are left out.
    Continuation lines of an argument are joined with spaces, and the stars of `*args` and `**kwargs` are stripped.

    Examples:
        >>> description, args = parse_docstring('''Linear similarity.
        ...
        ... Note:
        ...     Symmetric.
        ...
        ... Args:
        ...     max: Distance with a similarity of 0.
        ...     min (float): Distance with a similarity of 1,
        ...         defaults to 0.
        ...     **kwargs: Ignored.
        ...
        ... Examples:
        ...     >>> linear(1)
        ... ''')
        >>> print(description)
        Linear similarity.
        <BLANKLINE>
        Note:
        Symmetric.
        >>> args
        {'max': 'Distance with a similarity of 0.', 'min': 'Distance with a similarity of 1, defaults to 0.', 'kwargs': 'Ignored.'}
    """
    # griffe is imported on first use, since only schema generation needs it
    from griffe import (
        Docstring,
        DocstringSectionAdmonition,
        DocstringSectionParameters,
        DocstringSectionText,
    )

    sections = Docstring(doc).parse("google", warnings=False)
    description = "\n\n".join(
        section.value
        if isinstance(section, DocstringSectionText)
        else f"{section.title or section.value.kind}:\n{section.value.contents}"
        for section in sections
        if isinstance(section, DocstringSectionText | DocstringSectionAdmonition)
    )
    args = {
        param.name.lstrip("*"): " ".join(
            filter(None, map(str.strip, param.description.splitlines()))
        )
        for section in sections
        if isinstance(section, DocstringSectionParameters)
        for param in section.value
    }

    return description, args


def class_docs(cls: type[Any]) -> tuple[str, dict[str, str]]:
    """The description of a class and the descriptions of its arguments from its Google-style docstring.

    Arguments that a base class documents are inherited,
    so the fields of a base class are documented once.

    Examples:
        >>> class Base:
        ...     '''Base.
        ...
        ...     Args:
        ...         a: First.
        ...     '''
        >>> class Child(Base):
        ...     '''Child.
        ...
        ...     Args:
        ...         b: Second.
        ...     '''
        >>> class_docs(Child)
        ('Child.', {'a': 'First.', 'b': 'Second.'})
    """
    args: dict[str, str] = {}

    for base in reversed(cls.__mro__):
        if doc := base.__dict__.get("__doc__"):
            args |= parse_docstring(doc)[1]

    return parse_docstring(inspect.getdoc(cls) or "")[0], args


def describe(schema: dict[str, Any], cls: type[Any]) -> None:
    """Fills the descriptions of a JSON Schema from the Google-style docstrings of a class, see `class_docs`.

    Used as `json_schema_extra` of serializable classes.
    """
    description, args = class_docs(cls)

    if description:
        schema["description"] = description

    for name, prop in schema.get("properties", {}).items():
        if name in args:
            prop["description"] = args[name]


def with_signature[F: Callable[..., object]](
    func: F, signature: inspect.Signature, /
) -> F:
    """Gives a function a signature and its annotations, which frameworks such as pydantic read as the schema of the function.

    The annotations are returned by an annotate function, since `functools.wraps` copies that and not the annotations.

    Raises:
        TypeError: If `func` is no function.

    Examples:
        >>> def call(*args, **kwargs): ...
        >>> text = inspect.Parameter("text", inspect.Parameter.KEYWORD_ONLY, annotation=str)
        >>> call = with_signature(call, inspect.Signature([text], return_annotation=int))
        >>> inspect.signature(call), inspect.get_annotations(call)
        (<Signature (*, text: str) -> int>, {'text': <class 'str'>, 'return': <class 'int'>})
    """
    annotations = {
        name: parameter.annotation
        for name, parameter in signature.parameters.items()
        if parameter.annotation is not inspect.Parameter.empty
    }

    if signature.return_annotation is not inspect.Signature.empty:
        annotations["return"] = signature.return_annotation

    function = func

    if not isinstance(function, FunctionType):
        raise TypeError(f"{func!r} is no function, so it takes no annotations")

    vars(function)["__signature__"] = signature
    function.__annotate__ = lambda _format: annotations

    return func
