"""The file formats of case bases and the reading and writing of their documents."""

import contextlib
import io
import tomllib
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any, Literal
from xml.etree import ElementTree

import polars as pl
import yaml
from pydantic import JsonValue

from .._lazy import EXTRAS
from .._shared.bounded import BoundedLoader, TreeDumper, zip_size
from ..errors import Refused
from ..limits import Limits
from ..typing import Casebase
from ._keyed import keyed, records
from ._plain import dump_json, load_json, mapping, plain
from ._tabular import Polars, dump_csv, parse_csv

__all__ = [
    "FORMATS",
    "Document",
    "FormatName",
    "by_suffix",
    "decoded_size",
    "document_cases",
    "dump_cases",
    "malformed",
    "parse_cases",
    "serialize_document",
]


type Document = JsonValue | Mapping[Any, Any] | list[Any] | pl.DataFrame


def _jsonl(
    data: bytes, rows: int | None = None, as_text: str | None = None
) -> list[JsonValue]:
    """The records of a JSONL file, of which at most `rows` are read, whose values are typed already."""
    lines = (line for line in io.BytesIO(data) if line.strip())

    return [load_json(line) for line in islice(lines, rows)]


def _yaml(data: bytes) -> dict[Any, Any] | list[Any]:
    """The documents of a YAML file, merged into one mapping or list, whose aliases may not expand it far beyond its text."""
    documents = [
        doc for doc in yaml.load_all(data, Loader=BoundedLoader) if doc is not None
    ]

    for doc in documents:
        if not isinstance(doc, Mapping | list):
            raise Refused(
                f"A YAML document is a mapping or a list, not {type(doc).__name__}"
            )

    if all(isinstance(doc, list) for doc in documents):
        return [item for doc in documents for item in doc]

    merged: dict[Any, Any] = {}

    for doc in documents:
        if not isinstance(doc, Mapping):
            raise Refused("YAML documents mix mappings and lists")

        if duplicates := merged.keys() & doc.keys():
            raise Refused(f"Duplicate keys across YAML documents: {duplicates}")

        merged |= doc

    return merged


class _YamlDumper(TreeDumper):
    """A YAML dumper that writes the types that `plain` converts, without aliases."""


_YamlDumper.add_multi_representer(
    object, lambda dumper, data: dumper.represent_data(plain(data))
)


def _yaml_dump(document: Any) -> bytes:
    """The YAML file of a document, keeping the order of its keys."""
    stream = io.BytesIO()
    yaml.dump(document, stream, Dumper=_YamlDumper, encoding="utf-8", sort_keys=False)

    return stream.getvalue()


def _toml(data: bytes) -> dict[str, Any] | list[Any]:
    r"""The tables of a TOML file as a mapping of cases, or the records of its only array.

    Examples:
        >>> _toml(b'[golf]\nprice = 20000')
        {'golf': {'price': 20000}}
        >>> _toml(b'[[cars]]\nname = "Golf"\n[[cars]]\nname = "Polo"')
        [{'name': 'Golf'}, {'name': 'Polo'}]
    """
    document = tomllib.loads(data.decode())

    match list(document.values()):
        case [list() as records]:
            return records
        case _:
            return document


def _scalar(text: str) -> str | int | float | bool:
    """A JSON number or boolean as such, any other text as it is."""
    with contextlib.suppress(ValueError):
        if isinstance(value := load_json(text), bool | int | float):
            return value

    return text


def _element(element: ElementTree.Element) -> JsonValue:
    """An element as its attributes and children by tag, repeated tags as lists, a leaf as its text."""
    children: dict[str, list[JsonValue]] = {}

    for child in element:
        children.setdefault(child.tag, []).append(_element(child))

    fields: dict[str, JsonValue] = {
        key: _scalar(value) for key, value in element.attrib.items()
    }

    for tag, values in children.items():
        fields[tag] = values[0] if len(values) == 1 else values

    if fields:
        return fields

    return _scalar(text) if (text := (element.text or "").strip()) else None


class _Builder(ElementTree.TreeBuilder):
    """A tree builder that refuses a DTD, whose entities could expand a small file beyond its size."""

    def doctype(self, name: str, pubid: str | None, system: str | None) -> None:
        raise ValueError("A document type declaration is refused")


def _xml(data: bytes) -> list[JsonValue]:
    """The children of the root element of an XML file as records.

    Text in elements with attributes or children is left out, and a DTD is refused.

    Examples:
        >>> _xml(b'<cars><car id="a"><price>2.5</price><tag>x</tag><tag>y</tag></car><car/></cars>')
        [{'id': 'a', 'price': 2.5, 'tag': ['x', 'y']}, None]
    """
    parser = ElementTree.XMLParser(target=_Builder())

    return [_element(child) for child in ElementTree.fromstring(data, parser)]


def _parquet(rows: Sequence[Any]) -> bytes:
    """The parquet file of records, whose columns each hold one type, integers promoted to floats."""
    records = [mapping(row) for row in rows]

    for column in dict.fromkeys(k for record in records for k in record):
        kinds = {
            float if type(value) is int else type(value)
            for record in records
            if (value := record.get(column)) is not None
        }

        if len(kinds) > 1:
            names = sorted(kind.__name__ for kind in kinds)
            raise Refused(f"Column {column!r} mixes types: {', '.join(names)}")

    buffer = io.BytesIO()

    try:
        pl.DataFrame(records, infer_schema_length=None).write_parquet(buffer)
    except pl.exceptions.PolarsError as exc:
        raise Refused(f"Cannot write parquet: {exc}") from exc

    return buffer.getvalue()


_CELL_BYTES = 32
"""Bytes that a decoder allocates for a cell, such as calamine for every cell of the rows and columns that the values of a sheet reach."""

_PACKING = 100
"""How many times its size a workbook may unpack to, far more than sheets compress by, while a zip bomb compresses a thousandfold."""


def _xlsx_size(data: bytes) -> int:
    """The bytes that the parts of a workbook declare to unpack to, refusing a zip bomb before it is decoded.

    It does not bound the cells that a decoder allocates for a sparse sheet,
    so a host that decodes untrusted workbooks should do so in a memory-limited worker.
    """
    size = zip_size(data)

    if size > _PACKING * len(data):
        raise Refused(
            f"A workbook that unpacks to more than {_PACKING} times its size is refused as a zip bomb"
        )

    return size


def _parquet_size(data: bytes) -> int:
    """The bytes that the cells of a parquet file take once decoded, from the row count and columns of its footer."""
    frame = pl.scan_parquet(io.BytesIO(data))
    rows = frame.select(pl.len()).collect().item()

    return rows * len(frame.collect_schema()) * _CELL_BYTES


def _xlsx(
    data: bytes, rows: int | None = None, as_text: str | None = None
) -> pl.DataFrame:
    """Reads the first sheet of a workbook with calamine, which allocates every cell of the rows and columns that its values reach.

    The `as_text` column is read as text.

    Only the size that the workbook declares to unpack to is bounded, see `_xlsx_size`,
    so a host that decodes untrusted workbooks should do so in a memory-limited worker.
    """
    with EXTRAS.hint("The xlsx format"):
        from fastexcel import FastExcelError

    try:
        return pl.read_excel(
            data,
            read_options=None if rows is None else {"n_rows": rows},
            schema_overrides=None if as_text is None else {as_text: pl.String},
        )
    except FastExcelError as exc:
        raise ValueError(str(exc)) from exc


def _text(case: Any) -> bytes:
    if not isinstance(case, str):
        raise Refused(f"A txt case is a text, not {type(case).__name__}")

    return case.encode()


def _whole[T](
    parse: Callable[[bytes], T],
) -> Callable[[bytes, int | None, str | None], T]:
    """A parser that cannot stop early, so it reads every row whatever the limit."""
    return lambda data, rows=None, as_text=None: parse(data)


@dataclass(slots=True, frozen=True)
class Format:
    """A file format of case bases.

    Args:
        suffixes: File suffixes of the format, the first one is canonical.
        parse: Reads the document of a file, of which at most the given number of rows if it can stop early,
            and a column that is read as text instead of typed, if the format infers types.
        serialize: Writes a document, None for read-only formats.
        mappings: Whether a document may be a mapping, otherwise it is a list of records.
        decoded: The most bytes that a file of a packed format decodes to, known before it is decoded,
            None for a format that is not packed.
        patchable: Whether a write keeps the untouched records of a file verbatim, see `cbrkit.io._tabular.patch_records`.
        diffable: Whether a person reviews what is written as a text diff, which a binary or lossy format does not offer.
    """

    suffixes: tuple[str, ...]
    parse: Callable[[bytes, int | None, str | None], Document]
    serialize: Callable[[Any], bytes] | None = None
    mappings: bool = False
    decoded: Callable[[bytes], int] | None = None
    patchable: bool = False
    diffable: bool = False

    @property
    def writable(self) -> bool:
        """Whether cases can be written in the format."""
        return self.serialize is not None


type FormatName = Literal[
    "csv", "json", "jsonl", "parquet", "toml", "txt", "xlsx", "xml", "yaml"
]
"""The name of a file format of case bases."""

FORMATS: Mapping[FormatName, Format] = {
    "csv": Format((".csv",), parse_csv, dump_csv, patchable=True, diffable=True),
    "json": Format(
        (".json",),
        _whole(load_json),
        lambda document: dump_json(document, indent=True),
        mappings=True,
        diffable=True,
    ),
    "jsonl": Format(
        (".jsonl", ".ndjson"),
        _jsonl,
        lambda rows: b"".join(dump_json(row) + b"\n" for row in rows),
        patchable=True,
        diffable=True,
    ),
    "parquet": Format(
        (".parquet",),
        lambda data, rows=None, as_text=None: pl.read_parquet(data, n_rows=rows),
        _parquet,
        decoded=_parquet_size,
    ),
    "toml": Format((".toml",), _whole(_toml), mappings=True),
    "txt": Format((".txt",), _whole(bytes.decode), _text),
    "xlsx": Format((".xlsx",), _xlsx, decoded=_xlsx_size),
    "xml": Format((".xml",), _whole(_xml)),
    "yaml": Format(
        (".yaml", ".yml"),
        _whole(_yaml),
        _yaml_dump,
        mappings=True,
    ),
}
"""The formats of case base files by name."""


def by_suffix(path: Path) -> FormatName | None:
    """The name of the format of a file, None if no format has its suffix.

    Examples:
        >>> by_suffix(Path("cases.YML")), by_suffix(Path("cases.md"))
        ('yaml', None)
    """
    suffix = path.suffix.lower()

    return next((name for name, f in FORMATS.items() if suffix in f.suffixes), None)


def _cases(document: Document, key_column: str | None = None) -> Casebase[Any, Any]:
    """The cases of a document: a mapping as it is, and records keyed by `key_column` or by position.

    Raises:
        cbrkit.errors.Refused: If the document is a mapping and a key column is given,
            since only records have one, which keeps the shape of a rewritten document.

    Examples:
        >>> _cases([{"id": "a"}, {"id": "b"}]), _cases({"x": 1})
        ({0: {'id': 'a'}, 1: {'id': 'b'}}, {'x': 1})
    """
    if isinstance(document, pl.DataFrame):
        return Polars(document, key_column=key_column)

    if isinstance(document, Mapping):
        if key_column is not None:
            raise Refused(f"A mapping of cases has no key column {key_column!r}")

        return document

    if isinstance(document, Sequence) and not isinstance(document, str):
        return keyed(document, key_column)

    raise Refused(
        f"A case base holds a mapping or a list, not {type(document).__name__}"
    )


@contextmanager
def malformed(what: str) -> Generator[None]:
    """Raises `Refused` for any error that malformed input makes a parser raise, so callers handle one error type.

    Args:
        what: Names the input in the message, such as a file.

    Examples:
        >>> with malformed("a.json"):
        ...     load_json(b"{")
        Traceback (most recent call last):
        cbrkit.errors.Refused: Malformed a.json: ...
    """
    try:
        yield
    except Refused:
        raise
    except (
        ValueError,
        RecursionError,
        pl.exceptions.PolarsError,
        yaml.YAMLError,
        ElementTree.ParseError,
    ) as exc:
        raise Refused(f"Malformed {what}: {exc}") from exc


def decoded_size(name: str, data: bytes) -> int:
    """The most bytes that the content of a file decodes to as far as known before it is decoded, at least its own size.

    That is what the decoder of a packed format allocates, such as for the cells that the values of an xlsx sheet reach.

    Raises:
        cbrkit.errors.Refused: If the content of a packed format is malformed or a zip bomb.

    Examples:
        >>> decoded_size("cases.json", b"[]")
        2
    """
    format = by_suffix(Path(name))
    decoded = None if format is None else FORMATS[format].decoded

    if decoded is None:
        return len(data)

    with malformed(name):
        return max(len(data), decoded(data))


def _format(name: str) -> FormatName:
    """The name of the format of a file.

    Raises:
        cbrkit.errors.Refused: If no format has the suffix of the file.
    """
    if (format := by_suffix(Path(name))) is None:
        raise Refused(f"Unsupported file type: {Path(name).suffix}")

    return format


def parse_cases(
    name: str,
    data: bytes,
    key_column: str | None = None,
    limits: Limits = Limits(),
    text_keys: bool = False,
) -> Mapping[Any, Any]:
    """Parses the cases of the content of a file in one of the formats.

    Args:
        name: The name of the file, whose suffix tells the format.
        data: The content of the file.
        key_column: Column or field keying the records, positions if None.
        limits: Most cases the file may hold, the formats that can stop early read one more at most,
            and most bytes it may decode to, checked before it is parsed with `decoded_size`,
            and again as decoded for a table, whose cells may repeat a value that it stores once.
        text_keys: Whether the keys are strings, so a table reads its key column as text instead of inferring its type.

    Raises:
        cbrkit.errors.Refused: If no format has the suffix of the file, its content is malformed,
            it holds more cases than `limits` allow, or it decodes to more bytes.
    """
    parse = FORMATS[_format(name)].parse

    if limits.max_bytes is not None:
        limits.check_bytes(decoded_size(name, data))

    with malformed(name):
        document = parse(
            data,
            None if limits.max_cases is None else limits.max_cases + 1,
            key_column if text_keys else None,
        )

    return document_cases(name, document, key_column, limits)


def document_cases(
    name: str,
    document: Document,
    key_column: str | None = None,
    limits: Limits = Limits(),
) -> Mapping[Any, Any]:
    """The cases of a parsed document of a file, see `parse_cases`."""
    with malformed(name):
        if isinstance(document, pl.DataFrame):
            limits.check_bytes(document.estimated_size())

        cases = _cases(
            {name: document} if _format(name) == "txt" else document, key_column
        )

    limits.check_cases(len(cases))

    return cases


def serialize_document(name: FormatName, document: Any) -> bytes:
    """Writes a document in a format.

    Raises:
        cbrkit.errors.Refused: If the format is read-only.
    """
    func = FORMATS[name].serialize

    if func is None:
        raise Refused(f"{name} files are read-only")

    return func(document)


def dump_cases[K, V](
    name: FormatName,
    casebase: Casebase[K, V],
    key_column: str | None = None,
    *,
    as_mapping: bool = False,
) -> bytes:
    r"""Writes a case base in a format, the counterpart of `parse_cases`.

    Records with a `key_column` are written as records in key order with their keys in that field,
    and a mapping keeps its keys even if they are integers.

    Raises:
        cbrkit.errors.Refused: If the format is read-only, or cases keyed by position miss a position.

    Examples:
        >>> dump_cases("jsonl", {0: {"a": 1}, 1: {"a": 2}})
        b'{"a":1}\n{"a":2}\n'
        >>> dump_cases("csv", {"x": {"a": 1}}, key_column="id")
        b'a,id\n1,x\n'
    """
    if (
        key_column is None
        and FORMATS[name].mappings
        and (as_mapping or casebase and all(isinstance(k, str) for k in casebase))
    ):
        return serialize_document(name, dict(casebase))

    return serialize_document(name, records(casebase, key_column))
