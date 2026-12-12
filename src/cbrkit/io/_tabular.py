"""Tabular files: the rows of a csv, xlsx, or parquet file as cases, and csv writes that keep untouched records verbatim."""

import csv
import datetime
import io
from collections.abc import Collection, Iterator, Mapping, Sequence
from typing import Any, override

import polars as pl

from .._util import sorted_keys
from ..errors import Refused
from ._keyed import check_positions, unique_keys
from ._keyed import record as case_record
from ._plain import dump_json, mapping

__all__ = [
    "Polars",
    "dump_csv",
    "parse_csv",
    "patch_records",
]


class Polars(Mapping[Any, dict[str, Any]]):
    """A polars data frame as a mapping of its rows, the cases of a tabular file.

    Args:
        df: The data frame whose rows are the cases.
        key_column: Column whose values key the rows, positions if None.

    Examples:
        >>> cases = Polars(pl.DataFrame({"id": ["a", "b"], "price": [1, 2]}), key_column="id")
        >>> cases["b"]
        {'id': 'b', 'price': 2}
    """

    __slots__ = ("_index", "df", "key_column")

    def __init__(self, df: pl.DataFrame, *, key_column: str | None = None) -> None:
        self.df = df
        self.key_column = key_column
        self._index: dict[Any, int] | None = None

        if key_column is not None:
            try:
                self._index = unique_keys(df[key_column])
            except pl.exceptions.ColumnNotFoundError as exc:
                raise Refused(f"A record has no usable key {key_column!r}") from exc

    @override
    def __repr__(self) -> str:
        return f"Polars({self.df.shape[0]} rows, key_column={self.key_column!r})"

    def __getitem__(self, key: Any) -> dict[str, Any]:
        if self._index is not None:
            return self.df.row(self._index[key], named=True)

        if isinstance(key, int) and 0 <= key < self.df.height:
            return self.df.row(key, named=True)

        raise KeyError(key)

    def __iter__(self) -> Iterator[Any]:
        return iter(range(self.df.height) if self._index is None else self._index)

    def __len__(self) -> int:
        return self.df.height


def _csv_columns(lines: Iterator[str]) -> list[str]:
    """The first nonempty row, before Polars can rename duplicate columns."""
    try:
        columns = next((row for row in csv.reader(lines) if row), [])
    except csv.Error as exc:
        raise Refused(f"Invalid CSV header: {exc}") from exc

    if len(set(columns)) != len(columns):
        raise Refused("Duplicate CSV column names")

    return columns


def parse_csv(
    data: bytes, rows: int | None = None, as_text: str | None = None
) -> pl.DataFrame:
    r"""The rows of a CSV file, typed, but an integer column whose numbers would not write back its text stays text.

    The `as_text` column is not typed but read as text, such as the key column of string keys.

    An empty file, which `dump_csv` writes for no rows, has no rows.
    A value of another type than the first rows have is typed by all rows.

    Examples:
        >>> parse_csv(b"zip,price\n007,20.50\n").row(0)
        ('007', 20.5)
        >>> parse_csv(b"\n").height
        0
        >>> parse_csv(b"id\n123\n", as_text="id").row(0)
        ('123',)
    """
    if not data.strip():
        return pl.DataFrame()

    with io.TextIOWrapper(io.BytesIO(data), encoding="utf-8-sig", newline="") as stream:
        _csv_columns(stream)

    overrides = None if as_text is None else {as_text: pl.String}

    try:
        typed = pl.read_csv(
            data, try_parse_dates=True, n_rows=rows, schema_overrides=overrides
        )
    except pl.exceptions.ComputeError:
        # Types are inferred from the first rows, the cheap case, so a later value of another type needs all of them.
        typed = pl.read_csv(
            data,
            try_parse_dates=True,
            n_rows=rows,
            schema_overrides=overrides,
            infer_schema_length=None,
        )
    integers = [name for name, dtype in typed.schema.items() if dtype.is_integer()]

    if not integers:
        return typed

    text = pl.read_csv(data, columns=integers, infer_schema=False, n_rows=rows)

    return typed.with_columns(
        text[name]
        for name in integers
        if not typed[name].cast(pl.String).eq_missing(text[name]).all()
    )


def _cell(value: Any) -> Any:
    """A value as a CSV cell that `parse_csv` reads back as it."""
    if isinstance(value, bool):
        return str(value).lower()

    if isinstance(value, (datetime.date, datetime.time)):
        return value.isoformat()

    return value


def dump_csv(rows: Sequence[Mapping[str, Any]]) -> bytes:
    r"""Writes records as CSV, each value as it is, so a new row neither retypes nor fails the column of an old one.

    Values are not escaped, so a spreadsheet application may evaluate those that look like formulas.

    Examples:
        >>> dump_csv([{"id": "007", "price": 15000}, {"id": "008", "price": 1.5, "on": True}])
        b'id,price,on\n007,15000,\n008,1.5,true\n'
    """
    records = [mapping(row) for row in rows]
    buffer = io.StringIO()
    writer = csv.DictWriter(
        buffer,
        list(dict.fromkeys(k for row in records for k in row)),
        lineterminator="\n",
    )
    writer.writeheader()
    writer.writerows({k: _cell(v) for k, v in row.items()} for row in records)

    return buffer.getvalue().encode()


def _csv_line(cells: Sequence[Any], ending: str) -> str:
    """One CSV record of the cells, each written as `_cell` does."""
    buffer = io.StringIO()
    csv.writer(buffer, lineterminator=ending).writerow(_cell(cell) for cell in cells)

    return buffer.getvalue()


def _csv_spans(lines: Sequence[str]) -> list[str]:
    """The verbatim text of every record of CSV lines, a quoted line break kept within its record, blank lines left out."""
    reader = csv.reader(lines)
    spans: list[str] = []
    start = 0

    for row in reader:
        end = reader.line_num

        if row:
            spans.append("".join(lines[start:end]))

        start = end

    return spans


def patch_records[K, V](
    name: str,
    original: bytes,
    stored: Sequence[K],
    cases: Mapping[K, V],
    changed: Collection[K],
    key_column: str | None = None,
) -> bytes | None:
    r"""The content of a CSV or JSON Lines file with only the changed records written anew, the others kept verbatim.

    The records of the file are the stored cases in file order, as reading it gives them,
    so a record of a case that is neither changed nor removed keeps its text, such as `1.50`,
    while removed cases leave the file and new ones follow the kept ones.
    New CSV columns are appended to the header and left empty in the kept records.

    Args:
        name: The format of the file, `csv` or `jsonl`, see `cbrkit.io.Source.patchable`.
        original: The current content of the file.
        stored: The keys of the cases the file holds, in file order.
        cases: Every case the file holds afterwards by its key.
        changed: The keys of the replaced and added cases.
        key_column: Column or field keying the records, positions if None.

    Returns:
        The new content, None for a file whose records are not the stored ones,
        which then has to be written whole.

    Raises:
        cbrkit.errors.Refused: If cases keyed by position miss a position.

    Examples:
        >>> patch_records("csv", b"id,price\n1,1.50\n2,2.00\n", [0, 1], {0: {"id": 1, "price": 1.5}, 1: {"id": 2, "price": 3.0}}, [1])
        b'id,price\n1,1.50\n2,3.0\n'
        >>> patch_records("jsonl", b'{"a": 1.50}\n', [0], {0: {"a": 1.5}, 1: {"a": 2}}, [1])
        b'{"a": 1.50}\n{"a":2}\n'
    """
    try:
        text = original.decode()
    except UnicodeDecodeError:
        return None

    # Readers drop a byte order mark, so it must not become part of the first header or record.
    bom = "\ufeff" if text.startswith("\ufeff") else ""
    lines = list(io.StringIO(text.removeprefix(bom), newline=""))
    ending = "\r\n" if lines and lines[0].endswith("\r\n") else "\n"
    spans = (
        _csv_spans(lines) if name == "csv" else [line for line in lines if line.strip()]
    )
    header = spans.pop(0) if name == "csv" and spans else None

    if len(spans) != len(stored):
        return None

    kept = {
        key: span for key, span in zip(stored, spans, strict=True) if key not in changed
    }
    known = set(stored)
    order = [key for key in stored if key in cases] + sorted_keys(
        key for key in cases if key not in known
    )

    if key_column is None:
        check_positions(order)

    def record(key: K) -> V | dict[str, Any]:
        return case_record(cases, key, key_column)

    def fields(key: K) -> Mapping[str, Any]:
        return mapping(record(key))

    def terminated(span: str) -> str:
        return span if span.endswith(("\n", "\r")) else span + ending

    if name == "jsonl":
        return "".join(
            [
                bom,
                *(
                    terminated(kept[key])
                    if key in kept
                    else dump_json(record(key)).decode() + ending
                    for key in order
                ),
            ]
        ).encode()

    columns = _csv_columns(io.StringIO(header or "", newline=""))
    added = list(
        dict.fromkeys(
            column
            for key in order
            if key not in kept
            for column in fields(key)
            if column not in columns
        )
    )

    def extended(span: str, suffix: str) -> str:
        if not added:
            return terminated(span)

        return span.rstrip("\r\n") + suffix

    padding = "," * len(added) + ending
    rows = [
        extended(kept[key], padding)
        if key in kept
        else _csv_line(
            [fields(key).get(column) for column in [*columns, *added]], ending
        )
        for key in order
    ]
    head = _csv_line(added, ending)

    if header is not None:
        head = extended(header, "," + head)

    return (bom + head + "".join(rows)).encode()
