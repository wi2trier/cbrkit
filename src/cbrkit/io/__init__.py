"""Importing and exporting case bases as files, folders, and graphs.

A case base is a file or folder, described by its `Source`, which `detect` derives from it.
Files are csv, json, jsonl (or ndjson), parquet, toml, txt, xlsx, xml, and yaml (or yml), recognized by their suffix,
of which toml, xlsx, and xml are read-only, see `Source.writable`,
a txt file is one case, its text, and writable only as a member of a folder,
and graphs are BPMN (with the `bpmn` extra) or cbrkit graph JSON files.
Lists of records are keyed by the values of a key column (`key_column`), which keeps the keys stable across reloads
and rejects duplicates, or by their position if there is no key column.
A format that holds mappings writes a case base with string keys as one mapping.
A csv file is written verbatim without escaping, so a spreadsheet application may evaluate values that look like formulas.
Folders are scanned recursively without companion files and hidden files and folders, see `members`,
and `is_casebase` is the cheap test by suffix and folder contents that hosts offer case bases by.
No key column is ever detected, a host sets it explicitly.
`load` reads a case base and refuses a malformed one or one beyond a limit with `cbrkit.errors.Refused`,
`save` writes it, `render` gives the files that a patch would write, `FileStorage` writes a single file,
and `TypedStorage` validates the cases of a storage.
The companions of a case base are files beside it that belong to it, see `companion` and `subject`.

Modules:
- `_formats`: the file formats (`decoded_size`, `malformed`) and the reading and writing of their documents.
- `_tabular`: `Polars` and the csv files, which a write keeps verbatim where it can.
- `_keyed`: the keys of the records of a file.
- `_plain`: `plain`, `dump_json`, and `mapping`, the plain data that the writers get.
- `_casebase`: `Source`, `detect`, `load`, `save`, `members`, `file_contents`, `is_casebase`, and the companions.
- `_storage`: `render` and `FileStorage`.
- `_typed`: `TypedStorage`.
"""

from ._casebase import (
    COMPANION_SUFFIXES,
    FOLDER_FORMATS,
    FOLDER_SUFFIXES,
    SUFFIXES,
    CasebaseFormat,
    Companion,
    FileGraph,
    FileKey,
    Source,
    companion,
    detect,
    detect_files,
    is_casebase,
    load,
    load_detected,
    load_files,
    load_graph,
    members,
    save,
    subject,
)
from ._formats import FormatName, decoded_size, malformed
from ._storage import FileStorage, render
from ._tabular import Polars
from ._typed import TypedStorage

__all__ = [
    "COMPANION_SUFFIXES",
    "FOLDER_FORMATS",
    "FOLDER_SUFFIXES",
    "SUFFIXES",
    "CasebaseFormat",
    "Companion",
    "FileGraph",
    "FileKey",
    "FileStorage",
    "FormatName",
    "Polars",
    "Source",
    "TypedStorage",
    "companion",
    "decoded_size",
    "detect",
    "detect_files",
    "is_casebase",
    "load",
    "load_detected",
    "load_files",
    "load_graph",
    "malformed",
    "members",
    "render",
    "save",
    "subject",
]
