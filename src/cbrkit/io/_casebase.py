"""Case base files and folders: their sources, members, companions, loading, and saving."""

from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal, Self, override

from pydantic import JsonValue, model_validator

from .._lazy import EXTRAS
from .._shared.files import atomic_write, sync_directory
from ..errors import Refused
from ..limits import Limits
from ..model import graph
from ..model.graph import Graph, from_dict, from_json, to_dict
from ..schema import Model
from ..typing import Casebase, FilePath
from ._formats import (
    FORMATS,
    Document,
    FormatName,
    by_suffix,
    decoded_size,
    document_cases,
    dump_cases,
    malformed,
    parse_cases,
    serialize_document,
)
from ._plain import load_json

__all__ = [
    "COMPANION_SUFFIXES",
    "FOLDER_FORMATS",
    "FOLDER_SUFFIXES",
    "SUFFIXES",
    "CasebaseFormat",
    "Companion",
    "FileGraph",
    "FileKey",
    "Source",
    "companion",
    "detect",
    "detect_files",
    "file_contents",
    "is_casebase",
    "load",
    "load_detected",
    "load_files",
    "load_graph",
    "members",
    "save",
    "subject",
]


type _JsonGraph = Graph[str, JsonValue, JsonValue, JsonValue]
type FileGraph = _JsonGraph | graph.BpmnGraph
"""A graph read from JSON or a BPMN document."""

type FileKey = int | str
"""A case position, a record key, or a file name within a folder."""

type CasebaseFormat = FormatName | Literal["bpmn"]
"""A file format of case bases or a folder of BPMN files."""


class Source(Model):
    """How the case base is stored.

    A folder holds one case per `json`, `bpmn`, or `txt` file, keyed by its relative path.
    A single `json` file of graphs maps keys to cbrkit graphs,
    and a single `txt` file is one case keyed by its name.

    Args:
        format: File format of the case base.
        folder: Whether the case base is a folder of files.
        graphs: Whether the cases are graphs.
        key_column: Column or field keying the rows of a record file, positions if None.
        key_type: The type of the keys of a single file, which `load` checks, see `keys`.
            It is set for a mapping, which `detect` does, and for a key column of numbers.
    """

    format: CasebaseFormat
    folder: bool = False
    graphs: bool = False
    key_column: str | None = None
    key_type: Literal["int", "str"] | None = None

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.format == "bpmn" and not self.graphs:
            raise ValueError("BPMN case bases consist of graphs")

        if self.folder and self.format not in FOLDER_FORMATS:
            raise ValueError(f"Folders hold {', '.join(FOLDER_FORMATS)} files")

        if self.graphs and self.format not in ("json", "bpmn"):
            raise ValueError("Graphs are stored as json or bpmn files")

        if self.key_column is not None and (self.folder or self.graphs):
            raise ValueError("Only the records of a single file have a key column")

        if self.key_type is not None and (self.folder or self.graphs):
            raise ValueError(
                "Only a single file of records or a mapping has a key type"
            )

        return self

    @property
    def keys(self) -> type[FileKey]:
        """The type of the keys of the cases.

        Folders, graphs, and text files are keyed by names, records without a key column by position,
        and the others by the `key_type` that they declare, `str` if none.

        Examples:
            >>> Source(format="csv").keys, Source(format="csv", key_column="id").keys
            (<class 'int'>, <class 'str'>)
            >>> Source(format="json", key_type="str").keys, Source(format="txt").keys
            (<class 'str'>, <class 'str'>)
        """
        if self.key_type is not None:
            return int if self.key_type == "int" else str

        named = self.folder or self.graphs or self.format == "txt"

        return str if named or self.key_column is not None else int

    @property
    def mapping(self) -> bool:
        """Whether the file stores explicit keys, including integer keys in YAML."""
        return (
            not self.folder
            and self.key_column is None
            and self.format in ("json", "yaml")
            and (self.keys is str or self.format == "yaml" and self.key_type == "int")
        )

    @property
    def writable(self) -> bool:
        """Whether cases can be written, false for BPMN, the formats without a serializer, and a single text file.

        A text file is one case, so only a folder can hold the cases that a change adds.

        Examples:
            >>> Source(format="csv").writable, Source(format="xml").writable
            (True, False)
            >>> Source(format="txt").writable, Source(format="txt", folder=True).writable
            (False, True)
        """
        return (
            self.format != "bpmn"
            and FORMATS[self.format].writable
            and (self.folder or self.format != "txt")
        )

    @property
    def patchable(self) -> bool:
        """Whether a write keeps the untouched records of the file verbatim, see `Format.patchable`."""
        return self.format != "bpmn" and FORMATS[self.format].patchable

    @property
    def diffable(self) -> bool:
        """Whether what is written is a text that a person reviews as a diff, see `Format.diffable`.

        Examples:
            >>> Source(format="csv").diffable, Source(format="parquet").diffable
            (True, False)
        """
        return self.format != "bpmn" and FORMATS[self.format].diffable


type Companion = Literal["sidecar", "cache"]
"""A file beside a case base file or folder that belongs to it, see `companion`.

The sidecar holds its configuration and the cache the embeddings of its cases.
"""

COMPANION_SUFFIXES: Mapping[Companion, str] = {
    "sidecar": ".cbrkit.json",
    "cache": ".cbrkit.sqlite",
}
"""What the name of a case base is suffixed with to name each of its companions."""

FOLDER_FORMATS: tuple[CasebaseFormat, ...] = ("bpmn", "json", "txt")
"""The formats of the files a folder case base holds, in the order `detect` prefers them."""

FOLDER_SUFFIXES = frozenset(f".{format}" for format in FOLDER_FORMATS)
"""Suffixes of the files a folder case base holds, see `members`."""

SUFFIXES = frozenset(
    {".bpmn", *(suffix for format in FORMATS.values() for suffix in format.suffixes)}
)
"""Suffixes of case base files, compared in lower case."""


def _is_graph(data: Any) -> bool:
    """Whether a document has the shape of a serialized graph, a mapping of nodes and optionally of edges."""
    return (
        isinstance(data, Mapping)
        and isinstance(data.get("nodes"), Mapping)
        and isinstance(data.get("edges", {}), Mapping)
    )


def _member(path: Path) -> bool:
    """Whether a relative path names a visible case file of a supported format."""
    return (
        path.suffix.lower() in FOLDER_SUFFIXES
        and all(not part.startswith(".") for part in path.parts)
        and subject(path.name.lower()) is None
    )


def _member_path(key: FileKey) -> Path | None:
    """Read a folder key in the same form as a member returned by `load`."""
    if isinstance(key, str):
        path = Path(key)

        if not path.anchor and path.as_posix() == key and _member(path):
            return path

    return None


def _walk(folder: Path, prune: Callable[[Path], bool] | None = None) -> Iterator[Path]:
    """The files of a folder and its subfolders that may hold cases, lazily and unsorted.

    Companion files, hidden files and folders, whose names start with a dot,
    the subfolders that `prune` holds true for, and files without a suffix of `FOLDER_SUFFIXES` are left out.
    """
    for root, dirs, names in folder.walk():
        dirs[:] = [
            name
            for name in dirs
            if not name.startswith(".") and (prune is None or not prune(root / name))
        ]

        for name in names:
            path = root / name

            if _member(Path(name)) and path.is_file(follow_symlinks=False):
                yield path


def members(
    folder: FilePath,
    *,
    limits: Limits = Limits(),
    prune: Callable[[Path], bool] | None = None,
) -> list[Path]:
    """The files of a folder case base that may hold cases, sorted.

    These are the `.json`, `.bpmn`, and `.txt` files of the folder and its subfolders,
    without companion files and hidden files and folders, whose names start with a dot.
    `load` reads those of the detected format.

    Args:
        folder: The folder case base.
        limits: Most files as `Limits.max_cases`, the walk stops at the first one beyond it.
        prune: Whether to skip a subfolder, decided while walking, so its files are never visited.

    Raises:
        Refused: If the folder holds more files than the limits allow.
    """
    walk = _walk(Path(folder), prune)
    found = list(
        walk if limits.max_cases is None else islice(walk, limits.max_cases + 1)
    )
    limits.check_cases(len(found))

    return sorted(found)


def is_casebase(path: FilePath) -> bool:
    """Whether a file or folder may be a case base, the cheap test that `detect` refines.

    A file qualifies by its suffix, see `SUFFIXES`, and a folder by holding at least one of `members`,
    which the scan stops at.

    Examples:
        >>> is_casebase("data/cars.csv"), is_casebase("data/cars.csv.cbrkit.json"), is_casebase("notes.md")
        (True, False, False)
    """
    path = Path(path)

    if path.is_dir():
        return next(_walk(path), None) is not None

    return subject(path) is None and path.suffix.lower() in SUFFIXES


class _Disk(Mapping[str, bytes]):
    """The files of a case base on disk by their names relative to its folder, read when accessed."""

    __slots__ = ("_cache", "_limits", "_paths", "_size")

    def __init__(self, paths: Mapping[str, Path], limits: Limits) -> None:
        self._paths = paths
        self._limits = limits
        self._cache: dict[str, bytes] = {}
        self._size = 0

    @override
    def __getitem__(self, name: str) -> bytes:
        if name not in self._cache:
            remaining = (
                None
                if self._limits.max_bytes is None
                else self._limits.max_bytes - self._size
            )

            with self._paths[name].open("rb") as file:
                data = file.read() if remaining is None else file.read(remaining + 1)

            self._limits.check_bytes(self._size + len(data))
            self._cache[name] = data
            self._size += len(data)

        return self._cache[name]

    @override
    def __iter__(self) -> Iterator[str]:
        return iter(self._paths)

    @override
    def __len__(self) -> int:
        return len(self._paths)


def _disk(path: Path, limits: Limits) -> _Disk:
    """The files of a case base file or folder, see `members`."""
    if path.is_dir():
        return _Disk(
            {
                member.relative_to(path).as_posix(): member
                for member in members(path, limits=limits)
            },
            limits,
        )

    return _Disk({path.name: path}, limits)


def _has_format(path: Path, format: CasebaseFormat) -> bool:
    return path.suffix.lower() == f".{format}"


def _member_paths(
    files: Iterable[str], format: CasebaseFormat | None = None
) -> list[Path]:
    """The sorted paths of the members of a folder among file names, only those of a format if given."""
    return sorted(
        path
        for name in files
        if (path := _member_path(name)) is not None
        and (format is None or _has_format(path, format))
    )


def detect(
    path: FilePath, limits: Limits = Limits(), key_column: str | None = None
) -> Source:
    """Detects the source descriptor of a case base file or folder.

    Graph JSON is recognized by the `nodes` of its first graph.
    Folders are scanned like by `load`, see `members`,
    and hold the first of `FOLDER_FORMATS` that they have files of.

    Args:
        path: The case base file or folder.
        limits: Most files of a folder and most bytes of the file that is read to detect the source.
        key_column: The column or field that keys the records of a single file, whose `key_type` is then `int` if all its keys are numbers.

    Raises:
        cbrkit.errors.Refused: If the case base has no supported format, its first JSON file is malformed,
            or it exceeds the limits.
    """
    path = Path(path)

    return detect_files(
        _disk(path, limits), folder=path.is_dir(), limits=limits, key_column=key_column
    )


def detect_files(
    files: Mapping[str, bytes],
    *,
    folder: bool = False,
    limits: Limits = Limits(),
    key_column: str | None = None,
) -> Source:
    """Detects the source descriptor of a case base held in memory, see `detect`.

    Args:
        files: The content of the files by their path relative to the folder, or the one file by its name,
            of which only the first JSON file is read.
        folder: Whether the files are the members of a folder case base.
        limits: Most bytes of the file that is read.
        key_column: The column or field that keys the records of a single file, see `detect`.

    Raises:
        cbrkit.errors.Refused: If the case base has no supported format, its first JSON file is malformed,
            or the file that is read exceeds the limits.
    """
    source, document = _detect(files, folder, limits)

    if key_column is None or source.folder or source.graphs:
        return source

    ((name, data),) = files.items()
    cases = (
        parse_cases(name, data, key_column, limits)
        if document is None
        else document_cases(name, document, key_column, limits)
    )
    numbered = bool(cases) and all(type(key) is int for key in cases)

    return source.model_copy(
        update={"key_column": key_column, "key_type": "int" if numbered else None}
    )


def _detect(
    files: Mapping[str, bytes], folder: bool, limits: Limits
) -> tuple[Source, Document | None]:
    """The source descriptor of a case base held in memory and the parsed document of its file if the format holds mappings, None otherwise.

    The file that is parsed is checked against the byte limit first.
    """
    if folder:
        names = _member_paths(files)

        if not names:
            raise Refused(f"No {', '.join(FOLDER_FORMATS)} files in the folder")

        kind: CasebaseFormat = next(
            format
            for format in FOLDER_FORMATS
            if any(_has_format(name, format) for name in names)
        )
        graphs = kind == "bpmn"

        if kind == "json":
            first = next(name for name in names if _has_format(name, "json"))
            data = files[first.as_posix()]
            limits.check_bytes(decoded_size(first.name, data))

            with malformed(first.name):
                graphs = _is_graph(load_json(data))

        return Source(format=kind, folder=True, graphs=graphs), None

    if len(files) != 1:
        raise Refused(f"A single file case base holds one file, not {len(files)}")

    name = next(iter(files))
    path = Path(name)

    if _has_format(path, "bpmn"):
        return Source(format="bpmn", graphs=True), None

    format = by_suffix(path)

    if format is None:
        raise Refused(f"Unsupported case base: {name}")

    if not FORMATS[format].mappings:
        return Source(format=format), None

    data = files[name]
    limits.check_bytes(decoded_size(name, data))

    with malformed(name):
        document = FORMATS[format].parse(data, None, None)

    if not isinstance(document, Mapping):
        return Source(format=format), document

    first = next(iter(document.values()), None)
    graphs = format == "json" and _is_graph(first)
    numbered = isinstance(next(iter(document), None), int)
    source = Source(
        format=format,
        graphs=graphs,
        key_type=None if graphs else "int" if numbered else "str",
    )

    return source, document


def load_graph(data: str | bytes, *, bpmn: bool = False) -> FileGraph:
    """Parse one graph from a JSON or BPMN document.

    Args:
        data: Text or bytes of the document.
        bpmn: Whether the document is BPMN XML. Otherwise it is CBRKit graph JSON.
    """
    if not bpmn:
        return from_json(data)

    with EXTRAS.hint("BPMN case bases"):
        from ..model.graph import from_bpmn, parse_bpmn

    return from_bpmn(parse_bpmn(data))


def _decode(name: str, data: bytes, source: Source) -> JsonValue | FileGraph:
    """The case of the content of a file of a folder case base."""
    with malformed(name):
        if source.format == "txt":
            return data.decode()

        if source.graphs or source.format == "bpmn":
            return load_graph(data, bpmn=source.format == "bpmn")

        return load_json(data)


def _graphs[K](
    name: str, cases: Casebase[K, JsonValue]
) -> dict[K, _JsonGraph]:
    with malformed(name):
        return {key: from_dict(value) for key, value in cases.items()}


def load_files(
    files: Mapping[str, bytes], source: Source, limits: Limits = Limits()
) -> Casebase[FileKey, Any]:
    """Loads a case base held in memory as described by its source.

    Folders are keyed by the paths of their files relative to the folder, single graph and text files by
    their name, and record files by the `key_column` or by position.
    A folder holds every file of the format in it and its subfolders, see `members`.
    The limits refuse a larger case base early, a folder before it reads any file and
    a csv, jsonl, parquet, or xlsx file after at most one case more than `Limits.max_cases`,
    while the other formats are parsed as a whole.

    Args:
        files: The content of the files by their path relative to the folder, or the one file by its name.
            A folder holds every file of the format in it, so the caller leaves out the others.
            A mapping that reads on access, such as that of `load`, is read only as far as the cases need.
        source: How the case base is stored, see `detect_files`.
        limits: Most cases the case base may hold and most bytes its files may decode to in total,
            as known before decoding, see `cbrkit.io.decoded_size`, and as a table decodes.

    Raises:
        cbrkit.errors.Refused: If the case base is malformed in any way, whatever the format,
            or exceeds the limits.
    """
    return _load(files, source, limits)


def load_detected(
    files: Mapping[str, bytes], *, folder: bool = False, limits: Limits = Limits()
) -> tuple[Source, Casebase[FileKey, Any]]:
    """Detects and loads a case base held in memory, see `detect_files` and `load_files`, parsing the file of a mapping format once.

    Args:
        files: The content of the files by their path relative to the folder, or the one file by its name.
        folder: Whether the files are the members of a folder case base.
        limits: Most cases and bytes of the case base.

    Raises:
        cbrkit.errors.Refused: If the case base has no supported format, is malformed in any way, or exceeds the limits.
    """
    source, document = _detect(files, folder, limits)

    return source, _load(files, source, limits, document)


def _load(
    files: Mapping[str, bytes],
    source: Source,
    limits: Limits,
    document: Document | None = None,
) -> Casebase[Any, Any]:
    """Loads the case base, taking the parsed `document` of its single file if there is one."""
    if source.folder:
        names = _member_paths(files, source.format)
        limits.check_cases(len(names))
        members: dict[FileKey, JsonValue | FileGraph] = {}
        size = 0

        for name in names:
            data = files[name.as_posix()]
            size += decoded_size(name.name, data)
            limits.check_bytes(size)
            members[name.as_posix()] = _decode(name.name, data, source)

        return members

    if len(files) != 1:
        raise Refused(f"A single file case base holds one file, not {len(files)}")

    ((name, data),) = files.items()

    if source.format == "bpmn":
        limits.check_bytes(decoded_size(name, data))
        return {name: _decode(name, data, source)}

    key_type = source.keys

    if document is None:
        cases = parse_cases(name, data, source.key_column, limits, key_type is str)
    else:
        cases = document_cases(name, document, source.key_column, limits)

    for key in cases:
        if type(key) is not key_type:
            raise Refused(
                f"{name} has the key {key!r}, which is no {key_type.__name__}, set the key_type of its source"
            )

    return _graphs(name, cases) if source.graphs else cases


def load(
    path: FilePath, source: Source | None = None, limits: Limits = Limits()
) -> Casebase[Any, Any]:
    """Loads a case base file or folder as described by its source, detected with `detect` if None, see `load_files`.

    Raises:
        cbrkit.errors.Refused: If the case base is malformed in any way, whatever the format,
            or exceeds the limits.
    """
    path = Path(path)
    files = _disk(path, limits)

    if source is None:
        return load_detected(files, folder=path.is_dir(), limits=limits)[1]

    return load_files(files, source, limits)


def _plain[V](case: V) -> V | dict[str, Any]:
    return to_dict(case, mode="json") if isinstance(case, Graph) else case


def file_contents[K: FileKey, V](
    path: Path,
    source: Source,
    casebase: Casebase[K, V],
    delete: Collection[K] = (),
) -> dict[Path, bytes | None]:
    """The contents of the files that writing cases produces, None for a deleted file.

    A folder gets one file per written case, a single file holds every case.
    """
    if source.format == "bpmn" or not source.writable:
        raise Refused(f"{source.format} case bases are read-only")

    if not source.folder:
        plain = {key: _plain(case) for key, case in casebase.items()}

        return {
            path: dump_cases(
                source.format, plain, source.key_column, as_mapping=source.mapping
            )
        }

    root = path.resolve()
    files: dict[Path, bytes | None] = {}

    for key in dict.fromkeys((*casebase, *delete)):
        relative = _member_path(key)

        if relative is None or not _has_format(relative, source.format):
            raise Refused(
                f"Case key {key!r} must name a visible .{source.format} file in the case folder"
            )

        member = path / relative

        if not member.resolve().is_relative_to(root):
            raise Refused(f"Case key {key!r} leaves the folder through a symlink")

        files[member] = (
            serialize_document(source.format, _plain(casebase[key]))
            if key in casebase
            else None
        )

    if len({member.as_posix().casefold() for member in files}) < len(files):
        raise Refused("Case keys must differ in more than their case")

    for member in files:
        if any(parent in files for parent in member.parents):
            raise Refused(f"Case file {member} has another case file as its parent")

    return files


def save[K: FileKey, V](
    path: FilePath, source: Source, casebase: Casebase[K, V]
) -> None:
    """Writes a case base as described by its source, the counterpart of `load`.

    A folder export publishes a complete case base into a new or empty destination, which it refuses otherwise.
    A JSON or YAML file keeps its shape: records with a `key_column` stay records,
    and mappings keep their keys, including integer keys in YAML.

    Raises:
        cbrkit.errors.Refused: For read-only case bases, see `Source.writable`,
            for invalid folder member keys or keys that miss a position,
            and for a folder destination that exists and is not an empty folder.
    """
    target = Path(path)

    if not source.folder:
        for member, data in file_contents(target, source, casebase).items():
            if data is not None:
                atomic_write(member, data)

        return

    if target.is_symlink() or (
        target.exists() and (not target.is_dir() or any(target.iterdir()))
    ):
        raise Refused("Export a case base into a new or empty folder")

    target.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=target.parent) as temp:
        stage = Path(temp) / "export"
        stage.mkdir()

        for member, data in file_contents(stage, source, casebase).items():
            if data is not None:
                atomic_write(member, data, sync_folder=False)

        for directory, _, _ in stage.walk(top_down=False):
            sync_directory(directory)

        stage.replace(target)
        sync_directory(target.parent)


def companion(path: FilePath, kind: Companion) -> Path:
    """Path of a companion of a case base file or folder, the inverse of `subject`.

    Examples:
        >>> companion("data/cars.csv", "sidecar").as_posix()
        'data/cars.csv.cbrkit.json'
    """
    path = Path(path)

    return path.with_name(f"{path.name}{COMPANION_SUFFIXES[kind]}")


def subject(path: FilePath) -> tuple[Companion, Path] | None:
    """The kind of a companion file and the case base it belongs to, the inverse of `companion`.

    Judged by the name alone, None for any other file.

    Examples:
        >>> kind, casebase = subject("data/cars.csv.cbrkit.json")
        >>> kind, casebase.as_posix()
        ('sidecar', 'data/cars.csv')
        >>> subject("data/cars.csv"), subject(".cbrkit.json")
        (None, None)
    """
    path = Path(path)

    for kind, suffix in COMPANION_SUFFIXES.items():
        if path.name.endswith(suffix) and path.name != suffix:
            return kind, path.with_name(path.name.removesuffix(suffix))

    return None
