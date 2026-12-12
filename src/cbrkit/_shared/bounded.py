"""Bounds of what untrusted documents unpack to, known before a decoder unpacks them.

A zip archive such as an xlsx or docx file declares the sizes its members unpack to, which `zip_size` sums,
so a caller refuses a decompression bomb whose packed size fits its budget.
`BoundedLoader` loads YAML with anchors, aliases, and merge keys,
but refuses a document that its aliases expand far beyond its text, as an alias bomb does.
"""

import io
import zipfile
from typing import Any, override

import yaml
from yaml.constructor import ConstructorError
from yaml.nodes import MappingNode, Node, SequenceNode

__all__ = ["NODES_PER_CHAR", "BoundedLoader", "TreeDumper", "zip_size"]

NODES_PER_CHAR = 8
"""Nodes that `BoundedLoader` lets the aliases of a YAML text expand to per character of the text by default.

A text without aliases holds at most one node per two characters,
and merging a mapping of defaults into many short cases stays well below this bound.
"""


def _expanded(node: Node, sizes: dict[int, int], cap: int) -> int:
    """The nodes of a node with every alias expanded, at most `cap`, and `cap` for a recursive one.

    `sizes` memoizes the size of every node by its identity, so the count is linear in the distinct nodes,
    and holds -1 for a node whose count is in progress, which an alias inside it refers to.
    """
    if (known := sizes.get(id(node))) is not None:
        return cap if known < 0 else known

    sizes[id(node)] = -1
    size = 1

    if isinstance(node, SequenceNode):
        children: list[Node] = node.value
    elif isinstance(node, MappingNode):
        children = [child for pair in node.value for child in pair]
    else:
        children = []

    for child in children:
        size = min(cap, size + _expanded(child, sizes, cap))

    sizes[id(node)] = size

    return size


class BoundedLoader(yaml.SafeLoader):
    r"""A safe YAML loader that refuses documents whose aliases expand them to more than `max_nodes` nodes together.

    Every alias counts with all the nodes of what it refers to, a merge key as well,
    so a text holds aliases and merge keys of mappings of defaults, while an alias bomb is refused before it is constructed.
    The count is memoized per node, so it takes time linear in the text, and a recursive alias is refused.
    `yaml.load(text, Loader=BoundedLoader)` bounds the nodes by `NODES_PER_CHAR` per character of the text,
    and `BoundedLoader(text, max_nodes=...).get_single_data()` by another number.

    Args:
        stream: The text.
        max_nodes: Most nodes of all its documents with every alias expanded, `NODES_PER_CHAR` per character if None.

    Examples:
        >>> yaml.load("base: &b {x: 1}\ncase: {<<: *b, y: 2}", Loader=BoundedLoader)
        {'base': {'x': 1}, 'case': {'x': 1, 'y': 2}}
        >>> levels = "abcdefghijklmnop"
        >>> bomb = "a: &a [x, x]\n" + "".join(f"{c}: &{c} [*{p}, *{p}]\n" for p, c in zip(levels, levels[1:]))
        >>> yaml.load(bomb, Loader=BoundedLoader)
        Traceback (most recent call last):
        yaml.constructor.ConstructorError: the aliases expand the documents to more than ... nodes
        ...
    """

    def __init__(self, stream: str | bytes, max_nodes: int | None = None) -> None:
        super().__init__(stream)
        self.max_nodes: int = (
            NODES_PER_CHAR * len(stream) if max_nodes is None else max_nodes
        )
        self.nodes: int = 0
        """The nodes of the documents loaded so far, with every alias expanded."""

    @override
    def construct_document(self, node: Node) -> Any:
        """Constructs a document, refusing it if it expands the documents to more than `max_nodes`."""
        self.nodes += _expanded(node, {}, self.max_nodes - self.nodes + 1)

        if self.nodes > self.max_nodes:
            raise ConstructorError(
                None,
                None,
                f"the aliases expand the documents to more than {self.max_nodes} nodes",
                node.start_mark,
            )

        return super().construct_document(node)


class TreeDumper(yaml.SafeDumper):
    """A safe YAML dumper that repeats a value it meets twice rather than writing an alias, so the text is a plain tree.

    Examples:
        >>> shared = [1]
        >>> print(yaml.dump({"a": shared, "b": shared}, Dumper=TreeDumper), end="")
        a:
        - 1
        b:
        - 1
    """

    @override
    def ignore_aliases(self, data: Any) -> bool:
        return True


def zip_size(data: bytes) -> int:
    """The bytes that the members of a zip archive declare to unpack to.

    Raises:
        ValueError: If the data is no zip archive.

    Examples:
        >>> buffer = io.BytesIO()
        >>> with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        ...     archive.writestr("a.txt", "x" * 1000)
        >>> zip_size(buffer.getvalue())
        1000
    """
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            return sum(info.file_size for info in archive.infolist())
    except zipfile.BadZipFile as error:
        raise ValueError(f"No zip archive: {error}") from error
