"""The extras of cbrkit, whose names its modules export lazily with `EXTRAS.lazy`, see `cbrkit._shared.lazy`.

So `import cbrkit` never loads an optional dependency,
and a missing extra surfaces on attribute access as an `AttributeError` that names it,
caused by a `cbrkit.errors.MissingExtra`.
Backend modules carry a leading underscore,
so the package export is the public path of every backend.
"""

from ._shared.lazy import Extras

__all__ = ["EXTRAS"]

EXTRAS = Extras(
    package="cbrkit",
    mapping={
        "aiosqlite": "sqlite-vec",
        "bm25s": "bm25",
        "fastapi": "api",
        "fastexcel": "fastexcel",
        "fastmcp": "mcp",
        "httpx2": "http",
        "mcp_types": "mcp",
        "networkx": "graphs",
        "pgvector": "pgvector",
        "pydantic_ai": "pydantic-ai",
        "pygraphviz": "graphviz",
        "rustworkx": "graphs",
        "sentence_transformers": "transformers",
        "sqlalchemy": "sql",
        "sqlite_vec": "sqlite-vec",
        "Stemmer": "bm25",
        "typer": "cli",
        "uvicorn": "api",
        "xsdata": "bpmn",
        "zvec": "zvec",
    },
)
