"""SQLAlchemy-backed store of embeddings, a persistent store of an `EmbeddingCache`, which needs the `sql` extra."""

from collections.abc import Generator, Iterable, Iterator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import override

import numpy as np
import sqlalchemy as sa
from pydantic_core import to_json
from sqlalchemy.exc import OperationalError
from sqlalchemy.pool import NullPool

from ...typing import NumpyArray
from .core import Keyed, _Embeddings

__all__ = ["SQLiteStore"]


@dataclass(slots=True, frozen=True)
class SQLiteStore(_Embeddings[NumpyArray]):
    """Embeddings of one model by text in a table of a SQLite database, a persistent store of an `EmbeddingCache`.

    It needs the `sql` extra, which installs SQLAlchemy.
    Every access opens the database, which creates the file and the table when they are missing,
    so creating the store does no I/O, and `update` writes many embeddings in one transaction.
    The database is in WAL mode and waits for the locks of other processes, so they can share it.
    Several models can share one table without mixing their vectors,
    but the vectors are keyed by the model identifier only,
    so another model served under the same identifier needs another store or table.

    Args:
        path: Path of the SQLite database.
        model: Identifier of the embedding model.
        table: Table of the database.

    Examples:
        >>> import tempfile
        >>> from pathlib import Path
        >>> path = Path(tempfile.mkdtemp()) / "cache.sqlite"
        >>> SQLiteStore(path, "model").update({"text": np.ones(2)})
        >>> SQLiteStore(path, "model")["text"].tolist(), len(SQLiteStore(path, "other"))
        ([1.0, 1.0], 0)
    """

    path: Path
    model: str
    table: str = "embeddings"

    @contextmanager
    def _connect(self) -> Generator[tuple[sa.Connection, sa.Table]]:
        """A transaction on the database, whose table is created unless it exists, so reads issue no DDL."""
        table = sa.Table(
            self.table,
            sa.MetaData(),
            sa.Column("model", sa.Text, primary_key=True),
            sa.Column("text", sa.Text, primary_key=True),
            sa.Column("vector", sa.LargeBinary, nullable=False),
            sqlite_strict=True,
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        engine = sa.create_engine(
            sa.URL.create("sqlite", database=str(self.path)),
            poolclass=NullPool,
            connect_args={"timeout": 30},
        )

        try:
            with engine.begin() as con:
                if not sa.inspect(con).has_table(self.table):
                    # the mode persists, so losing the race to switch a new database to it is harmless
                    with suppress(OperationalError):
                        con.exec_driver_sql("PRAGMA journal_mode=WAL")

                    con.execute(sa.schema.CreateTable(table, if_not_exists=True))

                yield con, table
        finally:
            engine.dispose()

    def __getitem__(self, text: str) -> NumpyArray:
        with self._connect() as (con, table):
            vector = con.execute(
                sa.select(table.c.vector).where(
                    table.c.model == self.model, table.c.text == text
                )
            ).scalar_one_or_none()

        if vector is None:
            raise KeyError(text)

        return np.frombuffer(vector, dtype=np.float64)

    @override
    def get_many(self, texts: Sequence[str], /) -> dict[str, NumpyArray]:
        """Reads the stored embeddings of the given texts in one query, skipping missing ones."""
        values = sa.func.json_each(to_json(list(texts)).decode()).table_valued("value")

        with self._connect() as (con, table):
            rows = con.execute(
                sa.select(table.c.text, table.c.vector).where(
                    table.c.model == self.model,
                    table.c.text.in_(sa.select(values.c.value)),
                )
            ).all()

        return {text: np.frombuffer(vector, dtype=np.float64) for text, vector in rows}

    def __setitem__(self, text: str, vector: NumpyArray) -> None:
        self.update({text: vector})

    @override
    def update(
        self,
        other: Keyed | Iterable[tuple[str, NumpyArray]] = (),
        /,
        **kwargs: NumpyArray,
    ) -> None:
        """Writes embeddings in one transaction."""
        vectors = dict(other, **kwargs)

        with self._connect() as (con, table):
            if vectors:
                con.execute(
                    sa.insert(table).prefix_with("OR REPLACE"),
                    [
                        {
                            "model": self.model,
                            "text": text,
                            "vector": np.asarray(vector, dtype=np.float64).tobytes(),
                        }
                        for text, vector in vectors.items()
                    ],
                )

    def __delitem__(self, text: str) -> None:
        with self._connect() as (con, table):
            deleted = con.execute(
                sa.delete(table).where(
                    table.c.model == self.model, table.c.text == text
                )
            ).rowcount

        if not deleted:
            raise KeyError(text)

    def __iter__(self) -> Iterator[str]:
        with self._connect() as (con, table):
            texts = (
                con.execute(sa.select(table.c.text).where(table.c.model == self.model))
                .scalars()
                .all()
            )

        return iter(texts)

    def __len__(self) -> int:
        with self._connect() as (con, table):
            return con.execute(
                sa.select(sa.func.count()).where(table.c.model == self.model)
            ).scalar_one()
