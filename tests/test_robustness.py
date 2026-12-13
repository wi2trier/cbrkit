"""Regression tests for degenerate inputs and reported bugs."""

import asyncio
import copy
import pickle
import sqlite3
import threading
from collections import UserDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from pydantic import BaseModel

import cbrkit
from cbrkit._shared.files import atomic_write
from cbrkit.errors import Refused
from cbrkit.limits import Limits
from cbrkit.typing import Batch, Patch, Selection

equality = cbrkit.sim.generic.Equality()


def test_attribute_value_defaults_missing_values_and_propagates_measure_errors():
    def fragile(x, y):
        if x == "boom":
            raise ValueError(x)

        return equality(x, y)

    sim = cbrkit.sim.AttributeValue(attributes={"a": fragile}, default=0.0)
    scores = sim.batch([({"a": "x"}, {"a": "x"}), ({}, {"a": "x"})])

    assert [score.value for score in scores] == [1.0, 0.0]

    with pytest.raises(ValueError, match="boom"):
        sim.batch([({"a": "boom"}, {"a": "x"})])


def test_cache_serves_a_batch_from_a_bounded_store():
    class Bounded(UserDict[tuple[str, str], float]):
        def __setitem__(self, key: tuple[str, str], item: float) -> None:
            self.clear()
            super().__setitem__(key, item)

    store = Bounded()
    sim = cbrkit.sim.wrappers.Cache(measure=equality, store=store)

    assert sim.batch([("a", "a"), ("b", "c"), ("a", "a")]) == [1.0, 0.0, 1.0]
    assert len(store) == 1


def test_attribute_value_skips_missing_query_attributes():
    sim = cbrkit.sim.AttributeValue(
        attributes={"a": equality, "b": equality, "c": equality},
        aggregator=cbrkit.sim.Aggregator(weights={"a": 1, "b": 3, "c": 1}),
        skip_missing_query=True,
    )
    score = sim({"a": 1, "b": 2, "c": 3}, {"a": 1, "b": None})

    assert score.similarities == {"a": 1.0}
    assert score.value == 1.0


def test_numbers_degenerate_parameters():
    assert cbrkit.sim.numbers.Linear(max_distance=5, min_distance=5)(0, 5) == 1.0
    assert cbrkit.sim.numbers.LinearInterval(lower=3, upper=3)(3, 3) == 1.0
    assert cbrkit.sim.numbers.Sigmoid(alpha=0.001, theta=1)(0, 1000) == 0.0

    with pytest.raises(ValueError):
        cbrkit.sim.numbers.Linear(max_distance=1, min_distance=2)


def test_taxonomy_edge_cases():
    root = cbrkit.sim.taxonomy.SerializedTaxonomyNode(name="root")
    tax = cbrkit.sim.taxonomy.TaxonomyTree.parse(root)

    for func in (
        cbrkit.sim.taxonomy.WuPalmer(),
        cbrkit.sim.taxonomy.Weights(source="auto", strategy="pessimistic"),
        cbrkit.sim.taxonomy.Paths(),
    ):
        assert func("root", "root", tax) == 1.0

    assert (
        cbrkit.sim.taxonomy.Taxonomy(taxonomy=root, default=0.0)("root", "other") == 0.0
    )

    with pytest.raises(KeyError):
        cbrkit.sim.taxonomy.Taxonomy(taxonomy=root)("root", "other")

    with pytest.raises(ValueError):
        cbrkit.sim.taxonomy.TaxonomyTree.parse(
            cbrkit.sim.taxonomy.SerializedTaxonomyNode(name="root", children=["a", "a"])
        )


def test_collections_edge_cases():
    assert cbrkit.sim.collections.Jaccard()([], []) == 1.0
    assert cbrkit.sim.strings.Ngram(n=3)("ab", "ab") == 1.0
    assert cbrkit.sim.strings.Ngram(n=3)("ab", "cd") == 0.0


def test_isolated_mapping_passes_case_first():
    calls = []

    def element_sim(x, y):
        calls.append((x, y))
        return 1.0

    cbrkit.sim.collections.IsolatedMapping(element_measure=element_sim)(
        ["case"], ["query"]
    )

    assert calls == [("case", "query")]


def test_yaml_keeps_entries_across_documents(tmp_path):
    path = tmp_path / "cases.yaml"
    path.write_text("- a\n- b\n---\n- c\n")
    assert cbrkit.io.load(path) == {0: "a", 1: "b", 2: "c"}

    path.write_text("a: 1\n---\na: 2\n")

    with pytest.raises(Refused):
        cbrkit.io.load(path)


def test_csv_patch_to_a_numeric_string_key_reads_back(tmp_path):
    path = tmp_path / "cases.csv"
    path.write_text("id,price\nx,1\n")
    source = cbrkit.io.Source(format="csv", key_column="id")
    storage = cbrkit.io.FileStorage(path=path, source=source)
    patch = Patch[str, dict[str, int]](
        delete=["x"], upsert={"123": {"price": 1}}, expected=None
    )

    asyncio.run(storage.patch_index(patch))

    assert dict(cbrkit.io.load(path, source)) == {"123": {"id": "123", "price": 1}}


@pytest.mark.parametrize("format", ["csv", "json", "jsonl", "parquet", "yaml"])
def test_formats_round_trip_by_key(tmp_path, format):
    cases = {"x": {"name": "a", "price": 1}, "y": {"name": "b", "price": 2}}
    source = cbrkit.io.Source(format=format, key_column="id")
    path = tmp_path / f"cases.{format}"
    cbrkit.io.save(path, source, cases)

    loaded = cbrkit.io.load(path, cbrkit.io.Source(format=format, key_column="id"))
    expected = {key: {**case, "id": key} for key, case in cases.items()}

    assert {key: dict(case) for key, case in loaded.items()} == expected
    assert set(cbrkit.io.load(path, source)) == {"x", "y"}

    (tmp_path / "dup.jsonl").write_text('{"id": "x"}\n{"id": "x"}\n')

    with pytest.raises(Refused):
        cbrkit.io.load(
            tmp_path / "dup.jsonl", cbrkit.io.Source(format="jsonl", key_column="id")
        )


def test_folders_key_by_relative_path(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "x.json").write_text('{"v": 1}')
    (tmp_path / "y.json").write_text('{"v": 2}')

    assert dict(cbrkit.io.load(tmp_path)) == {"a/x.json": {"v": 1}, "y.json": {"v": 2}}


def test_files_in_memory_load_like_the_files(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "x.json").write_text('{"v": 1}')
    (tmp_path / "y.json").write_text('{"v": 2}')
    (tmp_path / "z.txt").write_text("ignored")
    (tmp_path / "cars.csv").write_text("id,price\n1,5\n")
    files = {"a/x.json": b'{"v": 1}', "y.json": b'{"v": 2}'}

    folder = cbrkit.io.detect_files(files, folder=True)
    single = cbrkit.io.detect_files({"cars.csv": b"id,price\n1,5\n"})

    assert folder == cbrkit.io.detect(tmp_path)
    assert single == cbrkit.io.detect(tmp_path / "cars.csv")
    assert dict(cbrkit.io.load_files(files, folder)) == dict(
        cbrkit.io.load(tmp_path, folder)
    )
    assert dict(cbrkit.io.load_files({"cars.csv": b"id,price\n1,5\n"}, single)) == dict(
        cbrkit.io.load(tmp_path / "cars.csv", single)
    )


def test_embedding_cache_concurrent_first_open(tmp_path: Path) -> None:
    pytest.importorskip("sqlalchemy")
    from sqlalchemy import Connection, Engine, Executable, event
    from sqlalchemy.schema import CreateTable

    store = cbrkit.sim.embed.SQLiteStore(tmp_path / "cache.sqlite", "model")
    ready = threading.Barrier(2, timeout=5)

    def before_create(
        _connection: Connection, statement: Executable, *_args: object
    ) -> None:
        if isinstance(statement, CreateTable):
            ready.wait()

    event.listen(Engine, "before_execute", before_create)

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            assert list(pool.map(len, [store, store])) == [0, 0]
    finally:
        event.remove(Engine, "before_execute", before_create)


def test_embedding_cache_is_keyed_by_model(tmp_path):
    pytest.importorskip("sqlalchemy")

    def embed(value):
        async def func(texts):
            return [np.full(2, value) for _ in texts]

        return func

    path = tmp_path / "cache.sqlite3"
    first = cbrkit.sim.embed.SQLiteStore(path, "first")
    asyncio.run(
        cbrkit.sim.embed.EmbeddingCache(embedder=embed(1.0), store=first)(["text"])
    )
    table = 'odd"name'
    second = cbrkit.sim.embed.SQLiteStore(path, "second", table)
    asyncio.run(
        cbrkit.sim.embed.EmbeddingCache(embedder=embed(2.0), store=second)(["text"])
    )

    reloaded = cbrkit.sim.embed.SQLiteStore(path, "first")
    assert reloaded["text"].tolist() == [1.0, 1.0]
    assert list(cbrkit.sim.embed.SQLiteStore(path, "second", table)) == ["text"]
    del second["text"]
    assert len(second) == 0


def test_executor_runs_chunks_of_pairs():
    sizes = []

    class Similarity(cbrkit.helpers.BatchFunc[str, float]):
        def batch(self, pairs):
            sizes.append(len(pairs))
            return [1.0 if case == query else 0.0 for case, query in pairs]

    similarity = Similarity()

    with ThreadPoolExecutor(2) as executor:
        retriever = cbrkit.retrieve.Retriever(
            measure=similarity,
            parallel=cbrkit.parallel.Parallel(executor=executor, chunksize=1),
        )
        result = cbrkit.cycle.run_query_sync({"a": "x", "b": "y"}, "x", retriever)
        distributed = cbrkit.retrieve.Distribute(retriever=retriever, executor=executor)

        assert asyncio.run(distributed([Batch({"a": "x"}, "x")])) == [
            Selection({"a": "x"}, {"a": 1.0})
        ]

    assert result.similarities == {"a": 1.0, "b": 0.0}
    assert sizes[:2] == [1, 1]


async def test_worker_threads_embed_on_the_loop_of_the_caller():
    threads = []

    async def embed(texts):
        threads.append(threading.current_thread())

        return [np.ones(2) for _ in texts]

    measure = cbrkit.sim.embed.Embedding(
        embedder=embed, metric=cbrkit.sim.embed.metrics.Cosine()
    )
    batches = [Batch({"a": "x", "b": "y"}, "x")]
    parallel = cbrkit.parallel.Parallel(threads=2, chunksize=1)
    _ = await cbrkit.retrieve.Retriever(measure=measure, parallel=parallel)(batches)
    _ = await cbrkit.retrieve.Distribute(
        retriever=cbrkit.retrieve.Retriever(measure=measure)
    )(batches)

    assert threads == 3 * [threading.current_thread()]


def test_cycle_requires_a_function():
    with pytest.raises(ValueError):
        cbrkit.cycle.run_query_sync({"a": "x"}, "x")


def test_read_only_formats(tmp_path):
    (tmp_path / "cars.toml").write_text("[golf]\nprice = 20000\n")
    (tmp_path / "cars.xml").write_text("<cars><car><price>20000</price></car></cars>")

    for name, key in (("cars.toml", "golf"), ("cars.xml", 0)):
        path = tmp_path / name
        source = cbrkit.io.detect(path)
        assert not source.writable
        assert cbrkit.io.load(path, source)[key] == {"price": 20000}

        with pytest.raises(Refused):
            cbrkit.io.save(path, source, {})


def test_pydantic_ai_embeddings_batch_and_fit_the_model():
    embeddings = pytest.importorskip("pydantic_ai.embeddings")
    from pydantic_ai.embeddings.test import TestEmbeddingModel

    batches: list[list[str]] = []
    received: list[object] = []

    class Model(TestEmbeddingModel):
        async def embed(self, inputs, *, input_type, settings=None):
            batches.append(list(inputs))
            received.append(settings)

            return await super().embed(inputs, input_type=input_type, settings=settings)

    embed = cbrkit.sim.embed.PydanticAI(
        embeddings.Embedder(Model()),
        batch_size=2,
        settings={"extra_body": {"truncate_prompt_tokens": -1}},
        max_input_tokens=1024,
    )
    vectors = asyncio.run(embed(["a", "b", "c", "word " * 3000]))

    assert len(vectors) == 4
    assert [len(batch) for batch in batches] == [2, 2]
    assert len(batches[1][1].split()) <= 1024
    assert all(
        settings == {"extra_body": {"truncate_prompt_tokens": -1}}
        for settings in received
    )


def test_pydantic_ai_embeddings_fit_the_limit_the_model_reports():
    embeddings = pytest.importorskip("pydantic_ai.embeddings")
    from pydantic_ai.embeddings.test import TestEmbeddingModel

    sent: list[str] = []

    class Model(TestEmbeddingModel):
        async def max_input_tokens(self):
            return 1024

        async def embed(self, inputs, *, input_type, settings=None):
            sent.extend(inputs)

            return await super().embed(inputs, input_type=input_type, settings=settings)

    embed = cbrkit.sim.embed.PydanticAI(embeddings.Embedder(Model()))
    asyncio.run(embed(["word " * 3000]))

    assert len(sent[0].split()) <= 1024


def test_queries_embed_by_input_type_and_prefix_beside_the_document_store():
    embeddings = pytest.importorskip("pydantic_ai.embeddings")
    from pydantic_ai.embeddings.test import TestEmbeddingModel

    sent: list[tuple[str, str]] = []

    class Model(TestEmbeddingModel):
        async def embed(self, inputs, *, input_type, settings=None):
            sent.extend((input_type, text) for text in inputs)

            return await super().embed(inputs, input_type=input_type, settings=settings)

    embed = cbrkit.sim.embed.PydanticAI(
        embeddings.Embedder(Model()), query_prefix="Query: "
    )
    store: dict[str, np.ndarray] = {}
    cache = cbrkit.sim.embed.EmbeddingCache(embedder=embed, store=store)
    asyncio.run(cache(["a"]))
    asyncio.run(cbrkit.sim.embed.for_queries(cache)(["a"]))

    assert sent == [("document", "a"), ("query", "Query: a")]
    assert list(store) == ["a"]

    # Over a scratch store, the document of the store is no vector of the query either.
    sent.clear()
    scratch = cbrkit.sim.embed.EmbeddingCache(
        embedder=embed, store=cbrkit.sim.embed.Scratch(store)
    )
    asyncio.run(cbrkit.sim.embed.for_queries(scratch)(["a", "b"]))

    assert sent == [("query", "Query: a"), ("query", "Query: b")]


def test_concat_embeds_queries_without_growing_the_store():
    async def embed(texts):
        return [np.ones(1) for _ in texts]

    store: dict[str, np.ndarray] = {}
    cache = cbrkit.sim.embed.EmbeddingCache(embedder=embed, store=store)
    concat = cbrkit.sim.embed.Concat(embedders=[embed, cache])
    asyncio.run(cbrkit.sim.embed.for_queries(concat)(["q"]))

    assert store == {}


def test_csv_rewrite_keeps_old_rows_beside_new_ones(tmp_path):
    path = tmp_path / "cases.csv"
    path.write_text("id,price,when\n001,15000,2024-01-02\n")
    source = cbrkit.io.detect(path).model_copy(update={"key_column": "id"})
    cases = {**cbrkit.io.load(path, source), "002": {"price": 1.5, "when": "soon"}}

    cbrkit.io.save(path, source, cases)

    assert path.read_text() == "id,price,when\n001,15000,2024-01-02\n002,1.5,soon\n"


def test_embedding_cache_persists_cases_but_not_queries(tmp_path):
    pytest.importorskip("sqlalchemy")

    async def embed(texts):
        return [np.ones(2) for _ in texts]

    path = tmp_path / "cache.sqlite"
    store = cbrkit.sim.embed.SQLiteStore(path, "model")
    measure = cbrkit.sim.embed.Embedding(
        embedder=cbrkit.sim.embed.Embedder("e"), metric=cbrkit.sim.embed.Cosine()
    )
    config = cbrkit.spec.Config(
        source=cbrkit.io.Source(format="json"), fingerprint="", measure=measure
    )
    bound = cbrkit.spec.bind(
        config, {"e": cbrkit.sim.embed.EmbeddingCache(embedder=embed, store=store)}
    )

    cbrkit.helpers.batchify(bound.measure)([("case", "secret query")])

    assert list(store) == ["case"]

    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone() == ("wal",)


def test_atomic_write_keeps_the_mode_of_the_replaced_file(tmp_path):
    path = tmp_path / "cases.json"
    path.write_text("{}")
    path.chmod(0o644)

    atomic_write(path, "[]")

    assert path.stat().st_mode & 0o777 == 0o644

    # A new file gets what `open` would give it, not the temporary file's private mode.
    new = tmp_path / "new.json"
    atomic_write(new, "[]")
    opened = tmp_path / "opened.json"
    opened.write_text("[]")

    assert new.stat().st_mode & 0o777 == opened.stat().st_mode & 0o777


def test_atomic_write_takes_names_up_to_the_filesystem_limit(tmp_path):
    # The temporary sibling must not grow with the target, which may use all 255 bytes.
    path = tmp_path / f"{'ä' * 123}.pdf"
    assert len(path.name.encode()) == 250

    atomic_write(path, "done")

    assert path.read_text() == "done"
    assert [child.name for child in tmp_path.iterdir()] == [path.name]


def test_txt_cases_are_texts(tmp_path):
    single = tmp_path / "note.txt"
    single.write_text("hello")
    source = cbrkit.io.detect(single)

    assert cbrkit.io.load(single, source) == {"note.txt": "hello"}
    assert not source.writable

    folder = tmp_path / "notes"
    (folder / "sub").mkdir(parents=True)
    (folder / "a.txt").write_text("a")
    (folder / "sub" / "b.txt").write_text("b")
    source = cbrkit.io.detect(folder)

    assert source == cbrkit.io.Source(format="txt", folder=True)
    assert source.writable
    assert cbrkit.io.load(folder, source) == {"a.txt": "a", "sub/b.txt": "b"}

    with pytest.raises(Refused, match="new or empty folder"):
        cbrkit.io.save(folder, source, {"c.txt": "c"})

    exported = tmp_path / "export"
    cbrkit.io.save(exported, source, {"c.txt": "c"})

    assert cbrkit.io.load(exported, source) == {"c.txt": "c"}


@pytest.mark.parametrize(
    "name",
    [
        "a.csv",
        "a.json",
        "a.jsonl",
        "a.parquet",
        "a.toml",
        "a.xlsx",
        "a.xml",
        "a.yaml",
        "a.txt",
    ],
)
def test_load_refuses_malformed_files_as_refused(tmp_path, name):
    path = tmp_path / name
    path.write_bytes(b"a,b\n1,2,3\n" if name == "a.csv" else b"\xff{[<not valid\x00")

    with pytest.raises(Refused):
        cbrkit.io.load(path)

    folder = tmp_path / "folder"
    folder.mkdir()
    (folder / "a.json").write_bytes(b"{")

    with pytest.raises(Refused):
        cbrkit.io.load(folder)


@pytest.mark.parametrize("content", [b"[1e999]", b"[-1e999]", b"[NaN]"])
def test_load_refuses_numbers_that_are_not_finite(tmp_path, content):
    path = tmp_path / "cases.json"
    path.write_bytes(content)

    with pytest.raises(Refused):
        cbrkit.io.load(path)


def test_load_refuses_missing_key_column(tmp_path):
    path = tmp_path / "cases.jsonl"
    path.write_text('{"id": "x"}\n{"other": 1}\n')

    with pytest.raises(Refused):
        cbrkit.io.load(path, cbrkit.io.Source(format="jsonl", key_column="id"))


@pytest.mark.parametrize(
    ("format", "late"), [("csv", {"n": "text"}), ("parquet", {"new": 1})]
)
def test_files_hold_values_beyond_the_inferred_rows(tmp_path, format, late):
    path = tmp_path / f"cases.{format}"
    cases = {i: {"n": i} for i in range(150)} | {150: late}
    cbrkit.io.save(path, cbrkit.io.Source(format=format), cases)

    assert len(cbrkit.io.load(path)) == 151
    assert {k: v for k, v in cbrkit.io.load(path)[150].items() if v is not None} == late


def test_polars_cases_read_rows_lazily():
    cases = cbrkit.io.Polars(
        pl.DataFrame({"id": ["a", "b"], "n": [1, 2]}), key_column="id"
    )

    assert list(cases) == ["a", "b"]
    assert cases["b"] == {"id": "b", "n": 2}
    assert "c" not in cases

    with pytest.raises(Refused):
        cbrkit.io.Polars(pl.DataFrame({"id": ["a", None]}), key_column="id")


def test_graphs_are_detected_by_their_shape(tmp_path):
    path = tmp_path / "cases.json"
    path.write_text('{"c1": {"nodes": 5, "name": "x"}}')

    assert not cbrkit.io.detect(path).graphs
    assert cbrkit.io.load(path) == {"c1": {"nodes": 5, "name": "x"}}


class Car(BaseModel):
    name: str
    price: int


@pytest.mark.parametrize("format", ["json", "jsonl", "yaml", "csv"])
def test_save_writes_models_frozendicts_and_numpy_values(tmp_path, format):
    path = tmp_path / f"cases.{format}"
    cases = {
        0: Car(name="a", price=1),
        1: cbrkit.helpers.frozendict(name="b", price=np.int64(2)),
    }
    cbrkit.io.save(path, cbrkit.io.Source(format=format), cases)

    assert [dict(case) for case in cbrkit.io.load(path).values()] == [
        {"name": "a", "price": 1},
        {"name": "b", "price": 2},
    ]


def test_save_refuses_unsupported_shapes(tmp_path):
    for format in ("csv", "parquet"):
        with pytest.raises(Refused):
            cbrkit.io.save(
                tmp_path / f"a.{format}", cbrkit.io.Source(format=format), {0: "text"}
            )

    with pytest.raises(Refused):
        cbrkit.io.save(
            tmp_path / "b.parquet",
            cbrkit.io.Source(format="parquet"),
            {0: {"a": 1}, 1: {"a": "x"}},
        )


@pytest.mark.parametrize(
    ("name", "content"),
    [("bad.json", b'"str"'), ("bad.yaml", b"str"), ("bad.yml", b"null: 1\n---\n- 1")],
)
def test_load_refuses_scalar_documents(tmp_path, name, content):
    path = tmp_path / name
    path.write_bytes(content)

    with pytest.raises(Refused):
        cbrkit.io.load(path)


@pytest.mark.parametrize("format", ["csv", "jsonl", "parquet", "json"])
def test_load_refuses_beyond_the_limit(tmp_path, format):
    path = tmp_path / f"cases.{format}"
    cbrkit.io.save(
        path, cbrkit.io.Source(format=format), {i: {"n": i} for i in range(5)}
    )

    assert len(cbrkit.io.load(path, limits=Limits(max_cases=5))) == 5

    with pytest.raises(Refused):
        cbrkit.io.load(path, limits=Limits(max_cases=4))

    folder = tmp_path / "folder"
    folder.mkdir()

    for i in range(3):
        (folder / f"{i}.json").write_text("{")

    with pytest.raises(Refused, match="more than 2"):
        cbrkit.io.load(
            folder, cbrkit.io.Source(format="json", folder=True), Limits(max_cases=2)
        )


def test_folder_load_bounds_total_bytes_in_memory_and_on_disk(tmp_path):
    source = cbrkit.io.Source(format="txt", folder=True)
    files = {"a.txt": b"abc", "b.txt": b"def"}

    for name, content in files.items():
        (tmp_path / name).write_bytes(content)

    with pytest.raises(Refused, match="larger than"):
        cbrkit.io.load_files(files, source, Limits(max_bytes=5))

    with pytest.raises(Refused, match="larger than"):
        cbrkit.io.load(tmp_path, source, Limits(max_bytes=5))


def test_sqlite_store_survives_deleted_file(tmp_path):
    pytest.importorskip("sqlalchemy")

    path = tmp_path / "cache.sqlite"
    store = cbrkit.sim.embed.SQLiteStore(path, "model")
    store.update({"a": np.ones(2)})
    path.unlink()

    assert store.get_many(["a"]) == {}

    store.update({"a": np.ones(2)})

    assert store["a"].tolist() == [1.0, 1.0]


def test_atomic_write_keeps_the_mode_of_a_replaced_file_despite_the_umask(
    tmp_path,
) -> None:
    import os

    path = tmp_path / "a.txt"
    path.write_text("old")
    path.chmod(0o664)
    previous = os.umask(0o022)

    try:
        atomic_write(path, "new")
    finally:
        os.umask(previous)

    assert path.stat().st_mode & 0o777 == 0o664


def test_equality_observe_skips_unhashable_values():
    assert equality.observe([["a"], {"b": 1}]) is None
    assert equality.observe(["a", None, "a"]) == {"type": "string", "enum": ["a"]}


def test_glob_ignores_case_if_insensitive():
    assert cbrkit.sim.strings.Glob(case_sensitive=False)("TEST1", "test?") == 1.0


def test_embedding_cache_pickles_copies_and_compares():
    async def embed(texts):
        return [np.ones(2) for _ in texts]

    cache = cbrkit.sim.embed.EmbeddingCache(embedder=embed, store={"a": np.ones(2)})

    assert cache == cbrkit.sim.embed.EmbeddingCache(
        embedder=embed, store={"b": np.ones(2)}
    )
    assert copy.deepcopy(cache.queries)
    assert pickle.loads(pickle.dumps(cbrkit.sim.embed.Scratch({"a": 1}))).base == {
        "a": 1
    }


def test_llm_measures_require_a_response_per_pair():
    async def judge(prompts, response_type):
        return [response_type(fits=1.0)]

    fit = cbrkit.sim.llm.Fit(model=judge, instructions="Fit?")

    with pytest.raises(ValueError):
        fit.batch([(1, 1), (2, 2)])


def test_pydantic_ai_embedder_sends_texts_that_cannot_be_counted():
    embeddings = pytest.importorskip("pydantic_ai.embeddings")
    from pydantic_ai.embeddings.test import TestEmbeddingModel

    class Uncountable(TestEmbeddingModel):
        async def max_input_tokens(self):
            return 2

        async def count_tokens(self, text):
            raise NotImplementedError

    embedder = cbrkit.sim.embed.PydanticAI(embedder=embeddings.Embedder(Uncountable()))

    assert len(asyncio.run(embedder(["long text"]))) == 1


def test_detect_obeys_the_limits(tmp_path):
    path = tmp_path / "cases.json"
    path.write_text('{"a": {"x": 1}}')

    assert cbrkit.io.detect(path).format == "json"

    with pytest.raises(Refused):
        cbrkit.io.detect(path, Limits(max_bytes=4))
