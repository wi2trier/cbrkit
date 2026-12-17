<!-- markdownlint-disable MD033 MD041 -->
<h1><p align="center">CBRkit</p></h1>

<p align="center">
  <img width="256px" alt="cbrkit logo" src="https://raw.githubusercontent.com/wi2trier/cbrkit/main/assets/logo.png" />
</p>

<p align="center">
  <a href="https://pypi.org/project/cbrkit/">PyPI</a> |
  <a href="https://wi2trier.github.io/cbrkit/">Docs</a> |
  <a href="https://wi2trier.github.io/cbrkit/llms.txt">llms.txt</a> |
  <a href="https://github.com/wi2trier/cbrkit/tree/main/examples">Examples</a>
</p>

<p align="center">
  Customizable Case-Based Reasoning (CBR) toolkit for Python with a CLI, REST API and MCP server.
</p>

<p align="center">
  <a href="https://youtu.be/27dG4MagDhE">CBRkit Presentation</a>
  <br/>
  <i>ICCBR 2024 Best Student Paper</i>
</p>

---

<!-- PDOC_START -->

CBRkit is a modular toolkit for Case-Based Reasoning in Python.
It loads case bases, compares cases with built-in or custom similarity measures, and runs the whole CBR cycle: retrieve, reuse, revise, retain, plus case base maintenance.
A case base with a declarative sidecar specification is served over a command line, a REST API, and an MCP server without writing any code.
Everything is typed, and the descriptions of the JSON Schemas, the OpenAPI document, and the MCP tools come from the docstrings of the code, so agents see the same documentation as you.
CBRkit covers case-based reasoning only, agents and retrieval-augmented generation (RAG) over case bases build on it in [exar](https://github.com/wi2trier/exar).

This page gives an overview, every module documents its details with tested examples.
The [documentation](https://wi2trier.github.io/cbrkit/) is also available as [llms.txt](https://wi2trier.github.io/cbrkit/llms.txt) for language models, and the [demo project](https://github.com/wi2trier/cbrkit-demo) shows a complete application.

## Modules

Import `cbrkit` once to access public submodules such as `cbrkit.sim.graphs.bpmn` and `cbrkit.system.api`.
`dir()` lists them before use, and accessing an integration with a missing dependency names the extra to install.
Wildcard imports load every public name in the package and may require additional extras.

- `cbrkit.io`: Imports and exports case bases as csv, json, jsonl, parquet and yaml files, reads toml, xlsx and xml files, folders of JSON, BPMN (with the `bpmn` extra) or text files, a single text file, data frames, and SQL queries, refusing malformed or oversized ones with `cbrkit.errors.Refused`.
- `cbrkit.sim`: Similarity measures for numbers, dates, strings, collections, embeddings, graphs, and taxonomies, aggregated by `AttributeValue` and `Aggregator`.
- `cbrkit.adapt`: Adaptation functions that modify a case to suit a query, including a rewrite by a language model.
- `cbrkit.retrieve`: Retrievers by similarity, BM25 or embeddings, grouped retrieval, rank fusion, and rerankers.
- `cbrkit.reuse`, `cbrkit.revise`: Adapting and scoring retrieved cases, assessing and repairing solutions.
- `cbrkit.retain`, `cbrkit.maintain`: Storing accepted solutions and maintaining the whole case base, planned as typed `Changes` with reasons that `cbrkit.model.apply` and `cbrkit.model.replan` write to a storage.
- `cbrkit.cycle`: Runs any sequence of retrievers, reusers, and revisers on one async engine.
- `cbrkit.indexable`: Storages for persistent indexes and retained cases (in memory, pgvector, sqlite-vec, zvec), the SQL ones with a required `scope` of the rows they reach.
  The host keeps the backend and grants `reader(scope=...)` for queries or `writer(scope=...)` for changes.
  Both views bind `retriever(search=..., limit=...)` to the same rows as key lookups, and `narrow` intersects scopes.
- `cbrkit.spec`: Declarative, serializable specifications of the measure and the phases of a case base, inferred by heuristics and refined by a language model.
- `cbrkit.system`: A CBR system built from a specification, its operations as typed functions for agents, served over REST and MCP, which parse keys once into the `key_type` (`int`, `str`, or `UUID`) that every storage declares.
- `cbrkit.eval`: Retrieval metrics such as precision, recall, and nDCG as typed objects.
- `cbrkit.model`, `cbrkit.typing`, `cbrkit.errors`, `cbrkit.helpers`, `cbrkit.schema`: Result models, the protocols and records (`Case`, `Patch`, `Add`, `Update`, `Remove`) for custom functions, exceptions, helpers, and the serialized forms of all functions as immutable `Family` sets of dataclasses.
  A `Family` is an immutable set of serializable dataclasses that share a `kind` tag, which validates and serializes its members by that tag and builds the JSON Schema offering all of them.
  The kind of a member is the name of its class in snake case (`GeometricMean` is `geometric_mean`, `BM25` is `bm25`), so classes declare no tag and renaming a class changes its kind.

Classes use CapWords names with all-caps acronyms (`Levenshtein`, `HTTP`, `BM25`), and functions use snake_case.
Functions with effects, such as storages, embedders, language models and rerankers, are asynchronous, while measures and adaptations are synchronous and pure.
Every name is exported by its package (`cbrkit.retrieve.rerank.HTTP`), which is its documented path.

## Installation

```shell
pip install cbrkit
pip install 'cbrkit[EXTRA,...]'
```

The core needs no extra, the optional dependencies are grouped as follows (`all` installs every one):

- **Entry points:** `cli` (command line), `api` (REST API), `mcp` (MCP server)
- **Language and embedding models:** `pydantic-ai` (every provider of Pydantic AI), `http` (rerank endpoints)
- **Text and embeddings:** `bm25`, `transformers` (Sentence Transformers with PyTorch)
- **Graphs:** `bpmn` (BPMN 2.0 documents), `graphs` (NetworkX and rustworkx), `graphviz`
- **Data:** `fastexcel` (xlsx), `sql` (SQLAlchemy, also the `SQLiteStore` of embeddings), `pgvector` (PostgreSQL 17 or newer), `sqlite-vec`, `zvec`

Names that need an extra, such as `cbrkit.sim.embed.SentenceTransformers`, are imported on first access, so `import cbrkit` stays fast, and a missing extra raises an `AttributeError` that names it when the name is read from its module (`cbrkit.sim.embed.SentenceTransformers`), while a `from` import raises the plain `ImportError`.

## Quickstart: Library

A similarity measure compares a case and a query, `AttributeValue` applies one per attribute and aggregates them, and a retriever ranks the cases of a case base:

```pycon
>>> import cbrkit
>>> casebase = cbrkit.io.load("data/cars-1k.csv")
>>> measure = cbrkit.sim.AttributeValue(
...     attributes={
...         "price": cbrkit.sim.numbers.Linear(max_distance=100000),
...         "year": cbrkit.sim.numbers.Linear(max_distance=50),
...         "manufacturer": cbrkit.sim.strings.Levenshtein(),
...     },
...     aggregator=cbrkit.sim.Aggregator(weights={"price": 2}),
... )
>>> retriever = cbrkit.retrieve.Retriever(measure=measure, limit=3)
>>> query = {"price": 10000, "year": 2010, "manufacturer": "audi"}
>>> result = cbrkit.cycle.run_query_sync(casebase, query, retriever)
>>> result.ranking
(990, 526, 496)
>>> result.similarities[990]
AttributeValueSim(value=0.99959, similarities=frozendict({'price': 0.99918, 'year': 1.0, 'manufacturer': 1.0}))

```

Custom measures are plain functions `f(case, query)`, and a function with a `batch` method scores a list of pairs at once (see `cbrkit.typing.BatchPairFunc` and `cbrkit.helpers.BatchFunc`).
The numeric, date, string and generic measures score whole columns with numpy and rapidfuzz, and a `cbrkit.parallel.Parallel` executor spreads large case bases over processes (see `cbrkit.retrieve`).
The other phases follow the same protocol, so `cbrkit.cycle.run_query_sync(storage, query, retriever, reuser, reviser)` runs the cycle up to the solutions in order (see `cbrkit.cycle`).

`run_query_sync` is `cbrkit.aio.run_sync` around `run_query`, the engine that applications with an event loop await.
Effects are asynchronous and pure functions are synchronous: every function of the cycle and every embedding, generation, and rerank function is a coroutine function that the engine awaits, while measures and adaptations are plain functions that the pure phases run in a worker thread, from which measures that embed or generate wait for their models with `cbrkit.aio.run_sync` (see `cbrkit.aio`).
Retrieved cases solve other problems, so a reuser adapts them to the query and proposes the best solution, or as many as its `limit` keeps.
A retainer plans the changes that store the solutions of a run, and `cbrkit.model.replan` applies them to a storage as one mutation, planned again if the storage changed in between, and returns the changes with their reasons:

```pycon
>>> storage = cbrkit.indexable.InMemory(casebase, key_type=int)
>>> reuser = cbrkit.reuse.Reuser(adaptation=lambda case, query: {**case, **query}, measure=measure)
>>> retainer = cbrkit.retain.Retainer(measure=measure)
>>> result = cbrkit.cycle.run_query_sync(storage, query, retriever, reuser)
>>> batch = cbrkit.typing.Batch(result.casebase, result.query)
>>> changes = cbrkit.aio.run_sync(cbrkit.model.replan(retainer.plan, storage, [batch]))
>>> [(change.op, change.key) for change in changes.items]
[('add', 999)]

```

Maintenance reviews the whole case base outside the cycle and plans its changes purely, which `cbrkit.model.replan(maintainer.plan, storage)` applies (see `cbrkit.maintain`).
Storages apply a `cbrkit.typing.Patch` as one mutation, and `cbrkit.indexable` exports the helpers that plan it for storages of your own.

Cases and queries are always of the same type, and any value is its own problem and solution.
`cbrkit.typing.Case` splits a case into a problem and a solution, and a query into a problem without a solution:
retrievers and retainers compare the problems, reusers reuse the adapted solution for the problem of the query, and revisers assess the whole case.

## Quickstart: Processes as Cases

A BPMN 2.0 process is a case like any other (`bpmn` extra): a folder of `.bpmn` files is a case base of graphs (`cbrkit.io`), and `cbrkit.spec.infer` configures the similarity for it.
The graph keeps what a process means: element types in the BPMN hierarchy, names, lanes and pools, the kinds of event definitions (`event`, a tuple such as `("message", "timer")`), the `agent` of a task, gateway kinds and directions, loop characteristics, and the conditions and direction of the sequence flows.
`cbrkit.sim.graphs.bpmn.measure` compares them: events map only to events, activities to activities, and gateways to gateways (`SameBpmnFamily`), `QAP` maps processes of up to about ten activities exactly and `LAP` larger ones approximately, which bounds the cost of every comparison (`bpmn.MAX_PAIRS`), so a flow only matches a flow of the same direction between mapped elements, and the condition of a flow, the event kinds, and the agents weigh in:

```pycon
>>> from cbrkit.model.graph import BpmnGraph, from_bpmn, parse_bpmn
>>> from cbrkit.sim.graphs import bpmn
>>> def process(event: str, agent: str, condition: str) -> BpmnGraph:
...     return from_bpmn(parse_bpmn(f"""
...         <definitions xmlns="http://www.omg.org/spec/BPMN/20100524/MODEL">
...           <process id="p">
...             <startEvent id="s">{event}</startEvent>
...             <task id="t" name="Check order" agent="{agent}"/>
...             <endEvent id="e"/>
...             <sequenceFlow id="f1" sourceRef="s" targetRef="t"/>
...             <sequenceFlow id="f2" sourceRef="t" targetRef="e"><conditionExpression>{condition}</conditionExpression></sequenceFlow>
...           </process>
...         </definitions>"""))
>>> timer, message = "<timerEventDefinition/>", "<messageEventDefinition/>"
>>> processes = {"timer": process(timer, "checker", "ok"), "message": process(message, "checker", "ok"), "other": process(message, "reviewer", "failed")}
>>> wanted = process(timer, "checker", "ok")
>>> ranked = cbrkit.cycle.run_query_sync(processes, wanted, cbrkit.retrieve.Retriever(measure=bpmn.measure()))
>>> ranked.ranking
('timer', 'message', 'other')

```

`cbrkit.model.graph.bpmn_document` and `render_bpmn` write a retrieved graph back as BPMN XML, so a case is also an executable process, which [exar](https://github.com/wi2trier/exar) runs, checks for conformance, and retains.

## Quickstart: Specification and Command Line

`cbrkit.spec` infers a serializable configuration from the case base, which applications keep as a sidecar file next to it and edit by hand or with a language model:

```pycon
>>> from cbrkit import spec
>>> source = cbrkit.io.detect("data/cars-1k.csv")
>>> config = spec.infer(cbrkit.io.load("data/cars-1k.csv", source), source)
>>> config.measure.attributes["price"]
Linear(max_distance=12808.8, min_distance=0.0)
>>> cbrkit.cycle.run_query_sync(casebase, query, config.retrieve).ranking[:3]
(990, 526, 496)
>>> cbrkit.cycle.run_query_sync(casebase, query, config.retrieve, config.reuse).ranking
(990,)

```

The sidecar `<name>.cbrkit.json` is UTF-8 JSON with sorted keys that editors validate through an optional `$schema` key.
It is one of the companions beside a case base, together with the embedding cache `<name>.cbrkit.sqlite`, which hosts derive with `cbrkit.io.companion` and recognize with `cbrkit.io.subject` instead of spelling the names themselves.
`cbrkit.io.is_casebase` tells which files and folders may be case bases.
Hosts that let users edit the sidecar offer the measures of `spec.leaves()` and record the changed decisions with `spec.mark_user`, so a later refinement by a language model keeps them.
Given the saved sidecar, `spec.infer` returns it as it is or adds inferred decisions for new elements, and `spec.refine` refines it by a language model.
Each section of the sidecar configures a phase of the cycle with the same fields as its Python class.
Retrieval, reuse, retain, and maintenance inherit the problem measure unless the section supplies its own.
Revision always declares its own measure of solution quality.
Custom measures serialize like built-in ones once they are `cbrkit.schema.serializable` and the sidecar is read with `cbrkit.schema.extend(spec.Config, Family("measure", (MyMeasure,)))`.

Applications can load user files in memory with `cbrkit.system.load` and create a system with `System.from_loaded`.
For untrusted workbooks, pass a memory-limited process pool as `executor` to `load` so it decodes xlsx files there on cache misses.
The host can cap request costs with `cbrkit.spec.Limits`, supply its own embedders and language models, and share loaded cases and their embeddings through a `cbrkit.system.CaseBaseCache`.
The `Loaded` record holds the cases, the schema of their queries, and the system for as long as it is cached.
A `System` needs no specification for cases of your own: `System(storage=..., retriever=..., retainer=cbrkit.retain.Retainer(measure=..., duplicate=0.95, partition=lambda run: run.solution.passed))` returns typed outcomes whose hits hold your records, and the `partition` keeps passed and failed runs of the same task from replacing each other.
Retrievers that search their own storage declare `searches_storage = True`, so the system reads only the hits with `get_cases`.
`Fuse` and `Blend` propagate this capability when every retriever searches its own storage.

The `cli` extra runs the same steps without code, every command reads a JSON request (inline, `@file`, or `-` for stdin) and prints its outcome as JSON:

```shell
cbrkit infer data/cars-1k.csv          # writes data/cars-1k.csv.cbrkit.json
cbrkit describe data/cars-1k.csv        # attributes, measures, weights, values, and ranges
cbrkit retrieve data/cars-1k.csv '{"query": {"price": 20000, "fuel": "gas"}, "limit": 3, "explain": true}'
cbrkit retain data/cars-1k.csv @request.json  # request dry_run to review a plan
cbrkit maintain data/cars-1k.csv '{"dry_run": true}'
cbrkit schema                           # JSON Schema of the sidecar file
```

Optional sections of the sidecar enable reuse, revise, retain, and maintenance, and name the Pydantic AI models of embedders and language models, see `cbrkit.spec`.
`cbrkit.spec.providers` binds these names with the `pydantic-ai` extra, and hosts pass their own functions by name instead, see `cbrkit.system`.
Operations that the sidecar does not enable fail with exit code 1.
A single file of a writable format is written in place by `retain` and `maintain`, and a folder is a read-only snapshot, which enables neither, so changes to it need a writable storage supplied by the host.
A query leaves out attributes whose values are blank (null, empty, or whitespace text, also in nested records), refuses unknown ones naming them, and refuses a query of records with no attribute left, each pointing to `describe`.

## Quickstart: Serving over REST and MCP

The operations of a system are plain typed async functions of `cbrkit.system.operations`, so the REST API, the MCP server, the command line, and the toolsets of agents offer the same names, descriptions, schemas, and behavior:

```shell
CBRKIT_TOKEN=secret cbrkit serve data/cars-1k.csv   # REST at http://127.0.0.1:8000, MCP at /mcp
cbrkit serve data/cars-1k.csv --insecure --no-mcp   # without a token and without MCP, for local tests
CBRKIT_TOKEN=secret cbrkit serve data/cars-1k.csv --host 0.0.0.0 --allowed-host cbr.example.com
cbrkit mcp data/cars-1k.csv                         # MCP over stdio for local agents
```

An operation declares its `effect`, either `read` or `write`.
An enforced dry run only reads.
For SQL tables owned by the host, pass `storage.reader(scope=predicate)` to readers and `storage.writer(scope=predicate)` to writers.
Search, lookup and replacement use the same scope, and narrowing it can only remove rows.

Requests only carry cases, queries, keys and numbers, never paths or code, and every change of the case base is planned on the server from the sidecar.
`cbrkit infer` adds a `retain` section for formats that can be exported.
`serve` requires a token even for read-only case bases on loopback unless you explicitly pass `--insecure`.
`CBRKIT_TOKEN` keeps the token out of the process list.
Without the `mcp` extra, pass `--no-mcp`.
Requests are only accepted for loopback addresses unless `--allowed-host` names the host, such as that of a reverse proxy.
`cbrkit.system` describes the routes, tools, status codes and security defaults, and `cbrkit.system.api.app` returns the ASGI app to compose with your own application, which likewise needs a token or explicit `insecure=True`, see [examples/cars_system.py](https://github.com/wi2trier/cbrkit/blob/main/examples/cars_system.py).

## Logging

CBRkit logs through the module loggers of the `logging` module and configures no handler, so enable it in your application:

```python
import logging

logging.basicConfig(level=logging.INFO)
logging.getLogger("cbrkit.cycle").setLevel(logging.DEBUG)
```

## Roadmap

### Next

- Release 2.0 and mark it as stable once Hivegent runs on it.
- Publish the JSON Schema of specifications (`cbrkit schema`) at a stable versioned URL, register it in SchemaStore for `*.cbrkit.json`, and let `infer` set it as the `$schema` of new specifications.

### Later

- Replace the lazy exports with `lazy from` imports and the first-party `frozendict` with the builtin once Python 3.15 is the minimum.
- Let `spec.mark_user` keep the reason given by a client.
