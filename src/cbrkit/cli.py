"""Command line of cbrkit, requires the `cli` extra.

`cbrkit infer` writes the sidecar of a case base, and every operation of `cbrkit.system.operations`
is a command that reads a request as JSON and prints the response as JSON,
like the routes of `cbrkit serve` and the tools of `cbrkit mcp`.
The documentation build renders the reference of every command below.

.. include:: ../../cli.md
"""

import sys
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Any

from pydantic import ValidationError
from pydantic_core import to_json

from ._lazy import EXTRAS
from .aio import run_sync
from .errors import Error, MissingExtra
from .io import companion, detect, load
from .spec import Config, read, write
from .spec import infer as infer_config
from .system import OPERATIONS, Definition, System

with EXTRAS.hint("The cbrkit command line"):
    import typer

__all__ = ["app"]

app = typer.Typer(
    name="cbrkit",
    help="Case-based reasoning over a case base configured by its sidecar file.",
    no_args_is_help=True,
    pretty_exceptions_enable=False,
)

Casebase = Annotated[
    Path, typer.Argument(help="Case base file or folder.", exists=True)
]
ConfigPath = Annotated[
    Path | None,
    typer.Option(
        "--config", exists=True, help="Sidecar file, <casebase>.cbrkit.json by default."
    ),
]


def _fail(message: str | BaseException) -> typer.Exit:
    """Prints an error, with the notes of an exception, and exits with status 1."""
    text = "\n".join([str(message), *getattr(message, "__notes__", ())])
    typer.echo(f"Error: {text}", err=True)

    return typer.Exit(1)


@contextmanager
def _installed(feature: str) -> Generator[None]:
    """Fails with the extra to install if an optional dependency of the feature is missing."""
    try:
        with EXTRAS.hint(feature):
            yield
    except MissingExtra as error:
        raise _fail(error) from error


def _load(casebase: Path, config: Path | None) -> System[Any, Any]:
    sidecar = config or companion(casebase, "sidecar")

    if not sidecar.exists():
        raise _fail(
            f"{sidecar} does not exist, write it with `cbrkit infer {casebase}`"
        )

    try:
        return System.from_path(casebase, sidecar)
    except (OSError, ValidationError, Error) as error:
        raise _fail(error) from error


def _read(request: str) -> str:
    if request == "-":
        return sys.stdin.read()

    if request.startswith("@"):
        return Path(request[1:]).read_text()

    return request


def _command(definition: Definition) -> Callable[..., None]:
    def command(
        casebase: Casebase,
        request: Annotated[
            str,
            typer.Argument(
                help="Request as JSON, @file to read a file, or - for stdin."
            ),
        ] = "{}",
        config: ConfigPath = None,
    ) -> None:
        try:
            system = _load(casebase, config)

            operation = definition.bind(system)
            arguments = operation.request.model_validate_json(_read(request))
            response = run_sync(operation.run(arguments))
        except (OSError, UnicodeDecodeError, ValidationError, Error) as error:
            raise _fail(error) from error

        typer.echo(response.model_dump_json(indent=2))

    return command


for _definition in OPERATIONS:
    app.command(name=_definition.name, help=_definition.description)(
        _command(_definition)
    )


@app.command()
def infer(
    casebase: Casebase,
    key_column: Annotated[
        str | None,
        typer.Option(help="Column or field keying the records, positions by default."),
    ] = None,
    embedder: Annotated[
        str | None,
        typer.Option(help="Embedder name for long texts, see the providers section."),
    ] = None,
    samples: Annotated[int, typer.Option(help="Sample values kept per element.")] = 20,
) -> None:
    """Infers the measure of a case base and writes or merges its sidecar file."""
    try:
        path = companion(casebase, "sidecar")
        saved = read(path) if path.exists() else None

        # a saved source stays unless the user names a key column
        if saved is not None and key_column is None:
            source, given = saved.source, None
        else:
            source = given = detect(casebase, key_column=key_column)

        config = infer_config(
            load(casebase, source),
            given,
            saved,
            embedder=embedder,
            samples=samples,
        )

        if config != saved:
            write(path, config)
    except (OSError, ValidationError, Error) as error:
        raise _fail(error) from error

    typer.echo(path)


@app.command()
def schema(
    output: Annotated[
        Path | None, typer.Option(help="File to write, stdout by default.")
    ] = None,
) -> None:
    """Prints the JSON Schema of sidecar files."""
    schema = to_json(Config.model_json_schema(), indent=2).decode()

    if output is None:
        typer.echo(schema)
    else:
        output.write_text(schema)


@app.command()
def serve(
    casebase: Casebase,
    config: ConfigPath = None,
    host: Annotated[str, typer.Option(help="Address to bind.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port to bind.")] = 8000,
    token: Annotated[
        str | None,
        typer.Option(
            envvar="CBRKIT_TOKEN",
            help="Bearer token required by every request, best given as CBRKIT_TOKEN to keep it out of the process list.",
        ),
    ] = None,
    max_body: Annotated[int, typer.Option(help="Largest request body in bytes.")] = 1
    << 20,
    mcp: Annotated[
        bool, typer.Option(help="Serve MCP at /mcp, requires the mcp extra.")
    ] = True,
    allowed_host: Annotated[
        list[str] | None,
        typer.Option(
            help="Host name besides the loopback addresses that requests may use, such as that of a reverse proxy, any for a public address by default."
        ),
    ] = None,
    insecure: Annotated[
        bool,
        typer.Option(
            help="Allow a public address or write operations without a token."
        ),
    ] = False,
    max_concurrent: Annotated[
        int,
        typer.Option(help="Most requests that run operations at once, others wait."),
    ] = 32,
) -> None:
    """Serves the operations over REST and MCP, requires the api extra."""
    with _installed("cbrkit serve"):
        import uvicorn

        from .system.api import app as api
        from .system.api import loopback

    system = _load(casebase, config)

    # An empty token would accept the bare `Bearer ` header, so it is none.
    token = token or None

    if token is None and not insecure and not loopback(host):
        raise _fail("a public address needs --token or --insecure")

    with _installed("The MCP server of `cbrkit serve` (disable it with --no-mcp)"):
        try:
            application = api(
                system,
                token,
                max_body,
                allowed_host or [host if loopback(host) else "*"],
                mcp,
                insecure,
                max_concurrent,
            )
        except ValueError as error:
            raise _fail(error) from error

    uvicorn.run(application, host=host, port=port)


@app.command("mcp")
def mcp_stdio(casebase: Casebase, config: ConfigPath = None) -> None:
    """Serves the operations as MCP tools over stdio, requires the mcp extra."""
    with _installed("cbrkit mcp"):
        from .system.mcp import server

    server(_load(casebase, config)).run(show_banner=False)
