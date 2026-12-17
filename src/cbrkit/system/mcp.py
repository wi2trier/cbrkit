"""MCP server of a system, one tool per function of `cbrkit.system.operations`.

Requires the `mcp` extra.
Tool names, descriptions, schemas, and annotations come from the operations,
so they match the routes of `cbrkit.system.api` and the commands of the `cbrkit` command line,
and the resource `cbrkit://config` holds the specification like `GET /config` of the REST API.
Error details are masked, except for refused operations and conflicting retain and maintenance runs.

Example:
    >>> server(System.from_path("cases.csv")).run()  # doctest: +SKIP
"""

from collections.abc import Iterable
from typing import Any

from pydantic import AnyUrl, BaseModel

from .._lazy import EXTRAS
from ..errors import Conflict, Refused
from ..spec import dumps
from ._operations import Operation, operations
from .core import System

with EXTRAS.hint("cbrkit.system.mcp"):
    from fastmcp import FastMCP
    from fastmcp.exceptions import ToolError
    from fastmcp.resources import TextResource
    from fastmcp.server.auth import StaticTokenVerifier
    from fastmcp.tools import FunctionTool, ToolResult
    from mcp_types import ToolAnnotations

__all__ = ["server"]


def _instructions[K, V](enabled: Iterable[Operation[K, V]]) -> str:
    """The instructions of a server whose tools are the enabled operations, each told by the first line of its description."""
    tools = "\n".join(
        f"- {operation.name}: {operation.summary}" for operation in enabled
    )

    return f"""\
Case-based reasoning over one case base with these tools:
{tools}
Every result but the description has the same shape: hits and the changes of a run that writes the case base with the reason of every change.
The resource cbrkit://config holds the specification with the language models that produce the results.
The input schema of every tool lists the attributes of cases and queries."""


class _OperationTool(FunctionTool):
    """Reports refused operations and conflicting runs to the client, unlike other errors, and returns the cases as stored."""

    async def run(self, arguments: dict[str, Any]) -> ToolResult:
        try:
            return await super().run(arguments)
        except (Refused, Conflict) as error:
            raise ToolError(str(error)) from error

    def convert_result(self, raw_value: BaseModel) -> ToolResult:
        # the cases are as stored, so they serialize as they are rather than as the declared model
        return ToolResult(structured_content=raw_value.model_dump(mode="json"))


def server[K, V](system: System[K, V], *, public: bool = False) -> FastMCP:
    """An MCP server with the operations that the specification of a system enables.

    Run it over stdio with `server(system).run()`,
    or use `cbrkit.system.api.app` with a token to serve MCP over HTTP.

    Args:
        system: The system that runs the operations.
        public: Explicitly allow HTTP transport when the host handles access.
    """
    enabled = operations(system)
    tools = [
        _OperationTool.from_function(
            operation.function,
            annotations=ToolAnnotations(
                read_only_hint=operation.effect == "read",
                destructive_hint=operation.destructive,
                idempotent_hint=operation.effect == "read",
                open_world_hint=False,
            ),
        )
        for operation in enabled
    ]
    # A local server accepts no HTTP credentials. The mounted API authenticates upstream.
    mcp = FastMCP(
        "cbrkit",
        auth=None if public else StaticTokenVerifier(tokens={}),
        instructions=_instructions(enabled),
        tools=tools,
        mask_error_details=True,
        strict_input_validation=True,
    )
    mcp.add_resource(
        TextResource(
            uri=AnyUrl("cbrkit://config"),
            name="config",
            description="The specification that every tool follows,"
            " with the language models of the providers that produce the results.",
            mime_type="application/json",
            text=dumps(system.specification),
        )
    )

    return mcp
