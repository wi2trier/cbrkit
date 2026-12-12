"""REST API of a system, one `POST /<operation>` route per function of `cbrkit.system.operations`.

`GET /config` serves the specification of the system, `GET /health` and the documentation answer without a token.

Requires the `api` extra, and the `mcp` extra to mount the MCP server at `/mcp`.
Requests carry only cases, queries, keys and numbers, so a client can never name a file or code.
Invalid requests give 422, refused requests 400, retain and maintenance runs that lost every race against other writers 409,
and failures 500 without details.
Operations that the specification does not enable, or that write a read-only storage, have no route.

Example:
    >>> import uvicorn  # doctest: +SKIP
    >>> uvicorn.run(app(System.from_path("cases.csv"), token="secret"))  # doctest: +SKIP
"""

import asyncio
import inspect
import ipaddress
import secrets
from collections.abc import Awaitable, Callable, Collection, Sequence
from dataclasses import dataclass
from importlib.metadata import version
from typing import Any

from pydantic import BaseModel

from .._lazy import EXTRAS
from .._shared.docstrings import with_signature
from ..errors import Conflict, Refused
from ..spec import Config
from ._operations import Operation, operations
from .core import System

with EXTRAS.hint("cbrkit.system.api"):
    from fastapi import APIRouter, FastAPI, Request
    from fastapi.responses import JSONResponse, Response
    from starlette.datastructures import Headers
    from starlette.middleware.body_limit import RequestBodyLimitMiddleware
    from starlette.middleware.trustedhost import TrustedHostMiddleware
    from starlette.responses import PlainTextResponse
    from starlette.types import ASGIApp, Receive, Scope, Send

__all__ = ["app", "loopback", "router"]

# Only these and the allowed hosts may be named by the Host header, which keeps DNS rebinding away from a local server.
_LOOPBACK = ("localhost", "127.0.0.1", "[::1]")


def loopback(host: str) -> bool:
    """Whether a host name or address is that of the loopback interface, with or without brackets or a trailing dot.

    Examples:
        >>> [loopback(host) for host in ("127.0.0.2", "[::1]", "localhost.", "example.com")]
        [True, True, True, False]
    """
    name = host.strip("[]").rstrip(".").lower()

    try:
        return ipaddress.ip_address(name).is_loopback
    except ValueError:
        return name == "localhost"


@dataclass(slots=True, frozen=True)
class _Bearer:
    """Requires a bearer token on every request except those of the public paths."""

    app: ASGIApp
    token: str
    public: Collection[str]

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["path"] not in self.public:
            given = Headers(scope=scope).get("authorization", "").encode()

            if not secrets.compare_digest(given, f"Bearer {self.token}".encode()):
                response = PlainTextResponse(
                    "Unauthorized", 401, headers={"WWW-Authenticate": "Bearer"}
                )
                await response(scope, receive, send)
                return

        await self.app(scope, receive, send)


@dataclass(slots=True, frozen=True)
class _Limit:
    """Lets only as many requests that run operations at once as there are slots, the others wait for one.

    A request takes its slot before its body is read, so the waiting ones buffer nothing,
    and the body limit in front of it bounds what a running one reads.
    """

    app: ASGIApp
    slots: asyncio.Semaphore

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        # the stream that an MCP client holds open for notifications is a GET and runs no operation
        if scope["type"] == "http" and scope["method"] == "POST":
            async with self.slots:
                await self.app(scope, receive, send)
        else:
            await self.app(scope, receive, send)


def _endpoint(operation: Operation) -> Callable[[BaseModel], Awaitable[Response]]:
    """Runs an operation for a request model of its parameters, which FastAPI reads as the body."""

    async def endpoint(body: BaseModel) -> Response:
        outcome = await operation.run(body)

        # a response skips the validation against the model, which only documents it
        return Response(outcome.model_dump_json(), media_type="application/json")

    # A read-only request that needs no argument may come without a body, like on the command line.
    # Others need a JSON body, whose content type a browser only sends cross-site after a preflight.
    optional = operation.read_only and not any(
        field.is_required() for field in operation.request.model_fields.values()
    )
    parameter = inspect.Parameter(
        "body",
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        default=operation.request() if optional else inspect.Parameter.empty,
        annotation=operation.request,
    )

    return with_signature(endpoint, inspect.Signature([parameter]))


def router(system: System[Any, Any]) -> APIRouter:
    """The routes of the operations that the specification of a system enables.

    Args:
        system: The system that runs the operations.
    """
    routes = APIRouter()

    for operation in operations(system):
        routes.add_api_route(
            f"/{operation.name}",
            _endpoint(operation),
            methods=["POST"],
            response_model=operation.returns,
            operation_id=operation.name,
            summary=operation.summary,
            description=operation.description,
            tags=["read" if operation.read_only else "write"],
        )

    return routes


async def _refused(request: Request, error: Exception) -> JSONResponse:
    return JSONResponse({"detail": str(error)}, status_code=400)


async def _conflict(request: Request, error: Exception) -> JSONResponse:
    return JSONResponse({"detail": str(error)}, status_code=409)


def app(
    system: System[Any, Any],
    token: str | None = None,
    max_body: int = 1 << 20,
    allowed_hosts: Sequence[str] = (),
    mcp: bool = False,
    insecure: bool = False,
    max_concurrent: int = 32,
) -> FastAPI:
    """A REST API, and optionally an MCP server at `/mcp`, for a system.

    Every request with a body needs the content type `application/json`, which FastAPI enforces,
    and only read-only operations take a request without a body,
    so a web page of another origin cannot run an operation that writes without a preflight that the API does not answer.

    Args:
        system: The system that runs the operations.
        token: Bearer token required by every request except `GET /health` and the documentation, none if None.
        max_body: Largest request body in bytes.
        allowed_hosts: Host names that the Host header may hold besides `localhost`, `127.0.0.1`, and `[::1]`,
            such as those of a reverse proxy, `*.example.com` for its subdomains, or `["*"]` for any.
        mcp: Mount the MCP server of `cbrkit.system.mcp` at `/mcp`, which requires the `mcp` extra.
        insecure: Serve operations that write the case base without a token.
        max_concurrent: Most POST requests, which run the operations of REST and MCP, that run at once, the others wait.

    Raises:
        ValueError: If the token is empty, the system has operations that write the case base, but there is neither a token nor `insecure`,
            an allowed host holds a wildcard other than a leading `*.` or a lone `*`, or `max_concurrent` is below one.
    """
    if max_concurrent < 1:
        raise ValueError("At least one request must be allowed to run")

    if token == "":
        raise ValueError("The bearer token must not be empty")

    # the middleware checks its patterns only on the first request, as assertions
    if invalid := [
        host for host in allowed_hosts if host != "*" and "*" in host.removeprefix("*.")
    ]:
        raise ValueError(
            f"An allowed host has a wildcard only as a leading `*.` or as `*` alone, not {invalid}"
        )

    if (
        token is None
        and not insecure
        and not all(operation.read_only for operation in operations(system))
    ):
        raise ValueError("Write operations need a token or insecure")

    mcp_app = None

    if mcp:
        from .mcp import server

        mcp_app = server(system).http_app(path="/")

    api = FastAPI(
        strict_content_type=True,
        title="cbrkit",
        description="Case-based reasoning over the configured case base.",
        version=version("cbrkit"),
        lifespan=mcp_app.lifespan if mcp_app is not None else None,
    )
    api.include_router(router(system))
    api.add_api_route("/health", lambda: {"status": "ok"}, methods=["GET"])
    api.add_api_route(
        "/config",
        lambda: system.specification,
        methods=["GET"],
        response_model=Config,
        summary="The specification of the case base",
        description="The specification that every operation follows,"
        " with the language models of the providers that produce the results.",
    )
    api.add_exception_handler(Refused, _refused)
    api.add_exception_handler(Conflict, _conflict)

    if mcp_app is not None:
        api.mount("/mcp", mcp_app)

    api.add_middleware(_Limit, slots=asyncio.Semaphore(max_concurrent))
    api.add_middleware(RequestBodyLimitMiddleware, max_body_size=max_body)
    api.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=[*_LOOPBACK, *allowed_hosts],
        www_redirect=False,
    )

    if token is not None:
        urls = (
            api.docs_url,
            api.redoc_url,
            api.openapi_url,
            api.swagger_ui_oauth2_redirect_url,
        )
        public = {"/health", *(url for url in urls if url is not None)}
        api.add_middleware(_Bearer, token=token, public=public)

    return api
