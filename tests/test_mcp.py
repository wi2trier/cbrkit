"""MCP server of a system, with an in-memory client."""

import asyncio

import pytest

import cbrkit
from cbrkit import spec
from cbrkit.system import System, operations

fastmcp = pytest.importorskip("fastmcp")

from mcp.types import TextResourceContents
from starlette.testclient import TestClient

from cbrkit.system.api import app
from cbrkit.system.mcp import server

CASES = {0: {"price": 10.0}, 1: {"price": 20.0}}


def test_tools_match_the_routes():
    config = spec.infer(CASES, cbrkit.io.Source(format="csv"))
    config = config.model_copy(
        update={
            "retain": cbrkit.retain.Retainer(measure=config.measure),
            "maintain": cbrkit.maintain.Maintainer(
                measure=config.measure, competence=0.5, remove=frozenset({"auxiliary"})
            ),
        }
    )
    system = System.from_config(config, cbrkit.indexable.InMemory(CASES, key_type=int))

    async def run():
        async with fastmcp.Client(server(system)) as client:
            tools = {tool.name: tool for tool in await client.list_tools()}
            result = await client.call_tool(
                "retrieve", {"query": {"price": 19}, "limit": 1}
            )
            config = await client.read_resource("cbrkit://config")

            return tools, result, config

    tools, result, config = asyncio.run(run())
    with TestClient(server(system).http_app(path="/mcp")) as http:
        assert http.post("/mcp").status_code == 401
        assert (
            http.post("/mcp", headers={"Authorization": "Bearer x"}).status_code == 401
        )

    with pytest.raises(ValueError, match="token"):
        app(system, mcp=True)

    api = app(system, token="secret", mcp=True)

    with TestClient(api, base_url="http://localhost") as http:
        assert http.post("/mcp/").status_code == 401
        response = http.post(
            "/mcp/",
            headers={
                "Authorization": "Bearer secret",
                "Accept": "application/json, text/event-stream",
            },
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "test", "version": "1"},
                },
            },
        )
        assert response.status_code == 200

    routes = app(system, insecure=True).openapi()["paths"]

    assert {f"/{name}" for name in tools} == set(routes) - {"/health", "/config"}
    retain, retrieve, maintain = (
        tools[name].annotations for name in ("retain", "retrieve", "maintain")
    )

    assert retain is not None and retrieve is not None and maintain is not None
    assert retain.read_only_hint is False
    assert retrieve.read_only_hint is True
    assert retain.destructive_hint is False
    assert maintain.destructive_hint is True
    assert "price" in str(tools["retrieve"].input_schema)
    assert result.structured_content is not None
    assert result.structured_content["hits"][0]["key"] == 1
    assert isinstance(config[0], TextResourceContents)
    assert spec.Config.model_validate_json(config[0].text) == system.config


def test_instructions_follow_the_enabled_tools():
    config = spec.infer(CASES, cbrkit.io.Source(format="csv")).model_copy(
        update={"retain": None}
    )
    instructions = server(
        System.from_config(config, cbrkit.indexable.InMemory(CASES, key_type=int))
    ).instructions

    assert instructions is not None and "- retrieve:" in instructions
    assert "- retain:" not in instructions and "- maintain:" not in instructions


def test_an_enforced_dry_run_leaves_every_operation_read_only():
    config = spec.infer(CASES, cbrkit.io.Source(format="csv"))
    config = config.model_copy(
        update={
            "retain": cbrkit.retain.Retainer(measure=config.measure),
            "maintain": cbrkit.maintain.Maintainer(
                measure=config.measure, competence=0.5, remove=frozenset({"auxiliary"})
            ),
            "limits": spec.Limits(dry_run=True),
        }
    )
    system = System.from_config(config, cbrkit.indexable.InMemory(CASES, key_type=int))

    assert all(
        operation.effect == "read" and not operation.destructive
        for operation in operations(system)
    )
