"""REST API of a system, in process without any network."""

import asyncio

import pytest

import cbrkit
from cbrkit import spec
from cbrkit.errors import Refused
from cbrkit.system import System

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient
from starlette.types import Message

from cbrkit.system.api import _Limit, app

CASES = {0: {"price": 10.0, "fuel": "petrol"}, 1: {"price": 20.0, "fuel": "diesel"}}


MEASURE = spec.infer(CASES, cbrkit.io.Source(format="csv")).measure


def client(token: str | None = None, **sections) -> TestClient:
    config = spec.infer(CASES, cbrkit.io.Source(format="csv")).model_copy(
        update=sections
    )

    return TestClient(
        app(
            System.from_config(config, cbrkit.indexable.InMemory(CASES, key_type=int)),
            token=token,
            max_body=200,
            insecure=token is None,
        ),
        base_url="http://localhost",
        raise_server_exceptions=False,
    )


def test_writes_need_a_token_and_a_json_body():
    with pytest.raises(ValueError, match="token"):
        client(token="")

    with pytest.raises(ValueError, match="token"):
        app(
            System.from_config(
                spec.infer(CASES, cbrkit.io.Source(format="csv")),
                cbrkit.indexable.InMemory(CASES, key_type=int),
            )
        )

    api = client(maintain=cbrkit.maintain.Maintainer(measure=MEASURE))

    # what a page of another origin sends without a preflight
    assert api.post("/maintain").status_code == 422
    assert (
        api.post(
            "/maintain", content=b"{}", headers={"Content-Type": "text/plain"}
        ).status_code
        == 422
    )
    assert api.post("/maintain", json={"dry_run": True}).status_code == 200
    assert api.post("/describe").status_code == 200


def test_routes_follow_the_specification():
    api = client(retain=None)
    schema = api.get("/openapi.json").json()
    models = schema["components"]["schemas"]
    changes = models["Changes_int_JsonValue_"]["properties"]["items"]["items"]

    assert set(models["Case"]["properties"]) == {"price", "fuel"}
    assert changes["discriminator"]["propertyName"] == "op"
    assert "key" not in models["Add_int_JsonValue_"]["required"]
    assert "/retrieve" in schema["paths"] and "/retain" not in schema["paths"]
    assert (
        api.post("/retrieve", json={"query": {"price": 19}, "limit": 1}).json()["hits"][
            0
        ]["key"]
        == 1
    )
    assert api.post("/retrieve", json={"query": {"color": "red"}}).status_code == 422
    assert api.post("/retrieve", json={"query": {}, "limit": 1000}).status_code == 422
    assert api.post("/retain", json={"query": {}, "solutions": []}).status_code == 404
    assert api.post("/retrieve", content=b"x" * 300).status_code == 413
    assert api.get("/config").json()["measure"]["kind"] == "attribute_value"


def test_graphs_are_validated_and_serialized_by_pydantic():
    graphs = {
        key: cbrkit.model.graph.from_dict({"nodes": {"x": {"type": "t", "v": v}}})
        for key, v in (("a", 1.0), ("b", 5.0))
    }
    config = spec.infer(graphs, cbrkit.io.Source(format="json", graphs=True))
    api = TestClient(
        app(
            System.from_config(config, cbrkit.indexable.InMemory(graphs, key_type=str)),
            insecure=True,
        ),
        base_url="http://localhost",
    )
    query = {"nodes": {"x": {"type": "t", "v": 4.0}}}
    hit = api.post("/retrieve", json={"query": query, "limit": 1}).json()["hits"][0]

    assert hit["key"] == "b"
    assert hit["value"] == {
        "version": 1,
        "nodes": {"x": {"type": "t", "v": 5.0}},
        "edges": {},
        "value": None,
    }


def test_token_and_hosts_are_checked():
    api = client(
        token="secret",
        retain=cbrkit.retain.Retainer(measure=MEASURE),
        limits=spec.Limits(dry_run=True),
    )
    body = {"query": {"price": 15}, "solutions": [{"price": 15, "fuel": "gas"}]}

    assert api.post("/retain", json=body).status_code == 401
    assert api.get("/health").status_code == 200
    response = api.post(
        "/retain", json=body, headers={"Authorization": "Bearer secret"}
    )
    changes = response.json()["changes"]
    assert (changes["applied"], changes["items"][0]["op"]) == (False, "add")
    assert (
        api.post(
            "/retrieve",
            json={"query": {}},
            headers={"Host": "evil.example", "Authorization": "Bearer secret"},
        ).status_code
        == 400
    )


@pytest.mark.parametrize(
    ("error", "status"), [(Refused("refused"), 400), (ValueError("internal"), 500)]
)
def test_only_refusals_reach_the_client(
    monkeypatch: pytest.MonkeyPatch, error: Exception, status: int
):
    def fail(*args: object) -> None:
        raise error

    monkeypatch.setattr("cbrkit.system.core.run_query", fail)
    response = client().post("/retrieve", json={"query": {"price": 1}})

    assert response.status_code == status
    assert ("internal" in response.text) is False


async def test_requests_beyond_the_limit_wait():
    running = peak = 0

    async def operation(scope, receive, send):
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.01)
        running -= 1

    async def receive() -> Message:
        return {"type": "http.request", "body": b""}

    async def send(message: Message) -> None:
        return None

    limited = _Limit(operation, asyncio.Semaphore(2))
    scope = {"type": "http", "method": "POST"}
    await asyncio.gather(*(limited(scope, receive, send) for _ in range(6)))

    assert peak == 2

    with pytest.raises(ValueError, match="one request"):
        app(
            System.from_config(
                spec.infer(CASES, cbrkit.io.Source(format="csv")),
                cbrkit.indexable.InMemory(CASES, key_type=int),
            ),
            insecure=True,
            max_concurrent=0,
        )


def test_hosts_docs_and_missing_bodies():
    api = client(token="secret")
    system = System.from_config(
        spec.infer(CASES, cbrkit.io.Source(format="csv")),
        cbrkit.indexable.InMemory(CASES, key_type=int),
    )
    with pytest.raises(ValueError, match="token"):
        app(system)

    proxied = TestClient(
        app(system, allowed_hosts=["proxy.example"], insecure=True),
        base_url="http://proxy.example",
    )

    assert api.get("/docs").status_code == api.get("/openapi.json").status_code == 200
    assert api.post("/describe").status_code == 401
    assert (
        api.post("/describe", headers={"Authorization": "Bearer secret"}).status_code
        == 200
    )
    assert proxied.get("/health").status_code == 200

    with pytest.raises(ValueError, match="wildcard"):
        app(system, allowed_hosts=["proxy.*"], insecure=True)

    for host, status in (
        ("127.0.0.1:8000", 200),
        ("[::1]:8000", 200),
        ("localhost", 200),
        ("proxy.example", 400),
    ):
        assert api.get("/health", headers={"Host": host}).status_code == status
