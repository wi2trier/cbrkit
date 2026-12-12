"""Command line, in process without any network."""

import pytest
from pydantic_core import from_json

import cbrkit
from cbrkit import spec

pytest.importorskip("typer")

from typer.testing import CliRunner

from cbrkit.cli import app


def test_infer_then_retrieve(tmp_path):
    path = tmp_path / "cars.csv"
    path.write_text("price,fuel\n10,petrol\n20,diesel\n40,petrol\n")
    runner = CliRunner()

    assert runner.invoke(app, ["infer", str(path)]).exit_code == 0
    assert spec.read(cbrkit.io.companion(path, "sidecar")).source.format == "csv"

    result = runner.invoke(
        app, ["retrieve", str(path), '{"query": {"price": 19}, "limit": 1}']
    )
    assert result.exit_code == 0
    assert from_json(result.stdout)["hits"][0]["key"] == 1

    failed = runner.invoke(app, ["retrieve", str(path), '{"query": {"color": "red"}}'])
    assert failed.exit_code == 1

    request = tmp_path / "request.json"
    request.write_bytes(b"\xff")
    undecodable = runner.invoke(app, ["retrieve", str(path), f"@{request}"])
    assert undecodable.exit_code == 1 and not isinstance(
        undecodable.exception, UnicodeDecodeError
    )
    assert runner.invoke(app, ["retain", str(path), "{}"]).exit_code == 1
    assert runner.invoke(app, ["maintain", str(path), "{}"]).exit_code == 1


def test_serve_needs_a_token_for_write_operations(tmp_path):
    path = tmp_path / "cars.csv"
    path.write_text("price,fuel\n10,petrol\n20,diesel\n")
    config = spec.infer(cbrkit.io.load(path), cbrkit.io.detect(path))
    spec.write(
        cbrkit.io.companion(path, "sidecar"),
        config.model_copy(
            update={"retain": cbrkit.retain.Retainer(measure=config.measure)}
        ),
    )

    result = CliRunner().invoke(app, ["serve", str(path)], env={"CBRKIT_TOKEN": ""})

    assert result.exit_code == 1
    assert "Write operations need a token" in result.stderr


def test_a_missing_or_invalid_sidecar_points_to_infer(tmp_path):
    path = tmp_path / "cars.csv"
    path.write_text("price,fuel\n10,petrol\n")

    result = CliRunner().invoke(app, ["retrieve", str(path)])

    assert result.exit_code == 1
    assert "cbrkit infer" in result.stderr

    cbrkit.io.companion(path, "sidecar").write_text('{"measure": {"kind": "old"}}')
    result = CliRunner().invoke(app, ["retrieve", str(path)])

    assert result.exit_code == 1
    assert "cbrkit infer" in result.stderr


def test_infer_keeps_the_saved_key_column(tmp_path):
    path = tmp_path / "cars.csv"
    path.write_text("id,price\na,10\nb,20\n")
    runner = CliRunner()
    sidecar = cbrkit.io.companion(path, "sidecar")

    assert runner.invoke(app, ["infer", str(path), "--key-column", "id"]).exit_code == 0
    assert runner.invoke(app, ["infer", str(path)]).exit_code == 0
    assert spec.read(sidecar).source.key_column == "id"


def test_infer_keeps_a_numeric_key_column_as_integer_keys(tmp_path):
    path = tmp_path / "cars.csv"
    path.write_text("id,price\n7,10\n9,20\n")
    runner = CliRunner()

    assert runner.invoke(app, ["infer", str(path), "--key-column", "id"]).exit_code == 0

    result = runner.invoke(app, ["retrieve", str(path), '{"key": 7, "limit": 1}'])

    assert result.exit_code == 0
    assert from_json(result.stdout)["hits"][0]["key"] == 9
