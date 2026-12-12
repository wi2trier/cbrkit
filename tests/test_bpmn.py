import json
import pickle
from dataclasses import replace

import pydantic_core
import pytest

import cbrkit
from cbrkit.helpers import frozendict

pytest.importorskip("xsdata")

from cbrkit.model.graph import (
    BpmnGraph,
    bpmn_document,
    from_bpmn,
    from_json,
    parse_bpmn,
    render_bpmn,
)
from cbrkit.sim.graphs.bpmn import measure

BPMN = """<?xml version="1.0" encoding="UTF-8"?>
<definitions xmlns="http://www.omg.org/spec/BPMN/20100524/MODEL"
    xmlns:camunda="http://camunda.org/schema/1.0/bpmn" targetNamespace="urn:test">
  <collaboration id="c">
    <participant id="shop" name="Shop" processRef="order" />
    <participant id="customer" name="Customer" />
    <messageFlow id="m" sourceRef="customer" targetRef="paid" />
  </collaboration>
  <process id="order">
    <laneSet id="ls">
      <lane id="l" name="Sales">
        <flowNodeRef>start</flowNodeRef>
        <flowNodeRef>check</flowNodeRef>
      </lane>
    </laneSet>
    <startEvent id="start" name="Order received" />
    <dataObjectReference id="data" name="Order" />
    <userTask id="check" name="Check order" camunda:assignee="ann">
      <property id="input" />
      <dataInputAssociation id="in">
        <sourceRef>data</sourceRef>
        <targetRef>input</targetRef>
      </dataInputAssociation>
      <dataOutputAssociation id="out">
        <targetRef>data</targetRef>
      </dataOutputAssociation>
    </userTask>
    <boundaryEvent id="late" attachedToRef="check">
      <timerEventDefinition id="td"><timeDuration>PT1H</timeDuration></timerEventDefinition>
    </boundaryEvent>
    <subProcess id="ship" name="Ship">
      <intermediateCatchEvent id="paid">
        <messageEventDefinition messageRef="payment" />
      </intermediateCatchEvent>
    </subProcess>
    <sequenceFlow id="f1" sourceRef="start" targetRef="check" />
    <sequenceFlow id="f2" sourceRef="check" targetRef="ship">
      <conditionExpression language="python">paid</conditionExpression>
    </sequenceFlow>
  </process>
</definitions>
"""


def test_bpmn_details() -> None:
    g = from_bpmn(parse_bpmn(BPMN))

    assert g.nodes["late"].value["event"] == ("timer",)
    assert g.nodes["late"].value["timeDuration"] == "PT1H"
    assert g.nodes["paid"].value["event"] == ("message",)
    assert g.nodes["paid"].value["messageRef"] == "payment"
    assert g.nodes["paid"].value["parent"] == "ship"
    assert "parent" not in g.nodes["check"].value
    assert (
        g.nodes["check"].value["{http://camunda.org/schema/1.0/bpmn}assignee"] == "ann"
    )
    assert g.edges["f2"].value["language"] == "python"
    assert (g.edges["in"].source.key, g.edges["in"].target.key) == ("data", "check")
    assert (g.edges["out"].source.key, g.edges["out"].target.key) == ("check", "data")


def test_bpmn_collaborations_flows_without_ids_and_all_details() -> None:
    g = from_bpmn(
        parse_bpmn("""
        <definitions xmlns="http://www.omg.org/spec/BPMN/20100524/MODEL">
          <collaboration id="c">
            <participant id="a" processRef="p" />
            <participant id="b" processRef="q" />
            <messageFlow sourceRef="a" targetRef="b" />
          </collaboration>
          <process id="p">
            <startEvent id="s">
              <messageEventDefinition messageRef="m" />
              <timerEventDefinition><timeDuration>PT1S</timeDuration></timerEventDefinition>
            </startEvent>
            <callActivity id="call" calledElement="q" isForCompensation="true">
              <multiInstanceLoopCharacteristics isSequential="true">
                <loopCardinality>3</loopCardinality>
              </multiInstanceLoopCharacteristics>
            </callActivity>
            <sequenceFlow sourceRef="s" targetRef="call" />
            <sequenceFlow sourceRef="call" targetRef="s" />
          </process>
          <process id="q" />
        </definitions>
        """)
    )

    assert (g.edges["a-b-2"].source.key, g.edges["a-b-2"].target.key) == ("a", "b")
    assert len(g.edges) == 3 and g.nodes["a"].value["type"] == "participant"
    assert g.nodes["s"].value["event"] == ("message", "timer")
    assert (
        g.nodes["s"].value["0.messageRef"],
        g.nodes["s"].value["1.timeDuration"],
    ) == ("m", "PT1S")
    assert g.nodes["call"].value["loop"] == "multiInstance"
    assert g.nodes["call"].value["loopCardinality"] == "3"
    assert g.nodes["call"].value["calledElement"] == "q"
    assert g.nodes["call"].value["isForCompensation"] == "true"
    assert from_bpmn(parse_bpmn(render_bpmn(bpmn_document(g)))) == g


def test_bpmn_round_trip() -> None:
    g = from_bpmn(parse_bpmn(BPMN))
    written = from_bpmn(parse_bpmn(render_bpmn(bpmn_document(g))))

    assert written == g
    assert bpmn_document(written) == bpmn_document(g)
    assert bpmn_document(pickle.loads(pickle.dumps(g))) == bpmn_document(g)
    assert cbrkit.model.graph.to_dict(written) == cbrkit.model.graph.to_dict(g)


def test_bpmn_write_needs_document() -> None:
    g = from_bpmn(parse_bpmn(BPMN))
    check = replace(
        g.nodes["check"], value=frozendict(g.nodes["check"].value, name="Ship")
    )
    changed = replace(g, nodes=frozendict(g.nodes, check=check))
    loaded = from_json(pydantic_core.to_json(g))

    assert loaded.value == {
        "type": "definitions",
        "name": None,
        "targetNamespace": "urn:test",
    }

    for graph in (loaded, changed):
        with pytest.raises(ValueError, match="Only graphs read from BPMN"):
            bpmn_document(graph)


def process(start: str, agent: str, condition: str, order: str = "ab") -> BpmnGraph:
    return from_bpmn(
        parse_bpmn(f"""
        <definitions xmlns="http://www.omg.org/spec/BPMN/20100524/MODEL">
          <process id="p">
            <startEvent id="s">{start}</startEvent>
            <task id="a" name="Check" agent="{agent}" />
            <task id="b" name="Ship" />
            <sequenceFlow id="f" sourceRef="s" targetRef="a" />
            <sequenceFlow id="g" sourceRef="{order[0]}" targetRef="{order[1]}">
              <conditionExpression>{condition}</conditionExpression>
            </sequenceFlow>
          </process>
        </definitions>
        """)
    )


def test_bpmn_measure_uses_events_agents_conditions_and_direction() -> None:
    timer, message = "<timerEventDefinition />", "<messageEventDefinition />"
    query = process(timer, "checker", "ok")
    sim = measure()

    def score(case: BpmnGraph) -> float:
        return float(sim(case, query))

    assert score(query) == 1.0
    assert score(process(timer, "checker", "ok")) > max(
        score(process(message, "checker", "ok")),
        score(process(timer, "other", "ok")),
        score(process(timer, "checker", "failed")),
        score(process(timer, "checker", "ok", order="ba")),
    )


def test_malformed_documents_are_refused_and_graphs_are_plain_json() -> None:
    namespace = 'xmlns="http://www.omg.org/spec/BPMN/20100524/MODEL"'
    nodes = '<task id="a"/><task id="a"/>'
    unnamed = "<task/>"

    with pytest.raises(ValueError, match="no BPMN definitions"):
        parse_bpmn("<foo/>")

    for content, message in ((nodes, "Duplicate"), (unnamed, "no id")):
        document = parse_bpmn(
            f'<definitions {namespace}><process id="p">{content}</process></definitions>'
        )

        with pytest.raises(ValueError, match=message):
            from_bpmn(document)

    graph = process("<timerEventDefinition />", "checker", "ok")

    assert json.dumps(cbrkit.model.graph.to_dict(graph))


def test_build_rejects_duplicate_keys() -> None:
    a = cbrkit.model.graph.Node(key="a", value=1)
    edge = cbrkit.model.graph.Edge(key="e", value=None, source=a, target=a)

    with pytest.raises(ValueError, match="Duplicate node key 'a'"):
        cbrkit.model.graph.Graph.build([a, a], [], None)

    with pytest.raises(ValueError, match="Duplicate edge key 'e'"):
        cbrkit.model.graph.Graph.build([a], [edge, edge], None)
