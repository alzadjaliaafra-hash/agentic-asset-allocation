"""Tests for graph.py. Run: python3 -m pytest -q test_graph.py"""
import asyncio
import json
import socket

import pytest

import a2a_service as S
import agents as A
import graph as G
import tool_server as TS
from standin import StandInModel
from test_agents import CASES, call_direct

FULL = ["initialize", "supervisor", "macro", "supervisor", "forecasts", "supervisor", "covariance", "supervisor",
        "construction", "supervisor", "cro", "supervisor", "cio"]


def wire(faults=()):
    model = StandInModel(faults)
    A.RUNTIME.update(get_llm=lambda: model, tools=[], call_tool=call_direct, cro_call=None, knowledge_enabled=True)
    return model


def go(coro):
    return asyncio.run(coro)


async def start(case_id, faults=()):
    wire(faults)
    graph = G.build_graph()
    config, path = await G.run_case(graph, CASES[case_id])
    return graph, config, path


@pytest.mark.parametrize("case_id", list(CASES))
def test_case_through_the_graph(case_id):
    graph, config, path = go(start(case_id))
    snap = graph.get_state(config)
    exp = CASES[case_id]["expected"]
    got = A.outcome_of(snap.values)
    assert {k: got.get(k) for k in exp} == exp
    paused = bool(snap.next)
    assert paused == exp["human_review"]
    assert (path[-1] == "PAUSED") == paused
    assert (G.get_pending_review(graph, config) is not None) == paused


def test_paths_through_the_graph():
    assert go(start("TC2"))[2] == FULL
    assert go(start("TC1"))[2] == FULL + ["PAUSED"]
    assert go(start("TC4"))[2] == ["initialize", "supervisor"]
    tc3 = go(start("TC3"))[2]
    assert tc3 == FULL[:-1] + ["construction", "supervisor", "cro", "supervisor", "cio", "PAUSED"]


def test_pause_payload_gives_the_committee_what_it_needs():
    graph, config, _ = go(start("TC6"))
    p = G.get_pending_review(graph, config)
    assert p["action_required"] == "INVESTMENT_COMMITTEE_DECISION" and p["ai_status"] == "ESCALATE"
    assert any("below the actuarial assumed rate" in r for r in p["review_reasons"])
    assert any("cryptocurrency" in r for r in p["review_reasons"])
    assert abs(sum(p["recommended_weights"].values()) - 1) < 1e-6 and "BOARD MEMO" in p["board_memo"]


@pytest.mark.parametrize("decision,final", [("APPROVE", "APPROVE"), ("approved", "APPROVE"), ("REJECT", "REJECT")])
def test_resume_completes_the_run_and_keeps_the_system_status(decision, final):
    async def run():
        graph, config, _ = await start("TC1")
        before = graph.get_state(config).values
        result = await G.resume_with_decision(graph, config, decision, "committee_chair", "Gap noted; reviewed.", True)
        return graph, config, before, result
    graph, config, before, result = go(run())
    assert result["final_status"] == final and result["ai_status"] == "ESCALATE"
    assert result["human_review_completed"] and not result["human_review_required"]
    assert result["final_weights"] == before["final_weights"]            # the committee cannot change weights
    assert result["reasoning_chain"][-1].startswith("Committee decision by committee_chair")
    assert not graph.get_state(config).next
    assert A.outcome_of(result)["final_status"] == "ESCALATE" and A.outcome_of(result)["human_review"] is True


def test_resume_does_not_rerun_the_agents():
    async def run():
        graph, config, _ = await start("TC1")
        model = A.RUNTIME["get_llm"]()
        calls, tools = model.calls, len(graph.get_state(config).values["tool_trace"])
        result = await G.resume_with_decision(graph, config, "APPROVE", "chair", "ok", True)
        return calls, model.calls, tools, len(result["tool_trace"])
    c0, c1, t0, t1 = go(run())
    assert c0 == c1 and t0 == t1


@pytest.mark.parametrize("kwargs,msg", [
    (dict(decision="APPROVE", reviewer_id="chair", notes="ok", acknowledged=False), "acknowledged=True"),
    (dict(decision="APPROVE", reviewer_id="chair", notes="  ", acknowledged=True), "Notes are required"),
    (dict(decision="APPROVE", reviewer_id="", notes="ok", acknowledged=True), "reviewer_id is required"),
    (dict(decision="MAYBE", reviewer_id="chair", notes="ok", acknowledged=True), "Decision must be one of"),
])
def test_invalid_committee_responses_are_refused_and_the_case_stays_paused(kwargs, msg):
    async def run():
        graph, config, _ = await start("TC1")
        with pytest.raises(ValueError, match=msg):
            await G.resume_with_decision(graph, config, **kwargs)
        return G.get_pending_review(graph, config)
    assert go(run()) is not None


def test_cannot_resume_a_case_that_is_not_paused_or_resume_twice():
    async def run():
        graph, config, _ = await start("TC2")
        with pytest.raises(RuntimeError, match="not waiting"):
            await G.resume_with_decision(graph, config, "APPROVE", "chair", "ok", True)
        graph, config, _ = await start("TC1")
        await G.resume_with_decision(graph, config, "REJECT", "chair", "Not adopted.")
        with pytest.raises(RuntimeError, match="not waiting"):
            await G.resume_with_decision(graph, config, "APPROVE", "chair", "ok", True)
    go(run())


def test_raw_resume_bypassing_the_helper_is_still_validated_and_recoverable():
    """A bad response sent straight to the graph must not approve anything and must not leave the
    case stuck. It pauses again and shows the reviewer why."""
    async def run():
        graph, config, _ = await start("TC1")
        await graph.ainvoke(G.Command(resume={"decision": "APPROVE", "reviewer_id": "x", "notes": "y"}), config)
        first = G.get_pending_review(graph, config)
        await graph.ainvoke(G.Command(resume="approve it"), config)
        second = G.get_pending_review(graph, config)
        mid = graph.get_state(config).values
        result = await G.resume_with_decision(graph, config, "APPROVE", "chair", "Gap accepted.", True)
        return first, second, mid, result
    first, second, mid, result = go(run())
    assert "acknowledged=True" in first["error"] and "Decision must be one of" in second["error"]
    assert mid["final_status"] == "ESCALATE" and not mid.get("human_review_completed")
    assert result["final_status"] == "APPROVE" and result["reviewer_id"] == "chair"


def test_threads_are_independent():
    async def run():
        wire()
        graph = G.build_graph()
        c1, _ = await G.run_case(graph, CASES["TC1"])
        c2, _ = await G.run_case(graph, CASES["TC1"])
        await G.resume_with_decision(graph, c1, "APPROVE", "chair", "ok", True)
        return graph.get_state(c1), graph.get_state(c2)
    s1, s2 = go(run())
    assert not s1.next and s2.next == ("human_review",)
    assert s2.values.get("committee_decision") is None


def test_checkpoint_holds_no_client_identity_or_answer_key():
    graph, config, _ = go(start("TC3"))
    values = {k: v for k, v in graph.get_state(config).values.items() if k != "knowledge_trace"}
    blob = json.dumps(values, default=str)
    for secret in ["Vermont", "VPIC", "example.org", "ACCT-", "Stale mandate", "what_it_tests"]:
        assert secret not in blob, secret


def test_initialize_refuses_an_unsanitised_request():
    async def run():
        wire()
        graph = G.build_graph()
        state = A.initial_state(CASES["TC1"])
        state["request"] = A.raw_request(CASES["TC1"])
        with pytest.raises(ValueError, match="not sanitised"):
            await graph.ainvoke(state, G.new_config("TC1"))
    go(run())


def test_rework_cap_holds_inside_the_graph():
    async def run():
        wire()
        stale = TS.case_context("TC3")["briefed_mandate_id"]
        original = A.NODES["supervisor"]

        async def stubborn(state):
            delta = await original(state)
            if delta.get("rework_target"):
                delta["construction_mandate_id"] = stale
            return delta
        A.NODES["supervisor"] = stubborn
        try:
            graph = G.build_graph()
            config, path = await G.run_case(graph, CASES["TC3"])
        finally:
            A.NODES["supervisor"] = original
        return graph.get_state(config).values, path
    values, path = go(run())
    assert values["revision_count"] == A.MAX_REVISIONS and path.count("construction") == A.MAX_REVISIONS + 1
    assert values["final_weights"]["global_equity"] <= 0.40 + 1e-6


def test_everything_together_mcp_tools_a2a_risk_officer_pause_and_resume():
    """The real protocol stack in one run: tools over MCP, risk officer over A2A, pause, resume."""
    import threading
    import time

    import uvicorn
    from langchain_mcp_adapters.client import MultiServerMCPClient

    def free_port():
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            return sock.getsockname()[1]
    mcp_port, a2a_port = free_port(), free_port()
    mcp_srv, _, crash1 = S.serve_in_thread(TS.make_server().streamable_http_app(), "127.0.0.1", mcp_port, "mcp")
    a2a_srv, _, crash2 = S.serve_in_thread(S.build_cro_agent_app(port=a2a_port), "127.0.0.1", a2a_port, "a2a")
    assert S.wait_for_port("127.0.0.1", mcp_port) and S.wait_for_port("127.0.0.1", a2a_port), (crash1, crash2)

    def text(result):
        return result if isinstance(result, str) else "\n".join(
            b.get("text", "") if isinstance(b, dict) else str(b) for b in result)

    async def run():
        mcp = MultiServerMCPClient({"alloc": {"url": f"http://127.0.0.1:{mcp_port}/mcp", "transport": "streamable_http"}})
        tool_map = {t.name: t for t in await mcp.get_tools()}

        async def call_mcp(name, args, case_id=None):
            return text(await tool_map[name].ainvoke(args))
        cro = S.CROClient(f"http://127.0.0.1:{a2a_port}")
        await cro.discover()
        model = StandInModel()
        A.RUNTIME.update(get_llm=lambda: model, tools=[tool_map[f.__name__] for f in TS.SPECIALIST_TOOLS],
                         call_tool=call_mcp, cro_call=cro.review, knowledge_enabled=True)
        try:
            graph = G.build_graph()
            config, path = await G.run_case(graph, CASES["TC3"])
            paused = G.get_pending_review(graph, config)
            result = await G.resume_with_decision(graph, config, "APPROVE", "committee_chair", "Gap accepted.", True)
        finally:
            A.RUNTIME["cro_call"] = None
            await cro.http.aclose()
        return path, paused, result
    try:
        path, paused, result = go(run())
    finally:
        mcp_srv.should_exit = a2a_srv.should_exit = True
    assert path[-1] == "PAUSED" and path.count("cro") == 2 and paused["ai_status"] == "ESCALATE"
    assert result["final_status"] == "APPROVE" and result["ai_status"] == "ESCALATE" and result["revision_count"] == 1
    assert sum(n.startswith("CRO (A2A response)") for n in result["reasoning_chain"]) == 2
