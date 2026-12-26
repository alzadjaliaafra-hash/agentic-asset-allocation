"""Tests for the risk officer over A2A. Run: python3 -m pytest -q test_a2a.py"""
import asyncio
import json
import socket

import httpx
import pytest

import a2a_service as S
import agents as A
import tool_server as TS
from standin import StandInModel
from test_agents import CASES, call_direct, run_case


@pytest.fixture(scope="module")
def service():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server, thread, crash = S.serve_in_thread(S.build_cro_agent_app(port=port), "127.0.0.1", port, "a2a-cro")
    assert S.wait_for_port("127.0.0.1", port), crash
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True


def wire(base_url=None, faults=()):
    model = StandInModel(faults)
    A.RUNTIME.update(get_llm=lambda: model, tools=[], call_tool=call_direct, cro_call=None, knowledge_enabled=True)
    return model


def over_a2a(base_url, case_id, faults=()):
    async def go():
        wire(faults=faults)
        client = S.CROClient(base_url)
        await client.discover()
        A.RUNTIME["cro_call"] = client.review
        try:
            return await run_case(case_id)
        finally:
            A.RUNTIME["cro_call"] = None
            await client.http.aclose()
    return asyncio.run(go())


def test_agent_card_is_published(service):
    card = httpx.get(service + "/.well-known/agent-card.json", timeout=5).json()
    assert card["name"] == S.CRO_CARD_NAME and card["skills"][0]["id"] == S.CRO_SKILL_ID
    assert "does not vote" in card["description"]


def test_round_trip_matches_the_direct_call(service):
    async def go():
        wire()
        state = await run_case("TC1")
        payload = A.cro_payload(state)
        direct = await A.cro_review(payload)
        client = S.CROClient(service)
        await client.discover()
        remote = await client.review(payload)
        await client.http.aclose()
        return direct, remote
    direct, remote = asyncio.run(go())
    for key in ["cro_report", "cro_verdict", "cro_checks", "policy_violations", "cro_citations", "rework_target"]:
        assert json.loads(json.dumps(direct[key])) == remote[key], key
    assert remote["reasoning_chain"][-1].startswith("CRO (A2A response)")


@pytest.mark.parametrize("case_id", ["TC1", "TC2", "TC3", "TC5", "TC6"])
def test_cases_reach_their_outcome_with_the_risk_officer_over_a2a(service, case_id):
    s = over_a2a(service, case_id)
    got, exp = A.outcome_of(s), CASES[case_id]["expected"]
    assert {k: got.get(k) for k in exp} == exp
    assert sum(n.startswith("CRO (A2A response)") for n in s["reasoning_chain"]) == (2 if case_id == "TC3" else 1)
    assert any(t["agent"] == "cro" for t in s["knowledge_trace"])


def test_breach_guard_holds_across_the_boundary(service):
    s = over_a2a(service, "TC3", faults={"cro_says_pass"})
    assert s["revision_count"] == 1 and s["cro_model_verdict"] == "pass" and s["cro_verdict"] == "pass"
    assert any("the checks govern" in n for n in s["reasoning_chain"])


@pytest.mark.parametrize("bad,why", [
    ({"client": {"name": "x"}}, "must not receive"),
    ({"expected": {"final_status": "APPROVE"}}, "must not receive"),
    ({"vote_tally": {"ranking": []}}, "must not receive"),
])
def test_service_refuses_fields_it_must_not_see(service, bad, why):
    async def go():
        client = S.CROClient(service)
        await client.discover()
        ctx = TS.case_context("TC1")
        payload = {"case_id": "TC1", "mandate_id": ctx["governing_mandate_id"], "candidates": {}, **bad}
        try:
            with pytest.raises(RuntimeError, match="FAILED") as err:
                await client.review(payload)
            return str(err.value)
        finally:
            await client.http.aclose()
    assert why in asyncio.run(go())


def test_bad_case_or_mandate_fails_the_task_not_the_graph(service):
    async def go():
        client = S.CROClient(service)
        await client.discover()
        try:
            for payload in [{"case_id": "NOPE", "mandate_id": "M-0", "candidates": {}},
                            {"case_id": "TC1", "mandate_id": "M-deadbeef", "candidates": {}}]:
                with pytest.raises(RuntimeError, match="FAILED"):
                    await client.review(payload)
            with pytest.raises(KeyError):
                await client.send("no-such-skill", {}, "ctx")
        finally:
            await client.http.aclose()
    asyncio.run(go())


def test_service_may_only_use_the_knowledge_tool():
    with pytest.raises(PermissionError):
        asyncio.run(S._service_tool_caller("build_portfolio", {}))
