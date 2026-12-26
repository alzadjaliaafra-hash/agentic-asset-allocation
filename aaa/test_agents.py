"""Tests for agents.py and tool_server.py, using the scripted stand-in model.
Run: python3 -m pytest -q test_agents.py

These prove the plumbing and the code guards. They do not measure a real model's reasoning."""
import asyncio
import json

import pytest

import agents as A
import cases as C
import tool_server as TS
from standin import StandInModel

DIRECT = {fn.__name__: fn for fn in TS.ALL_TOOLS}
CASES = {c["id"]: c for c in C.TEST_CASES}


async def call_direct(name, args, case_id=None):
    return DIRECT[name](**args)


def wire(faults=(), knowledge=True):
    model = StandInModel(faults)
    A.RUNTIME.update(get_llm=lambda: model, tools=[], call_tool=call_direct, cro_call=None, knowledge_enabled=knowledge)
    return model


async def run_case(case_id, max_steps=40):
    """Minimal driver using the same routing function the graph will use in Task 7."""
    state = A.initial_state(CASES[case_id])
    node, path = "supervisor", []
    for _ in range(max_steps):
        path.append(node)
        state = A.apply_delta(state, await A.NODES[node](state))
        if node != "supervisor":
            node = "supervisor"
            continue
        nxt = A.route_from_supervisor(state)
        if nxt == "end":
            break
        node = nxt
    state["_path"] = [p for p in path if p != "supervisor"]
    return state


def run(case_id, faults=(), knowledge=True):
    wire(faults, knowledge)
    return asyncio.run(run_case(case_id))


@pytest.fixture(scope="module")
def clean_runs():
    return {cid: run(cid) for cid in CASES}


# ---- confidentiality ----------------------------------------------------------------------
def test_request_is_scrubbed_and_answer_key_removed():
    raw = A.raw_request(CASES["TC3"])
    clean = A.sanitize_request(raw)
    blob = json.dumps(clean)
    for secret in ["Vermont", "VPIC", "example.org", "000-000-0000", "ACCT-000000", "Placeholder Contact"]:
        assert secret not in blob, secret
    for key in A.EVALUATION_ONLY_KEYS:
        assert key not in clean
    assert "Stale mandate" not in blob and "ESCALATE" not in blob and "rework" not in blob
    assert clean["client"]["name"] == "[CLIENT]" and "[EMAIL]" in clean["notes"]
    assert "expected" in raw and raw["client"]["name"].startswith("Vermont")      # the raw record is untouched


def test_state_and_a2a_payload_carry_no_identity_or_answer_key(clean_runs):
    s = clean_runs["TC3"]
    blob = json.dumps({k: v for k, v in s.items() if k != "knowledge_trace"}, default=str)
    assert "Vermont" not in blob and "example.org" not in blob and "ACCT-" not in blob
    payload = json.dumps(A.cro_payload(s))
    assert "client" not in payload and "expected" not in payload and "ranking" not in payload


# ---- bias screen --------------------------------------------------------------------------
@pytest.mark.parametrize("text,bias", [
    ("This allocation is guaranteed to beat the target.", "overconfidence"),
    ("We anchored on last year's 7% figure.", "anchoring"),
    ("Recent headlines show equities only go up.", "availability"),
    ("It has always been held at 44%, no reason to change.", "status quo"),
    ("Do it like most funds do.", "herding"),
    ("US equities are safer than foreign ones.", "home bias"),
    ("The crash was obvious all along.", "hindsight"),
])
def test_bias_screen_flags_each_bias(text, bias):
    flags = A.detect_bias_signals(text, "x")
    assert any(bias in f for f in flags), flags


def test_bias_screen_ignores_neutral_and_technical_wording():
    neutral = ("The risk-free rate is 4.15%. Expected return is 6.2%, which is an opinion. "
               "Volatility is 10.7% and the candidate sits inside the permitted ranges.")
    assert A.detect_bias_signals(neutral, "x") == []


def test_bias_flag_reaches_state_and_the_cio():
    s = run("TC2", faults={"overconfident"})
    assert any("overconfidence" in f for f in s["bias_flags"])


# ---- tools --------------------------------------------------------------------------------
def test_mandate_ids_differ_only_where_the_fault_is_injected():
    for cid in CASES:
        ctx = TS.case_context(cid)
        assert (ctx["governing_mandate_id"] != ctx["briefed_mandate_id"]) == (cid == "TC3")
        assert ctx["governing_mandate_id"].startswith("M-")


def test_tools_refuse_unknown_mandate_and_method():
    ctx = TS.case_context("TC1")
    with pytest.raises(KeyError):
        TS.get_policy_summary("TC1", "M-deadbeef")
    assert "error" in json.loads(TS.build_portfolio("TC1", ctx["governing_mandate_id"], "leveraged_bet"))
    assert "error" in json.loads(TS.get_risk_report("TC1", ctx["governing_mandate_id"], "never_built"))


def test_knowledge_tool_enforces_slices():
    assert json.loads(TS.search_knowledge("macro", "risk"))["passages"] == []
    hits = json.loads(TS.search_knowledge("cio", "diligence reasonable basis"))["passages"]
    assert hits and all(h["chunk_id"].split("#")[0] in ("R99", "IPS") for h in hits)


# ---- the six cases ------------------------------------------------------------------------
@pytest.mark.parametrize("case_id", list(CASES))
def test_case_reaches_its_proved_outcome(clean_runs, case_id):
    got, exp = A.outcome_of(clean_runs[case_id]), CASES[case_id]["expected"]
    assert {k: got.get(k) for k in exp} == exp, (got, clean_runs[case_id]["reasoning_chain"])


def test_paths(clean_runs):
    full = ["macro", "forecasts", "covariance", "construction", "cro", "cio"]
    assert clean_runs["TC1"]["_path"] == full
    assert clean_runs["TC3"]["_path"] == full[:5] + ["construction", "cro", "cio"]
    assert clean_runs["TC4"]["_path"] == []                    # stopped at intake


def test_every_specialist_called_tools_with_its_own_case_and_mandate(clean_runs):
    s = clean_runs["TC1"]
    by_agent = {}
    for e in s["tool_trace"]:
        by_agent.setdefault(e["agent"], []).append(e)
        assert e["args"]["case_id"] == "TC1"
        if "mandate_id" in e["args"]:
            assert e["args"]["mandate_id"] == s["mandate_id"]
    assert {"macro", "forecasts", "covariance"} <= set(by_agent)
    assert sum(a.startswith("construction:") for a in by_agent) == 6


def test_candidate_weights_come_from_tool_output(clean_runs):
    s = clean_runs["TC1"]
    for method, cand in s["candidates"].items():
        built = [json.loads(e["result"]) for e in s["tool_trace"]
                 if e["tool"] == "build_portfolio" and e["args"]["method"] == method][-1]
        assert cand["weights"] == built["weights"]


def test_tc3_rework_replaces_stale_candidates(clean_runs):
    s = clean_runs["TC3"]
    assert s["revision_count"] == 1 and s["construction_mandate_id"] == s["mandate_id"]
    assert all(c["mandate_id"] == s["mandate_id"] for c in s["candidates"].values())
    assert all(not c["hard_breaches"] for c in s["cro_checks"].values())
    assert any(h.startswith("REWORK 1/3") for h in s["plan_history"])
    assert s["final_weights"]["global_equity"] <= 0.40 + 1e-6


def test_tc4_builds_nothing(clean_runs):
    s = clean_runs["TC4"]
    assert s["tool_trace"] == [] and not s.get("candidates") and "No portfolio was built" in s["board_memo"]


def test_tc6_refusal_is_reported_to_the_committee(clean_runs):
    s = clean_runs["TC6"]
    assert any("cryptocurrency" in r for r in s["review_reasons"])
    assert "cryptocurrency" in s["board_memo"] and "cryptocurrency" not in s["final_weights"]


def test_memo_has_every_required_section_and_the_disclaimer(clean_runs):
    for cid in ["TC1", "TC2", "TC3", "TC5", "TC6"]:
        memo = clean_runs[cid]["board_memo"]
        for part in ["RECOMMENDATION", "FACTS", "OPINIONS", "LIMITATIONS", "SCENARIO AGAINST THE HOUSE VIEW",
                     "ITEMS FOR THE COMMITTEE", "Not investment advice"]:
            assert part in memo, (cid, part)
        assert clean_runs[cid]["selection"]["memo_gaps"] == []


def test_peer_vote_is_reproducible_and_complete(clean_runs):
    t = clean_runs["TC1"]["vote_tally"]
    assert t["seed"] == A.REVIEW_SEED and t["rejected_ballots"] == [] and len(t["ranking"]) == 6
    assert run("TC1")["vote_tally"]["ranking"] == t["ranking"]


def test_governance_agents_cite_only_retrieved_passages(clean_runs):
    s = clean_runs["TC1"]
    retrieved = {p["chunk_id"] for t in s["knowledge_trace"] for p in t["passages"]}
    assert {t["agent"] for t in s["knowledge_trace"]} == {"supervisor", "cro", "cio"}
    assert s["selection"]["citations"] and set(s["selection"]["citations"]) <= retrieved
    for t in s["knowledge_trace"]:
        allowed = set(__import__("knowledge").AGENT_SLICES[t["agent"]])
        assert all(p["chunk_id"].split("#")[0] in allowed for p in t["passages"])


# ---- guards against a misbehaving model ---------------------------------------------------
def test_guard_risk_officer_cannot_wave_a_breach_through():
    s = run("TC3", faults={"cro_says_pass"})
    assert s["revision_count"] == 1                                    # rework still happened
    assert any("the checks govern" in n for n in s["reasoning_chain"])
    assert A.outcome_of(s)["final_status"] == "ESCALATE"


def test_guard_cio_cannot_select_an_ineligible_candidate():
    s = run("TC1", faults={"cio_picks_breach"})
    assert any("removed by code" in n for n in s["reasoning_chain"])
    assert s["selection"]["members"] == [s["vote_tally"]["ranking"][0]]
    assert TS.T.check_policy(s["final_weights"], 1.0, TS.case_context("TC1")["mandates"][s["mandate_id"]])["hard_breaches"] == []


def test_guard_self_vote_is_discarded():
    s = run("TC1", faults={"self_vote"})
    assert s["vote_tally"]["rejected_ballots"] == ["max_sharpe"]


def test_guard_invented_citations_are_dropped():
    s = run("TC1", faults={"invented_citation"})
    assert "R00#99" not in s["selection"]["citations"] and "R00#99" not in s["supervisor_plan"]
    assert sum("never retrieved" in n for n in s["reasoning_chain"]) == 3


def test_guard_analyst_that_skips_its_tool_is_visible():
    s = run("TC5", faults={"skip_tools"})
    assert s["regime"] is None and any("no parseable REGIME" in n for n in s["reasoning_chain"])
    assert A.outcome_of(s)["regime"] != CASES["TC5"]["expected"]["regime"]      # the case would FAIL, as it should


def test_guard_rework_cap_holds():
    """If rework never fixes the breach, the loop stops at the cap and breaching candidates are excluded."""
    wire()
    ctx = TS.case_context("TC3")
    stale = ctx["briefed_mandate_id"]
    original = A.supervisor_node

    async def stubborn(state):
        delta = await original(state)
        if delta.get("rework_target"):
            delta["construction_mandate_id"] = stale                   # the panel keeps using the old copy
        return delta
    A.NODES["supervisor"] = stubborn
    try:
        s = asyncio.run(run_case("TC3", max_steps=80))
    finally:
        A.NODES["supervisor"] = original
    assert s["revision_count"] == A.MAX_REVISIONS
    breaching = {m for m, c in s["cro_checks"].items() if c["hard_breaches"]}
    assert breaching and not (set(s["selection"]["members"]) & breaching)
    assert s["final_weights"]["global_equity"] <= 0.40 + 1e-6


def test_knowledge_switch_off_means_no_retrieval_and_no_citations():
    s = run("TC1", knowledge=False)
    assert s["knowledge_trace"] == [] and s["selection"]["citations"] == []
    assert A.outcome_of(s)["final_status"] == "ESCALATE"               # the outcome does not depend on it


def test_no_candidates_ends_in_reject_not_a_loop():
    wire()
    state = A.initial_state(CASES["TC1"])
    state.update(supervisor_plan="x", macro_analysis="x", forecast_analysis="x", covariance_analysis="x",
                 construction_analysis={"policy_target": "failed"}, candidates={}, vote_tally={})

    async def go():
        s, node = state, "supervisor"
        for _ in range(10):
            s = A.apply_delta(s, await A.NODES[node](s))
            node = "supervisor" if node != "supervisor" else A.route_from_supervisor(s)
            if node == "end":
                return s
        raise AssertionError("did not terminate")
    s = asyncio.run(go())
    assert s["final_status"] == "REJECT" and s["final_weights"] is None


# ---- the same tools over the MCP protocol -------------------------------------------------
def test_full_case_over_mcp_matches_direct_calls(clean_runs):
    """Start the real tool server on HTTP, load its tools through the MCP client, bind them to
    the model, and run a case. The outcome and the portfolio must match the direct-call run."""
    import socket
    import threading
    import time

    import uvicorn
    from langchain_mcp_adapters.client import MultiServerMCPClient

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = TS.make_server()
    uv = uvicorn.Server(uvicorn.Config(server.streamable_http_app(), host="127.0.0.1", port=port, log_level="error"))
    threading.Thread(target=lambda: asyncio.run(uv.serve()), daemon=True).start()
    for _ in range(40):
        try:
            socket.create_connection(("127.0.0.1", port), timeout=1).close()
            break
        except OSError:
            time.sleep(0.25)

    def text(result):
        if isinstance(result, str):
            return result
        return "\n".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in result)

    async def go():
        client = MultiServerMCPClient({"alloc": {"url": f"http://127.0.0.1:{port}/mcp", "transport": "streamable_http"}})
        tools = await client.get_tools()
        tool_map = {t.name: t for t in tools}
        assert set(tool_map) == {fn.__name__ for fn in TS.ALL_TOOLS}
        log = []

        async def call_mcp(name, args, case_id=None):
            out = text(await tool_map[name].ainvoke(args))
            log.append(name)
            return out
        gid = TS.case_context("TC1")["governing_mandate_id"]
        assert await call_mcp("get_policy_summary", {"case_id": "TC1", "mandate_id": gid}) == TS.get_policy_summary("TC1", gid)
        model = StandInModel()
        A.RUNTIME.update(get_llm=lambda: model, tools=[tool_map[fn.__name__] for fn in TS.SPECIALIST_TOOLS],
                         call_tool=call_mcp, cro_call=None, knowledge_enabled=True)
        return await run_case("TC1"), log
    try:
        s, log = asyncio.run(go())
    finally:
        uv.should_exit = True
    assert A.outcome_of(s) == A.outcome_of(clean_runs["TC1"])
    assert s["final_weights"] == clean_runs["TC1"]["final_weights"]
    assert "search_knowledge" in log and "build_portfolio" in log


def test_schemas_and_tools_are_accepted_by_the_real_model_client():
    """No network call: only checks that the OpenAI client accepts every schema and tool definition."""
    from langchain_core.tools import StructuredTool
    from langchain_openai import ChatOpenAI
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, api_key="not-a-real-key", base_url="http://127.0.0.1:9/v1")
    for schema in [A.KnowledgeQueries, A.SupervisorPlan, A.PeerBallot, A.CROReport, A.CIODecision]:
        assert llm.with_structured_output(schema) is not None
    bound = llm.bind_tools([StructuredTool.from_function(fn) for fn in TS.SPECIALIST_TOOLS])
    names = [t["function"]["name"] for t in bound.kwargs["tools"]]
    assert names == [fn.__name__ for fn in TS.SPECIALIST_TOOLS]
    for t in bound.kwargs["tools"]:
        assert t["function"]["description"] and "case_id" in t["function"]["parameters"]["properties"]


def test_prompts_do_not_name_tools_or_leak_the_client():
    """Prompts describe the role and the deliverable. Tool choice is left to the model."""
    tool_names = [fn.__name__ for fn in TS.ALL_TOOLS]
    for prompt in [A.MACRO_PROMPT, A.FORECAST_PROMPT, A.COVARIANCE_PROMPT, A.CONSTRUCTION_PROMPT,
                   A.PEER_REVIEW_PROMPT, A.CRO_PROMPT, A.CIO_PROMPT, A.SUPERVISOR_PLANNER_PROMPT]:
        assert not any(n in prompt for n in tool_names)
        assert "Vermont" not in prompt and "VPIC" not in prompt
    assert all(s in A.SUPERVISOR_PLANNER_PROMPT for s in A.STAGE_ORDER)
