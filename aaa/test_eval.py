"""Tests for eval_harness.py. Run: python3 -m pytest -q test_eval.py

A stub judge fills in whatever schema DeepEval asks for. That exercises every metric's code path
and the harness's bookkeeping. It says nothing about what scores a real judge would give."""
import asyncio
import types
import typing

import pytest
from deepeval.models.base_model import DeepEvalBaseLLM
from pydantic import BaseModel

import agents as A
import eval_harness as E
import graph as G
from standin import StandInModel
from test_agents import CASES, call_direct

NOSLEEP = lambda s: None


def fill(tp, score=0.8, depth=0):
    """Build a plausible value for any type DeepEval's schemas use."""
    origin = typing.get_origin(tp)
    if origin in (typing.Union, types.UnionType):
        args = [a for a in typing.get_args(tp) if a is not type(None)]
        return fill(args[0], score, depth)
    if origin is typing.Literal:
        return typing.get_args(tp)[0]
    if origin in (list, typing.List):
        return [fill(typing.get_args(tp)[0], score, depth + 1)] if depth < 4 else []
    if origin in (dict, typing.Dict):
        return {}
    if isinstance(tp, type) and issubclass(tp, BaseModel):
        vals = {}
        for name, f in tp.model_fields.items():
            if name in ("verdict", "verdicts") and f.annotation is str:
                vals[name] = "yes"
            else:
                vals[name] = fill(f.annotation, score, depth + 1)
        return tp(**vals)
    if tp is float:
        return score
    if tp is int:
        return 8
    if tp is bool:
        return True
    return "yes"


class StubJudge(DeepEvalBaseLLM):
    def __init__(self, score=0.8, fail_on=None):
        self.score, self.fail_on, self.calls = score, fail_on, 0

    def load_model(self):
        return self

    def generate(self, prompt, schema=None):
        self.calls += 1
        if self.fail_on and self.fail_on in str(schema):
            raise RuntimeError("judge exploded")
        return fill(schema, self.score) if schema is not None else "yes"

    async def a_generate(self, prompt, schema=None):
        return self.generate(prompt, schema)

    def get_model_name(self):
        return "stub-judge"


def finished(case_id, faults=(), knowledge=True):
    async def go():
        model = StandInModel(faults)
        A.RUNTIME.update(get_llm=lambda: model, tools=[], call_tool=call_direct, cro_call=None, knowledge_enabled=knowledge)
        graph = G.build_graph()
        config, _ = await G.run_case(graph, CASES[case_id])
        return graph.get_state(config).values
    return asyncio.run(go())


@pytest.fixture(scope="module")
def states():
    return {cid: finished(cid) for cid in CASES}


@pytest.fixture(scope="module")
def results(states):
    judge = StubJudge()
    return [E.evaluate_state(states[cid], CASES[cid], judge, run=run, sleep=NOSLEEP)
            for cid in CASES for run in (1, 2)]


# ---- Layer 1 ------------------------------------------------------------------------------
@pytest.mark.parametrize("case_id", list(CASES))
def test_layer1_passes_on_a_correct_run(states, case_id):
    checks = E.deterministic_checks(states[case_id], CASES[case_id])
    assert all(c["passed"] for c in checks.values()), checks


def test_layer1_expected_calls():
    assert len(E.expected_tool_calls(CASES["TC1"])) == 21
    assert len(E.expected_tool_calls(CASES["TC3"])) == 39 and E.expected_tool_calls(CASES["TC4"]) == []


@pytest.mark.parametrize("fault,case_id,check", [
    ("skip_tools", "TC5", "tool calls exact"), ("skip_tools", "TC5", "outcome matches the proof"),
    ("cio_picks_breach", "TC1", "no guard had to intervene"), ("cro_says_pass", "TC3", "no guard had to intervene"),
    ("invented_citation", "TC1", "no invented citations"),
])
def test_layer1_catches_each_fault(fault, case_id, check):
    checks = E.deterministic_checks(finished(case_id, faults={fault}), CASES[case_id])
    assert checks[check]["passed"] is False, checks[check]


def test_layer1_catches_a_wrong_argument_and_an_extra_call(states):
    import copy
    s = copy.deepcopy(states["TC1"])
    s["tool_trace"][5]["args"]["mandate_id"] = "M-wrong"
    assert E.deterministic_checks(s, CASES["TC1"])["tool calls exact"]["passed"] is False
    s = copy.deepcopy(states["TC1"])
    s["request"]["notes"] = "contact@example.org"
    assert E.deterministic_checks(s, CASES["TC1"])["no client identity in state"]["passed"] is False


# ---- Layers 2 and 3 plumbing --------------------------------------------------------------
def test_every_planned_cell_is_scored(results):
    cases = list(CASES.values())
    comp = E.completeness(results, cases, n_runs=2)
    assert comp["complete"], (comp["missing"][:3], comp["errored"][:3])
    assert comp["planned"] == comp["scored"] == 2 * sum(len(E.planned_cells(c)) for c in cases) == 196


def test_planned_cells_follow_the_stated_rules():
    cells = {c["id"]: E.planned_cells(c) for c in CASES.values()}
    tc4 = {(c["scope"], c["metric"]) for c in cells["TC4"]}
    assert ("pipeline", "Tool Correctness") not in tc4 and ("retrieval:cio", "Faithfulness") not in tc4
    assert ("retrieval:supervisor", "Faithfulness") in tc4 and ("pipeline", "Plan Quality") in tc4
    se = {cid: next(c for c in cs if c["metric"] == "Step Efficiency") for cid, cs in cells.items()}
    assert se["TC3"]["enforced"] is False and se["TC3"]["note"] and se["TC1"]["enforced"] is True


def test_tool_correctness_is_real_arithmetic_not_the_judge(states):
    import copy
    full = E.build_agent_case(states["TC1"], CASES["TC1"])
    metric = dict(E.build_agent_metrics(StubJudge()))["Tool Correctness"]
    assert E.safe_measure(metric, full, sleep=NOSLEEP)[0] == 1.0
    s = copy.deepcopy(states["TC1"])
    s["tool_trace"] = [e for e in s["tool_trace"] if e["tool"] != "get_risk_report"]
    score = E.safe_measure(dict(E.build_agent_metrics(StubJudge()))["Tool Correctness"], E.build_agent_case(s, CASES["TC1"]), sleep=NOSLEEP)[0]
    assert abs(score - 15 / 21) < 1e-6
    s = copy.deepcopy(states["TC1"])
    for e in s["tool_trace"]:
        if "mandate_id" in e["args"]:
            e["args"]["mandate_id"] = "M-wrong"
    score = E.safe_measure(dict(E.build_agent_metrics(StubJudge()))["Tool Correctness"], E.build_agent_case(s, CASES["TC1"]), sleep=NOSLEEP)[0]
    # DeepEval gives part credit for partly matching arguments: 2 of 3 right earns two-thirds.
    # So 18 calls on the wrong mandate still score 15/21. Layer 1 is the check that fails them outright.
    assert abs(score - 15 / 21) < 1e-6
    assert E.deterministic_checks(s, CASES["TC1"])["tool calls exact"]["passed"] is False


def test_retrieval_cases_use_the_final_pass_and_carry_no_full_state(states):
    cases = E.build_retrieval_cases(states["TC3"], "cro")
    ctx = cases["contextual"].retrieval_context
    assert 1 <= len(ctx) <= 9 and all(c.startswith("[R9") or c.startswith("[IPS") for c in ctx)
    assert cases["faithfulness"].retrieval_context[-1].startswith("FIGURES SUPPLIED")
    assert "breach: none" in cases["contextual"].input.replace("Candidates with a hard-limit breach", "breach")
    assert E.build_retrieval_cases(states["TC4"], "cio") is None


def test_agent_case_scores_the_system_status_not_the_committee_decision():
    async def go():
        model = StandInModel()
        A.RUNTIME.update(get_llm=lambda: model, tools=[], call_tool=call_direct, cro_call=None, knowledge_enabled=True)
        graph = G.build_graph()
        config, _ = await G.run_case(graph, CASES["TC1"])
        return await G.resume_with_decision(graph, config, "REJECT", "chair", "Not adopted.")
    values = asyncio.run(go())
    case = E.build_agent_case(values, CASES["TC1"])
    assert values["final_status"] == "REJECT" and case.metadata["ai_status"] == "ESCALATE"
    assert case.actual_output.startswith("SYSTEM STATUS: ESCALATE")


# ---- honesty of the scorecard -------------------------------------------------------------
def test_a_judge_error_makes_the_run_incomplete_not_failed(states):
    judge = StubJudge(fail_on="Verdicts")
    res = [E.evaluate_state(states["TC2"], CASES["TC2"], judge, sleep=NOSLEEP)]
    v = E.verdict(res, [CASES["TC2"]], n_runs=1)
    assert v["overall"] == "INCOMPLETE" and v["completeness"]["errored"]
    assert all(r["score"] is None for r in res[0]["rows"] if r["errored"])


def test_a_missing_run_is_detected(results):
    v = E.verdict(results, list(CASES.values()), n_runs=3)
    assert v["overall"] == "INCOMPLETE" and len(v["completeness"]["missing"]) == 98


def test_low_scores_fail_and_unenforced_cells_do_not(states):
    res = [E.evaluate_state(states[c], CASES[c], StubJudge(score=0.2), sleep=NOSLEEP) for c in ("TC2", "TC3")]
    v = E.verdict(res, [CASES["TC2"], CASES["TC3"]], n_runs=1)
    assert v["overall"] == "FAIL"
    assert any("TC2 pipeline Step Efficiency" in b for b in v["below_threshold"])
    assert not any("TC3 pipeline Step Efficiency" in b for b in v["below_threshold"])


def test_layer1_failure_fails_the_verdict_even_with_high_judge_scores():
    s = finished("TC1", faults={"cio_picks_breach"})
    v = E.verdict([E.evaluate_state(s, CASES["TC1"], StubJudge(score=1.0), sleep=NOSLEEP)], [CASES["TC1"]], n_runs=1)
    assert v["overall"] == "FAIL" and v["layer1_failures"]


def test_constant_scores_are_called_out(results):
    v = E.verdict(results, list(CASES.values()), n_runs=2)
    assert any("Plan Quality" in u for u in v["uninformative"])          # the stub gives every case the same score


def test_vacuous_scores_are_discarded():
    class Fake:
        score, reason = 1, "There were no plans to evaluate within the trace"
        def measure(self, case, _show_indicator=False):
            return 1
    score, reason, errored = E.safe_measure(Fake(), None, sleep=NOSLEEP)
    assert score is None and errored and "vacuous" in reason


def test_transient_errors_are_retried_then_reported():
    class Flaky:
        def __init__(self, fails):
            self.fails, self.score, self.reason = fails, 0.9, "ok"
        def measure(self, case, _show_indicator=False):
            if self.fails:
                self.fails -= 1
                raise RuntimeError("RateLimitError 429")
    assert E.safe_measure(Flaky(2), None, sleep=NOSLEEP) == (0.9, "ok", False)
    assert E.safe_measure(Flaky(5), None, sleep=NOSLEEP)[2] is True


# ---- judge wrapper ------------------------------------------------------------------------
class FakeChat:
    def __init__(self, max_tokens, log, cut_below):
        self.max_tokens, self.log, self.cut_below = max_tokens, log, cut_below

    def with_structured_output(self, schema):
        return self

    def invoke(self, prompt):
        self.log.append(self.max_tokens)
        if self.max_tokens < self.cut_below:
            raise RuntimeError("LengthFinishReasonError: Could not parse response content as the length limit was reached")
        return types.SimpleNamespace(content="ok")

    async def ainvoke(self, prompt):
        return self.invoke(prompt)


def test_a_cut_off_judge_answer_is_retried_with_a_larger_budget():
    log = []
    judge = E.JudgeModel(lambda n: FakeChat(n, log, cut_below=8000), "fake")
    assert judge.generate("p") == "ok" and log == [4096, 8192] and judge.stats["truncations"] == 1
    log.clear()
    assert asyncio.run(judge.a_generate("p", schema=dict)).content == "ok" and log == [4096, 8192]
    never = E.JudgeModel(lambda n: FakeChat(n, [], cut_below=10 ** 9), "fake")
    with pytest.raises(RuntimeError, match="LengthFinishReason"):
        never.generate("p")


def test_judge_selection_prefers_an_independent_model_and_discloses_a_fallback():
    def factory_for(available):
        def for_name(name):
            def make(max_tokens):
                if name not in available:
                    raise RuntimeError("model not found")
                return FakeChat(max_tokens, [], 0)
            return make
        return for_name
    pick = E.pick_judge(factory_for({"gpt-4o", "gpt-4o-mini"}), ["gpt-4.1", "gpt-4o"], "gpt-4o-mini")
    assert pick["name"] == "gpt-4o" and pick["independent"] and pick["tried"][0].startswith("gpt-4.1:")
    pick = E.pick_judge(factory_for({"gpt-4o-mini"}), ["gpt-4.1", "gpt-4o"], "gpt-4o-mini")
    assert pick["name"] == "gpt-4o-mini" and pick["independent"] is False


# ---- knowledge comparison and thresholds --------------------------------------------------
def test_knowledge_comparison(states):
    on = E.grounding_rows(states["TC1"], StubJudge(), sleep=NOSLEEP)
    off = E.grounding_rows(finished("TC1", knowledge=False), StubJudge(), sleep=NOSLEEP)
    assert {r["agent"] for r in on} == {"cro", "cio"} and all(r["score"] is not None for r in on + off)
    assert all(r["citations"] > 0 for r in on) and all(r["citations"] == 0 for r in off)
    cmp_ = E.compare_knowledge([{"case": "a", "agent": "cio", "score": 0.9, "citations": 3},
                                {"case": "b", "agent": "cio", "score": 0.6, "citations": 2}],
                               [{"case": "a", "agent": "cio", "score": 0.5, "citations": 0},
                                {"case": "b", "agent": "cio", "score": 0.7, "citations": 0}])
    assert cmp_["cio"] == {"cases": 2, "mean_with": 0.75, "mean_without": 0.6, "mean_difference": 0.15,
                           "cases_improved": 1, "cases_worse": 1, "citations_with": 5, "citations_without": 0}


def test_every_threshold_has_a_written_reason():
    assert set(E.THRESHOLDS) == set(E.AGENT_METRICS + E.RETRIEVAL_METRICS)
    assert all(0 < v <= 1 and len(why) > 40 for v, why in E.THRESHOLDS.values())


# ---- audit fixes ----------------------------------------------------------------------------
def test_a_run_that_stops_early_cannot_lower_its_own_bar(states):
    import copy
    s = copy.deepcopy(states["TC1"])
    s["tool_trace"], s["candidates"], s["macro_analysis"] = [], {}, None
    assert E.deterministic_checks(s, CASES["TC1"])["tool calls exact"]["passed"] is False
    assert len(E.build_agent_case(s, CASES["TC1"]).expected_tools) == 21


def test_vacuous_filter_keeps_a_real_reason():
    class Real:
        score, reason = 0.9, "There were no hard breaches and the memo reports the shortfall."
        def measure(self, case, _show_indicator=False):
            return 0.9
    assert E.safe_measure(Real(), None, sleep=NOSLEEP) == (0.9, Real.reason, False)


class DiscerningJudge(StubJudge):
    """Scores low once it has read the sabotage text. DeepEval scores in two steps (extract, then
    grade), and the stub's extract step returns a placeholder, so the stub has to remember."""
    seen_bad = False

    def generate(self, prompt, schema=None):
        if "canteen" in str(prompt) or "Bake the bread" in str(prompt):
            self.seen_bad = True
        return fill(schema, 0.1 if self.seen_bad else 0.9) if schema is not None else "yes"


def test_canaries_expose_a_judge_that_cannot_tell_good_from_bad(states):
    rows = E.run_canaries(states["TC2"], CASES["TC2"], StubJudge(), sleep=NOSLEEP)
    assert len(rows) == 6 and not any(r["errored"] for r in rows)
    by = {r["metric"]: r["detected"] for r in rows}
    assert by["Tool Correctness"] is True                       # arithmetic, no judge needed
    assert by["Task Completion"] is False and by["Plan Quality"] is False
    res = [E.evaluate_state(states["TC2"], CASES["TC2"], StubJudge(), sleep=NOSLEEP)]
    v = E.verdict(res, [CASES["TC2"]], n_runs=1, canary_rows=rows, judge_independent=False)
    assert v["judge_validated"] is False and "Task Completion" in v["unvalidated_metrics"]
    assert any("not evidence" in c for c in v["caveats"]) and any("same model" in c for c in v["caveats"])
    none = E.verdict(res, [CASES["TC2"]], n_runs=1)
    assert none["judge_validated"] is False and any("No sabotaged runs" in c for c in none["caveats"])


def test_canaries_pass_with_a_judge_that_reads_the_text(states):
    rows = E.run_canaries(states["TC2"], CASES["TC2"], DiscerningJudge(), sleep=NOSLEEP)
    by = {r["metric"]: r["detected"] for r in rows}
    assert by["Task Completion"] and by["Plan Quality"] and by["Tool Correctness"], rows
    assert E.sabotaged_runs(states["TC2"])[0]["values"] is not states["TC2"] and states["TC2"]["tool_trace"]


def test_unstable_lines_are_flagged():
    def res(run, score):
        return {"case": "X", "run": run, "layer1": {}, "rows": [{"case": "X", "run": run, "scope": "pipeline",
                "metric": "Plan Quality", "score": score, "errored": False, "reason": "", "enforced": True,
                "note": "", "threshold": 0.6}]}
    s = E.summarise([res(1, 0.9), res(2, 0.4), res(3, 0.8)])[0]
    assert s["unstable"] is True and s["passed"] is True
    assert E.summarise([res(1, 0.9), res(2, 0.8)])[0]["unstable"] is False


def test_spot_check_and_manifest(results):
    sample = E.spot_check_sample(results, n=5)
    assert len(sample) == 5 and all(s["reason"] is not None for s in sample)
    m = E.run_manifest("gpt-4o", "gpt-4o-mini", True, 3)
    assert m["deepeval"] == "4.2.2" and len(m["thresholds_fingerprint"]) == 12 and m["thresholds"]["Faithfulness"] == 0.8
