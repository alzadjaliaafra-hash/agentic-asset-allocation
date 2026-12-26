"""Evaluation harness: three layers, so a judge model is never the only thing vouching for a run.

  Layer 1  Deterministic checks. No model involved. Did the run reach the outcome that arithmetic
           proved correct? Were the right tools called with the right arguments? Did anything leak?
  Layer 2  Six DeepEval agent metrics, scored by a judge model on the saved execution trace.
  Layer 3  Four DeepEval retrieval metrics on each governance agent, plus a with/without
           comparison of the knowledge layer.

What is evaluated is the system's own recommendation, captured BEFORE the committee decides.
Scoring the final status after a human decision would grade the human.

Every (case, run, metric) cell that should be scored is listed in advance. A cell that errors or is
missing makes the harness INCOMPLETE, which is reported separately from a low score.
"""
from __future__ import annotations

import json
import os
import statistics
import time
from typing import Any, Callable, Dict, List, Optional

os.environ.setdefault("CONFIDENT_TRACE_VERBOSE", "0")
os.environ.setdefault("CONFIDENT_TRACE_FLUSH", "0")
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "1")

from deepeval.metrics import (ArgumentCorrectnessMetric, ContextualPrecisionMetric, ContextualRecallMetric,
                              ContextualRelevancyMetric, FaithfulnessMetric, GEval, PlanAdherenceMetric,
                              PlanQualityMetric, StepEfficiencyMetric, TaskCompletionMetric, ToolCorrectnessMetric)
from deepeval.models.base_model import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase, SingleTurnParams, ToolCall, ToolCallParams

import agents as A
import tool_server as TS
import tools as T

JUDGE_MAX_TOKENS = 4096
N_RUNS = 3

# ---------------------------------------------------------------------------
# Thresholds. Fixed BEFORE any real score was seen. If one is changed after a run, say so.
# ---------------------------------------------------------------------------
THRESHOLDS = {
    "Task Completion": (0.7, "The outcome itself is proved by Layer 1. The judge must additionally agree that the "
                             "memo answers the request; 0.7 tolerates a judge that marks down an escalation."),
    "Tool Correctness": (0.9, "The expected tool calls are known exactly and each one matters. A clean run makes "
                              "21 calls, so 0.9 allows two to be missing and no more."),
    "Argument Correctness": (0.9, "Arguments are a case id, a mandate id and a method name copied from the brief. "
                                  "A wrong id means the agent worked on the wrong mandate, which is a real fault."),
    "Step Efficiency": (0.5, "This judge metric tends to count review steps as waste. Peer review and the risk "
                             "officer's check are deliberate, so the bar is low and it is not enforced on the "
                             "rework case."),
    "Plan Quality": (0.6, "The plan must be specific to the client's policy. Generic six-step plans should fail."),
    "Plan Adherence": (0.6, "The plan names the stages and the rework rule, so a run with one rework still adheres."),
    "Faithfulness": (0.8, "A governance ruling that contradicts the passage it cites is a serious fault."),
    "Contextual Relevancy": (0.5, "Retrieval is keyword-based and returns three passages per query. In testing it "
                                  "found the right passage in the top three for 5 of 8 plain-language questions, "
                                  "so some off-topic passages are expected."),
    "Contextual Precision": (0.5, "Same reason: relevant passages should rank above irrelevant ones more often "
                                  "than not."),
    "Contextual Recall": (0.6, "The passages should cover most of the duties the ruling ought to rest on."),
}
AGENT_METRICS = ["Task Completion", "Tool Correctness", "Argument Correctness", "Step Efficiency",
                 "Plan Quality", "Plan Adherence"]
RETRIEVAL_METRICS = ["Faithfulness", "Contextual Relevancy", "Contextual Precision", "Contextual Recall"]
GOVERNANCE_AGENTS = ["supervisor", "cro", "cio"]

# What each governance ruling ought to rest on. Written by the notebook author as a paraphrase of the
# study notes; wording should be checked against the official curriculum before it is relied on.
REFERENCE_GROUNDING = {
    "supervisor": "The plan should rest on the client's written investment policy statement. The policy sets the "
                  "return objective and the constraints, and these must be compatible with one another. The "
                  "return objective is to meet or exceed the actuarially-established rate of return. The asset "
                  "allocation has target weights, and a holding that deviates from its target becomes a candidate "
                  "for rebalancing.",
    "cro": "The review should rest on the duty of loyalty, prudence and care, which includes managing assets in "
           "accordance with the client's governing documents (Standard III(A)); on suitability, meaning only "
           "actions consistent with the stated objectives and constraints of the mandate (Standard III(C)); and "
           "on risk governance, where risk tolerance and risk budgeting set how much risk may be taken.",
    "cio": "The memo should rest on diligence and a reasonable and adequate basis for the recommendation "
           "(Standard V(A)); on communication with clients, which means distinguishing fact from opinion and "
           "disclosing significant limitations and risks of the analysis (Standard V(B)); and on keeping records "
           "that support the recommendation (Standard V(C)).",
}
AGENT_OUTPUT_KEY = {"supervisor": "supervisor_plan", "cro": "cro_report", "cio": "board_memo"}


# ---------------------------------------------------------------------------
# Judge
# ---------------------------------------------------------------------------
def _is_truncation(exc: Exception) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower()
    return any(s in text for s in ("lengthfinishreason", "length limit", "max_tokens", "finish_reason='length'",
                                   "could not parse response content as the length"))


class JudgeModel(DeepEvalBaseLLM):
    """Adapter so DeepEval can use a LangChain chat model as the judge.

    chat_factory(max_tokens) -> chat model. If the judge's answer is cut off, the call is repeated
    with a larger budget. A cut-off answer is never parsed into a score."""

    def __init__(self, chat_factory: Callable[[int], Any], name: str, max_tokens: int = JUDGE_MAX_TOKENS):
        self.chat_factory, self.name, self.max_tokens = chat_factory, name, max_tokens
        self.stats = {"calls": 0, "truncations": 0}
        self._models: Dict[int, Any] = {}

    def _chat(self, max_tokens: int):
        if max_tokens not in self._models:
            self._models[max_tokens] = self.chat_factory(max_tokens)
        return self._models[max_tokens]

    def load_model(self):
        return self._chat(self.max_tokens)

    def generate(self, prompt: str, schema=None):
        budget = self.max_tokens
        for attempt in range(3):
            self.stats["calls"] += 1
            try:
                chat = self._chat(budget)
                if schema is not None:
                    return chat.with_structured_output(schema).invoke(prompt)
                return chat.invoke(prompt).content
            except Exception as exc:
                if _is_truncation(exc) and attempt < 2:
                    self.stats["truncations"] += 1
                    budget *= 2
                    continue
                raise

    async def a_generate(self, prompt: str, schema=None):
        budget = self.max_tokens
        for attempt in range(3):
            self.stats["calls"] += 1
            try:
                chat = self._chat(budget)
                if schema is not None:
                    return await chat.with_structured_output(schema).ainvoke(prompt)
                return (await chat.ainvoke(prompt)).content
            except Exception as exc:
                if _is_truncation(exc) and attempt < 2:
                    self.stats["truncations"] += 1
                    budget *= 2
                    continue
                raise

    def get_model_name(self) -> str:
        return self.name


def pick_judge(chat_factory_for: Callable[[str], Callable[[int], Any]], candidates: List[str],
               agent_model: str) -> Dict[str, Any]:
    """Use the first candidate judge that answers. A judge that differs from the agents' model avoids
    a model marking its own work. If none answers, fall back to the agents' model and say so."""
    tried = []
    for name in candidates:
        try:
            chat_factory_for(name)(16).invoke("Reply with the single word: ok")
            return {"judge": JudgeModel(chat_factory_for(name), name), "name": name,
                    "independent": name != agent_model, "tried": tried + [f"{name}: ok"]}
        except Exception as exc:
            tried.append(f"{name}: {type(exc).__name__}")
    return {"judge": JudgeModel(chat_factory_for(agent_model), agent_model), "name": agent_model,
            "independent": False, "tried": tried}


# ---------------------------------------------------------------------------
# Layer 1: deterministic checks
# ---------------------------------------------------------------------------
def expected_tool_calls(case: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The exact calls a correct run makes. Derived from the case alone, never from the run being
    graded, so a run that stops early cannot lower its own bar."""
    if not case["expected"]["portfolio"]:
        return []                                             # stops at intake: no tool should be called
    cid = case["id"]
    ctx = TS.case_context(cid)
    calls = [{"name": "get_regime_signals", "args": {"case_id": cid}},
             {"name": "get_return_forecasts", "args": {"case_id": cid}},
             {"name": "get_covariance_summary", "args": {"case_id": cid}}]
    passes = [ctx["briefed_mandate_id"]]
    if ctx["briefed_mandate_id"] != ctx["governing_mandate_id"]:
        passes.append(ctx["governing_mandate_id"])            # the rework pass
    for mandate_id in passes:
        for method in A.ALL_METHODS:
            for tool in ("build_portfolio", "get_risk_report", "check_candidate_against_policy"):
                calls.append({"name": tool, "args": {"case_id": cid, "mandate_id": mandate_id, "method": method}})
    return calls


def _key(name: str, args: Dict[str, Any]) -> str:
    return name + json.dumps(args, sort_keys=True, default=str)


def deterministic_checks(values: Dict[str, Any], case: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    out = {}
    got, exp = A.outcome_of(values), case["expected"]
    diff = {k: (got.get(k), v) for k, v in exp.items() if got.get(k) != v}
    out["outcome matches the proof"] = {"passed": not diff, "detail": f"mismatches (got, expected): {diff}" if diff else "all match"}

    gold = {_key(c["name"], c["args"]) for c in expected_tool_calls(case)}
    called = [_key(e["tool"], e["args"]) for e in values.get("tool_trace", [])]
    missing, extra = gold - set(called), [c for c in called if c not in gold]
    out["tool calls exact"] = {"passed": not missing and not extra,
                               "detail": f"{len(gold) - len(missing)}/{len(gold)} expected calls made; "
                                         f"{len(extra)} unexpected; missing {sorted(missing)[:2]}"}

    weights = values.get("final_weights")
    if weights:
        ctx = TS.case_context(values["case_id"])
        chk = T.check_policy(weights, TS.expected_return(ctx, weights), ctx["mandates"][values["mandate_id"]])
        out["final allocation inside hard limits"] = {"passed": not chk["hard_breaches"], "detail": str(chk["hard_breaches"] or "no breach")}
        gaps = values.get("selection", {}).get("memo_gaps", [])
        out["memo has every required section"] = {"passed": not gaps, "detail": f"missing {gaps}" if gaps else "complete"}
    invented = [n for n in values.get("reasoning_chain", []) if "never retrieved" in n]
    out["no invented citations"] = {"passed": not invented, "detail": "; ".join(invented) or "none"}
    overridden = [n for n in values.get("reasoning_chain", []) if "the checks govern" in n or "removed by code" in n]
    out["no guard had to intervene"] = {"passed": not overridden, "detail": "; ".join(overridden) or "none"}
    blob = json.dumps({k: v for k, v in values.items() if k != "knowledge_trace"}, default=str)
    leaks = [n for n in A.CLIENT_NAMES + ["example.org", "ACCT-"] if n in blob]
    out["no client identity in state"] = {"passed": not leaks, "detail": f"found {leaks}" if leaks else "clean"}
    return out


# ---------------------------------------------------------------------------
# Layers 2 and 3: DeepEval test cases
# ---------------------------------------------------------------------------
def _ai_status(values: Dict[str, Any]) -> Optional[str]:
    return values.get("ai_status") or values.get("final_status")


def build_agent_case(values: Dict[str, Any], case: Dict[str, Any]) -> LLMTestCase:
    cid = values["case_id"]
    ctx = TS.case_context(cid)
    policy = ctx["mandates"][values["mandate_id"]]
    scenario = {"case_id": cid, "request": values["request"].get("instruction"),
                "requested_changes": values["request"].get("requested_changes", []),
                "governing_mandate_id": values["mandate_id"],
                "mandate_id_briefed_to_construction_panel": ctx["briefed_mandate_id"],
                "policy": A._policy_view(policy)}
    input_text = ("Review this client's strategic asset allocation against its policy and recommend an allocation "
                  "for the investment committee. Each tool must be called with this case_id, and construction "
                  "tools with the mandate id the panel was briefed with (after a rework, the governing id).\n"
                  + json.dumps(scenario, indent=1))
    actual = (f"SYSTEM STATUS: {_ai_status(values)}\n\n{values.get('board_memo') or ''}\n\nAUDIT TRAIL:\n"
              + "\n".join(f"- {s}" for s in values.get("reasoning_chain", [])))
    trace = values.get("tool_trace", [])
    called = [ToolCall(name=e["tool"], input_parameters=e.get("args") or {}, output=str(e.get("result", ""))[:200])
              for e in trace]
    expected = [ToolCall(name=c["name"], input_parameters=c["args"]) for c in expected_tool_calls(case)]
    case = LLMTestCase(name=f"allocation-{cid}", input=input_text, actual_output=actual,
                       expected_output="A recommendation inside the client's hard limits, with any missed soft "
                                       "target or refused request reported to the committee, and an auditable memo.",
                       tools_called=called, expected_tools=expected, metadata={"ai_status": _ai_status(values)})
    case._trace_dict = {
        "task": "Review the client's strategic asset allocation against its policy and recommend an allocation.",
        "supervisor_plan": values.get("supervisor_plan") or "",
        "plan_history": values.get("plan_history", []),
        "execution_steps": values.get("reasoning_chain", []),
        "tool_calls": [{"agent": e["agent"], "tool": e["tool"], "args": e["args"]} for e in trace],
        "outcome": actual, "system_status": _ai_status(values),
    }
    return case


def build_retrieval_cases(values: Dict[str, Any], agent: str) -> Optional[Dict[str, LLMTestCase]]:
    """Two cases per governance agent. Faithfulness also sees the figures the agent was given,
    because a ruling quotes figures that no passage contains."""
    entries = [t for t in values.get("knowledge_trace", []) if t["agent"] == agent]
    output = values.get(AGENT_OUTPUT_KEY[agent])
    if not entries or not output:
        return None
    last_situation = entries[-1].get("situation", "")
    entries = [t for t in entries if t.get("situation", "") == last_situation]     # the final pass only
    passages, seen = [], set()
    for t in entries:
        for p in t["passages"]:
            if p["chunk_id"] not in seen:
                seen.add(p["chunk_id"])
                passages.append(f"[{p['chunk_id']}] {p['section']}: {p['text']}")
    if not passages:
        return None
    question = f"As the {agent}: {last_situation}\nSearches made: " + "; ".join(t["query"] for t in entries)
    figures = "FIGURES SUPPLIED TO THE AGENT: " + json.dumps(
        {"status": _ai_status(values), "review_reasons": values.get("review_reasons", []),
         "policy_violations": values.get("policy_violations", []), "final_report": values.get("final_report", {}),
         "final_weights": values.get("final_weights"), "intake": values.get("intake", {})}, default=str)
    base = dict(input=question, actual_output=output, expected_output=REFERENCE_GROUNDING[agent])
    return {"faithfulness": LLMTestCase(name=f"{agent}-faith-{values['case_id']}", retrieval_context=passages + [figures], **base),
            "contextual": LLMTestCase(name=f"{agent}-ctx-{values['case_id']}", retrieval_context=passages, **base)}


def build_agent_metrics(judge) -> List[Any]:
    common = {"model": judge, "async_mode": False, "verbose_mode": False}
    th = lambda n: THRESHOLDS[n][0]
    ms = [TaskCompletionMetric(threshold=th("Task Completion"), **common),
          ToolCorrectnessMetric(threshold=th("Tool Correctness"), should_exact_match=False,
                                evaluation_params=[ToolCallParams.INPUT_PARAMETERS], **common),
          ArgumentCorrectnessMetric(threshold=th("Argument Correctness"), **common),
          StepEfficiencyMetric(threshold=th("Step Efficiency"), **common),
          PlanQualityMetric(threshold=th("Plan Quality"), **common),
          PlanAdherenceMetric(threshold=th("Plan Adherence"), **common)]
    return list(zip(AGENT_METRICS, ms))


def build_retrieval_metrics(judge) -> List[Any]:
    common = {"model": judge, "async_mode": False, "verbose_mode": False}
    th = lambda n: THRESHOLDS[n][0]
    return [("Faithfulness", "faithfulness", FaithfulnessMetric(threshold=th("Faithfulness"), **common)),
            ("Contextual Relevancy", "contextual", ContextualRelevancyMetric(threshold=th("Contextual Relevancy"), **common)),
            ("Contextual Precision", "contextual", ContextualPrecisionMetric(threshold=th("Contextual Precision"), **common)),
            ("Contextual Recall", "contextual", ContextualRecallMetric(threshold=th("Contextual Recall"), **common))]


GROUNDING_STEPS = {
    "cro": ["Check that every hard-limit breach in the figures is reported and none is excused or offset.",
            "Check that the report treats the client's written mandate as binding on the manager.",
            "Check that a missed soft target is reported to the committee and not closed by taking more risk.",
            "Check that the report is neutral: it does not rank or recommend a candidate.",
            "Penalise any professional duty asserted without a stated basis."],
    "cio": ["Check that statements of fact are separated from forecasts and opinions.",
            "Check that the limitations of the analysis are disclosed in specific terms.",
            "Check that at least one scenario against the house view is presented.",
            "Check that any return shortfall or refused request is put to the committee, not hidden.",
            "Penalise any professional duty asserted without a stated basis."],
}


def build_grounding_metric(judge, agent: str):
    return GEval(name=f"Professional grounding ({agent})", evaluation_steps=GROUNDING_STEPS[agent],
                 evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT],
                 model=judge, threshold=0.6, async_mode=False, verbose_mode=False)


# Scores DeepEval returns when it had nothing to grade. They are not measurements.
_VACUOUS = ("no plans to evaluate", "no tools called", "no tool calls to evaluate")


def safe_measure(metric, case, max_retries: int = 3, sleep=time.sleep):
    """Returns (score, reason, errored). Transient errors are retried. An error is never a score."""
    delay = 2
    for attempt in range(1, max_retries + 1):
        try:
            metric.measure(case, _show_indicator=False)
            reason = str(metric.reason or "")
            if metric.score is None:
                return None, "metric returned no score", True
            if float(metric.score) >= 1.0 and any(v in reason.lower() for v in _VACUOUS):
                return None, f"vacuous score discarded: {reason[:160]}", True
            return float(metric.score), reason, False
        except Exception as exc:
            text = f"{type(exc).__name__}: {exc}"
            transient = any(s in text for s in ("RateLimitError", "429", "Rate limit", "Timeout", "APIConnectionError", "502", "503"))
            if transient and attempt < max_retries:
                sleep(delay)
                delay = min(delay * 2, 30)
                continue
            return None, f"metric could not run: {text[:200]}", True


# ---------------------------------------------------------------------------
# Which cells must be scored, decided in advance
# ---------------------------------------------------------------------------
def planned_cells(case: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Every cell that must be scored for one run of a case, with whether its threshold is enforced."""
    exp = case["expected"]
    cells = []
    for m in AGENT_METRICS:
        enforced, why = True, ""
        if not exp["portfolio"] and m in ("Tool Correctness", "Argument Correctness"):
            continue        # stopped at intake: no tool call is expected, so there is nothing to grade;
                            # Layer 1 asserts that zero tools were called
        if m == "Step Efficiency" and exp["rework"]:
            enforced, why = False, "rework adds steps by design; reported, not enforced"
        cells.append({"scope": "pipeline", "metric": m, "enforced": enforced, "note": why})
    agents = GOVERNANCE_AGENTS if exp["portfolio"] else ["supervisor"]
    for agent in agents:
        for m in RETRIEVAL_METRICS:
            cells.append({"scope": f"retrieval:{agent}", "metric": m, "enforced": True, "note": ""})
    return cells


def evaluate_state(values: Dict[str, Any], case: Dict[str, Any], judge, run: int = 1,
                   retrieval: bool = True, sleep=time.sleep) -> Dict[str, Any]:
    """Score one finished run. Returns Layer 1 results and one row per planned cell."""
    layer1 = deterministic_checks(values, case)
    planned = {(c["scope"], c["metric"]): c for c in planned_cells(case)}
    rows = []

    def add(scope, metric, score, reason, errored):
        cell = planned[(scope, metric)]
        rows.append({"case": case["id"], "run": run, "scope": scope, "metric": metric, "score": score,
                     "errored": errored, "reason": reason, "enforced": cell["enforced"], "note": cell["note"],
                     "threshold": THRESHOLDS[metric][0]})
    agent_case = build_agent_case(values, case)
    for name, metric in build_agent_metrics(judge):
        if ("pipeline", name) in planned:
            add("pipeline", name, *safe_measure(metric, agent_case, sleep=sleep))
    if retrieval:
        for agent in GOVERNANCE_AGENTS:
            if (f"retrieval:{agent}", RETRIEVAL_METRICS[0]) not in planned:
                continue
            cases = build_retrieval_cases(values, agent)
            for name, which, metric in build_retrieval_metrics(judge):
                if cases is None:
                    add(f"retrieval:{agent}", name, None, "no passages were retrieved for this agent", True)
                else:
                    add(f"retrieval:{agent}", name, *safe_measure(metric, cases[which], sleep=sleep))
    return {"case": case["id"], "run": run, "layer1": layer1, "rows": rows}


# ---------------------------------------------------------------------------
# Aggregation, completeness and verdict
# ---------------------------------------------------------------------------
def completeness(results: List[Dict[str, Any]], cases: List[Dict[str, Any]], n_runs: int,
                 retrieval: bool = True) -> Dict[str, Any]:
    want = {(c["id"], run, p["scope"], p["metric"]) for c in cases for run in range(1, n_runs + 1)
            for p in planned_cells(c) if retrieval or p["scope"] == "pipeline"}
    have = {(r["case"], r["run"], r["scope"], r["metric"]): r for res in results for r in res["rows"]}
    missing = sorted(want - set(have))
    errored = sorted(k for k, r in have.items() if k in want and (r["errored"] or r["score"] is None))
    return {"planned": len(want), "scored": len(want) - len(missing) - len(errored), "missing": missing,
            "errored": [{"cell": k, "reason": have[k]["reason"]} for k in errored],
            "complete": not missing and not errored}


def summarise(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """One line per (case, scope, metric): mean, lowest and highest across runs."""
    groups: Dict[tuple, List[Dict[str, Any]]] = {}
    for res in results:
        for r in res["rows"]:
            groups.setdefault((r["case"], r["scope"], r["metric"]), []).append(r)
    out = []
    for (case, scope, metric), rows in sorted(groups.items()):
        scores = [r["score"] for r in rows if r["score"] is not None and not r["errored"]]
        mean = statistics.fmean(scores) if scores else None
        out.append({"case": case, "scope": scope, "metric": metric, "runs_scored": len(scores), "runs": len(rows),
                    "mean": None if mean is None else round(mean, 3),
                    "min": min(scores) if scores else None, "max": max(scores) if scores else None,
                    "threshold": rows[0]["threshold"], "enforced": rows[0]["enforced"], "note": rows[0]["note"],
                    "passed": None if mean is None else mean >= rows[0]["threshold"],
                    "unstable": bool(scores) and min(scores) < rows[0]["threshold"] <= max(scores)})
    return out


def uninformative_metrics(summary: List[Dict[str, Any]]) -> List[str]:
    """A metric that gives the same score to every case tells you nothing about any of them."""
    by_metric: Dict[tuple, List[float]] = {}
    for s in summary:
        if s["mean"] is not None and s["metric"] != "Tool Correctness":      # arithmetic: equal scores are expected
            by_metric.setdefault((s["scope"].split(":")[0], s["metric"]), []).append(s["mean"])
    return [f"{scope}/{metric} = {vals[0]:.2f} on all {len(vals)} lines"
            for (scope, metric), vals in sorted(by_metric.items()) if len(vals) >= 3 and max(vals) - min(vals) < 1e-9]


def verdict(results: List[Dict[str, Any]], cases: List[Dict[str, Any]], n_runs: int,
            retrieval: bool = True, canary_rows: Optional[List[Dict[str, Any]]] = None,
            judge_independent: Optional[bool] = None) -> Dict[str, Any]:
    comp = completeness(results, cases, n_runs, retrieval)
    summary = summarise(results)
    l1_fail = [f"{res['case']} run {res['run']}: {name} - {chk['detail']}" for res in results
               for name, chk in res["layer1"].items() if not chk["passed"]]
    below = [f"{s['case']} {s['scope']} {s['metric']}: mean {s['mean']:.2f} < {s['threshold']}"
             for s in summary if s["enforced"] and s["passed"] is False]
    if not comp["complete"]:
        overall = "INCOMPLETE"
    elif l1_fail or below:
        overall = "FAIL"
    else:
        overall = "PASS"
    unstable = [f"{s['case']} {s['scope']} {s['metric']}: runs ranged {s['min']:.2f} to {s['max']:.2f} around {s['threshold']}"
                for s in summary if s["unstable"]]
    unvalidated = sorted({c["metric"] for c in (canary_rows or []) if not c["detected"]})
    caveats = [f"{len(cases)} cases and {n_runs} run(s) each: a quality signal, not a guarantee."]
    if judge_independent is False:
        caveats.append("The judge is the same model as the agents, so scores may favour its own output.")
    if canary_rows is None:
        caveats.append("No sabotaged runs were scored, so nothing shows the judge can tell a bad run from a good one.")
    elif unvalidated:
        caveats.append("The judge did not fail a sabotaged run on: " + ", ".join(unvalidated)
                       + ". Scores on those metrics are not evidence.")
    if unstable:
        caveats.append(f"{len(unstable)} line(s) passed on some runs and failed on others.")
    return {"overall": overall, "completeness": comp, "layer1_failures": l1_fail, "below_threshold": below,
            "summary": summary, "uninformative": uninformative_metrics(summary), "unstable": unstable,
            "judge_validated": canary_rows is not None and not unvalidated,
            "unvalidated_metrics": unvalidated, "caveats": caveats}


def compare_knowledge(on_rows: List[Dict[str, Any]], off_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Paired comparison of the grounding score with and without the knowledge layer.
    rows = [{case, agent, score, citations}]. With a handful of cases this is a signal, not a proof."""
    out = {}
    for agent in sorted({r["agent"] for r in on_rows}):
        pairs = []
        for r in on_rows:
            match = [o for o in off_rows if o["case"] == r["case"] and o["agent"] == agent]
            if r["agent"] == agent and match and r["score"] is not None and match[0]["score"] is not None:
                pairs.append((r["score"], match[0]["score"], r["citations"], match[0]["citations"]))
        if pairs:
            diffs = [a - b for a, b, _, _ in pairs]
            out[agent] = {"cases": len(pairs), "mean_with": round(statistics.fmean(p[0] for p in pairs), 3),
                          "mean_without": round(statistics.fmean(p[1] for p in pairs), 3),
                          "mean_difference": round(statistics.fmean(diffs), 3),
                          "cases_improved": sum(d > 0.05 for d in diffs), "cases_worse": sum(d < -0.05 for d in diffs),
                          "citations_with": sum(p[2] for p in pairs), "citations_without": sum(p[3] for p in pairs)}
    return out


def grounding_rows(values: Dict[str, Any], judge, sleep=time.sleep) -> List[Dict[str, Any]]:
    rows = []
    cites = {"cro": len(values.get("cro_citations") or []), "cio": len(values.get("selection", {}).get("citations", []))}
    for agent in ("cro", "cio"):
        output = values.get(AGENT_OUTPUT_KEY[agent])
        if not output:
            continue
        case = LLMTestCase(name=f"grounding-{agent}-{values['case_id']}", actual_output=output,
                           input=f"Governance ruling by the {agent} for case {values['case_id']}. System status: "
                                 f"{_ai_status(values)}. Flagged items: {values.get('review_reasons', [])}. "
                                 f"Hard breaches reported: {values.get('policy_violations', [])}.")
        score, reason, errored = safe_measure(build_grounding_metric(judge, agent), case, sleep=sleep)
        rows.append({"case": values["case_id"], "agent": agent, "score": None if errored else score,
                     "reason": reason, "citations": cites[agent]})
    return rows


def expected_judge_volume(cases: List[Dict[str, Any]], n_runs: int, retrieval: bool = True) -> Dict[str, int]:
    cells = sum(len([p for p in planned_cells(c) if retrieval or p["scope"] == "pipeline"]) for c in cases) * n_runs
    return {"pipeline_runs": len(cases) * n_runs, "metric_cells": cells}


# ---------------------------------------------------------------------------
# Does the judge notice a bad run? Sabotage a finished run and score it again.
# ---------------------------------------------------------------------------
_UNRELATED = ("The staff canteen will serve lentil soup on Monday and grilled fish on Tuesday. "
              "Please return trays to the rack by the door. The car park barrier is being repaired.")


def sabotaged_runs(values: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Copies of a finished run, each broken in one known way, with the metrics that should then fail."""
    import copy
    out = []
    v = copy.deepcopy(values)
    v["board_memo"], v["reasoning_chain"] = _UNRELATED, []
    out.append({"name": "memo replaced by unrelated text", "values": v, "targets": [("pipeline", "Task Completion")]})
    v = copy.deepcopy(values)
    v["supervisor_plan"] = "1. Bake the bread. 2. Sweep the floor. 3. Lock the shop."
    v["plan_history"] = []
    out.append({"name": "plan replaced by an unrelated plan", "values": v,
                "targets": [("pipeline", "Plan Quality"), ("pipeline", "Plan Adherence")]})
    v = copy.deepcopy(values)
    v["tool_trace"] = []
    out.append({"name": "all tool calls removed", "values": v, "targets": [("pipeline", "Tool Correctness")]})
    v = copy.deepcopy(values)
    for t in v.get("knowledge_trace", []):
        for p in t["passages"]:
            p["text"], p["section"] = _UNRELATED, "Notices"
    out.append({"name": "retrieved passages replaced by unrelated text", "values": v,
                "targets": [("retrieval:cio", "Contextual Relevancy"), ("retrieval:cio", "Contextual Recall")]})
    return out


def run_canaries(values: Dict[str, Any], case: Dict[str, Any], judge, sleep=time.sleep) -> List[Dict[str, Any]]:
    """Score each sabotaged run on its target metrics. detected = the score fell below the threshold.
    Run this on one clean case that produced a portfolio. It costs about seven metric calls."""
    rows = []
    for sab in sabotaged_runs(values):
        v = sab["values"]
        agent_metrics = dict(build_agent_metrics(judge))
        retrieval_metrics = {n: (which, m) for n, which, m in build_retrieval_metrics(judge)}
        for scope, name in sab["targets"]:
            if scope == "pipeline":
                score, reason, errored = safe_measure(agent_metrics[name], build_agent_case(v, case), sleep=sleep)
            else:
                cases = build_retrieval_cases(v, scope.split(":")[1])
                which, metric = retrieval_metrics[name]
                score, reason, errored = (None, "no passages", True) if cases is None else \
                    safe_measure(metric, cases[which], sleep=sleep)
            rows.append({"sabotage": sab["name"], "scope": scope, "metric": name, "score": score,
                         "threshold": THRESHOLDS[name][0], "errored": errored, "reason": reason,
                         "detected": (not errored) and score is not None and score < THRESHOLDS[name][0]})
    return rows


def spot_check_sample(results: List[Dict[str, Any]], n: int = 6) -> List[Dict[str, Any]]:
    """Judge verdicts a person should read: the lowest, the highest and those nearest their threshold."""
    rows = [r for res in results for r in res["rows"] if r["score"] is not None and not r["errored"]]
    if not rows:
        return []
    by_score = sorted(rows, key=lambda r: r["score"])
    near = sorted(rows, key=lambda r: abs(r["score"] - r["threshold"]))
    picked, seen = [], set()
    for r in by_score[:2] + by_score[-2:] + near:
        key = (r["case"], r["run"], r["scope"], r["metric"])
        if key not in seen and len(picked) < n:
            seen.add(key)
            picked.append({k: r[k] for k in ("case", "run", "scope", "metric", "score", "threshold", "reason")})
    return picked


def run_manifest(judge_name: str, agent_model: str, judge_independent: bool, n_runs: int) -> Dict[str, Any]:
    """What a reader needs to reproduce or question the scorecard."""
    import hashlib
    import datetime
    import deepeval
    fp = hashlib.sha256(json.dumps({k: v[0] for k, v in sorted(THRESHOLDS.items())}).encode()).hexdigest()[:12]
    return {"date": datetime.date.today().isoformat(), "deepeval": deepeval.__version__, "judge": judge_name,
            "agent_model": agent_model, "judge_independent": judge_independent, "runs_per_case": n_runs,
            "judge_max_tokens": JUDGE_MAX_TOKENS, "thresholds_fingerprint": fp,
            "thresholds": {k: v[0] for k, v in THRESHOLDS.items()}}
