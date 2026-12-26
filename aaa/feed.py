"""Turn each step of the workflow into messages for the team thread.

Every message is built from what a node actually produced: the plan, a tool call, a note, a peer
critique, a ballot, the risk officer's report, the memo. Nothing is invented to make the thread
look busier. The one piece of fixed wording is the sentence describing each stage's assignment;
the ids and the scrutiny point attached to it come from the run.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List

ROSTER = {
    "system": ("Intake", "🛡️"), "supervisor": ("Supervisor", "🧭"), "macro": ("Macro analyst", "🌍"),
    "forecasts": ("Forecast analyst", "📈"), "covariance": ("Risk-model analyst", "🧮"),
    "panel": ("Construction panel", "🏗️"), "cro": ("Chief Risk Officer", "⚖️"),
    "cio": ("Chief Investment Officer", "🎯"), "committee": ("Investment committee (you)", "🧑‍⚖️"),
    "team": ("Team", "👥"),
}
METHOD_LABEL = {"policy_target": "policy target", "inverse_volatility": "inverse volatility",
                "minimum_variance": "minimum variance", "risk_parity": "risk parity", "max_sharpe": "maximum Sharpe",
                "adversarial_diversifier": "adversarial diversifier"}
METHOD_ICON = {"policy_target": "🎚️", "inverse_volatility": "🪶", "minimum_variance": "🧊", "risk_parity": "⚖️",
               "max_sharpe": "🚀", "adversarial_diversifier": "🦊"}
ASSIGNMENT = {
    "macro": "Read the economic regime from the market indicators and tell the team what we are positioning for.",
    "forecasts": "Explain the expected-return forecasts and how far the methods disagree.",
    "covariance": "Explain the risk model: volatilities, correlations and where diversification comes from.",
    "construction": "Each member: build one candidate by your method inside the permitted ranges, then review two peers and vote.",
    "cro": "Review every candidate against the governing mandate. Report; do not rank.",
    "cio": "Select a candidate or an ensemble from the eligible ones and write the board memo.",
}


def who(key: str) -> tuple[str, str]:
    if key.startswith("c:"):
        m = key[2:]
        return f"Constructor · {METHOD_LABEL.get(m, m)}", METHOD_ICON.get(m, "🏗️")
    return ROSTER.get(key, (key, "🤖"))


def _msg(sender: str, to: str, kind: str, text: str = "", **extra) -> Dict[str, Any]:
    return {"sender": sender, "to": to, "kind": kind, "text": text or "", **extra}


def _tools(trace: List[Dict[str, Any]], agent: str) -> List[Dict[str, Any]]:
    out = []
    for e in trace:
        if e.get("agent") == agent:
            args = {k: v for k, v in e["args"].items() if k != "case_id"}
            out.append({"call": f"{e['tool']}({', '.join(f'{k}={v}' for k, v in args.items())})",
                        "result": str(e.get("result", ""))[:700]})
    return out


def _scrutiny(plan: str, stage: str) -> str:
    for line in (plan or "").splitlines():
        if line.strip().lower().startswith(f"- {stage}:"):
            return line.strip()[2:]
    return ""


def messages_for(node: str, out: Dict[str, Any], state: Dict[str, Any]) -> List[Dict[str, Any]]:
    """state = the run's state AFTER this node's output was applied."""
    out = out or {}
    msgs: List[Dict[str, Any]] = []
    case_id = state.get("case_id")
    if node == "initialize":
        msgs.append(_msg("system", "supervisor", "intake",
                         "Request received. The client's name, contact details and account reference were removed "
                         "before any agent saw it.\n\n" + str(state.get("request", {}).get("instruction", ""))))
    elif node == "supervisor":
        if out.get("supervisor_plan"):
            msgs.append(_msg("supervisor", "team", "plan", out["supervisor_plan"]))
        history = out.get("plan_history") or []
        if history and str(history[-1]).startswith("REWORK"):
            msgs.append(_msg("supervisor", "panel", "rework", str(history[-1])))
        nxt = out.get("next_agent")
        if out.get("final_status") == "REJECT":
            msgs.append(_msg("supervisor", "committee", "stopped",
                             "I am stopping this review before any portfolio is built.\n\n"
                             + "\n".join(f"- {r}" for r in out.get("review_reasons", [])), status="REJECT"))
        elif nxt and nxt != "end":
            target = "panel" if nxt == "construction" else nxt
            lines = [ASSIGNMENT[nxt], f"Case `{case_id}`."]
            if nxt == "construction":
                lines.append(f"Mandate copy you are briefed with: `{state.get('construction_mandate_id')}`."
                             + (f" This is rework {state.get('revision_count')}." if state.get("revision_count") else ""))
            if nxt in ("cro", "cio"):
                lines.append(f"Governing mandate: `{state.get('mandate_id')}`.")
            point = _scrutiny(state.get("supervisor_plan", ""), nxt)
            if point:
                lines.append(f"From my plan: {point}")
            msgs.append(_msg("supervisor", target, "task", "\n\n".join(lines)))
    elif node in ("macro", "forecasts", "covariance"):
        key = {"macro": "macro_analysis", "forecasts": "forecast_analysis", "covariance": "covariance_analysis"}[node]
        agent = {"macro": "macro", "forecasts": "forecast", "covariance": "covariance"}[node]
        tools = _tools(out.get("tool_trace", []), agent) or [
            {"call": f"{e['tool']}(...)", "result": str(e.get("result", ""))[:700]} for e in out.get("tool_trace", [])]
        text = str(out.get(key, ""))
        if node == "macro" and out.get("regime"):
            text += f"\n\n**Regime: {out['regime']}** (rule says: {out.get('regime_rule')})"
        msgs.append(_msg(node, "supervisor", "note", text, tools=tools))
    elif node == "construction":
        trace = out.get("tool_trace", [])
        analysis = out.get("construction_analysis") or {}
        for method, cand in (out.get("candidates") or {}).items():
            report, check = cand.get("report", {}), cand.get("own_check", {})
            head = (f"Expected return {report.get('expected_return', 0):.2%}, volatility {report.get('volatility', 0):.2%}. "
                    f"Against my briefed mandate: **{check.get('status', '?')}**"
                    + (f" ({len(check.get('hard_breaches', []))} hard breach)" if check.get("hard_breaches") else "") + ".")
            rationale = analysis.get(method) if isinstance(analysis, dict) else ""
            msgs.append(_msg(f"c:{method}", "panel", "candidate", head + ("\n\n" + str(rationale) if rationale else ""),
                             tools=_tools(trace, f"construction:{method}"), weights=cand.get("weights")))
        for reviewer, r in (out.get("peer_reviews") or {}).items():
            for crit in r.get("critiques", []):
                msgs.append(_msg(f"c:{reviewer}", f"c:{crit.get('method')}", "review", str(crit.get("critique", ""))))
        for reviewer, r in (out.get("peer_reviews") or {}).items():
            order = " › ".join(METHOD_LABEL.get(m, m) for m in r.get("ranking", []))
            msgs.append(_msg(f"c:{reviewer}", "panel", "vote",
                             f"My ranking: {order}. Weakest: {METHOD_LABEL.get(r.get('bottom'), r.get('bottom'))}."))
        tally = out.get("vote_tally") or {}
        if tally.get("ranking"):
            rows = [f"{i}. {METHOD_LABEL.get(m, m)}: {tally.get('points', {}).get(m)} points"
                    for i, m in enumerate(tally["ranking"], 1)]
            msgs.append(_msg("panel", "supervisor", "tally", "Vote counted (self-votes discarded in code).\n\n" + "\n".join(rows)))
    elif node == "cro":
        n = len(state.get("candidates") or {})
        msgs.append(_msg("supervisor", "cro", "a2a request",
                         f"Sent over A2A: {n} candidates, governing mandate `{state.get('mandate_id')}`, regime "
                         f"`{state.get('regime')}`. Four fields only; the service refuses anything else."))
        text = str(out.get("cro_report", ""))
        if out.get("policy_violations"):
            text += "\n\n**Hard-limit breaches**\n" + "\n".join(f"- {v}" for v in out["policy_violations"])
        text += f"\n\n**Verdict (set by the policy check): {out.get('cro_verdict')}**"
        if out.get("cro_model_verdict") not in (None, out.get("cro_verdict")):
            text += f" · the model's own view was '{out.get('cro_model_verdict')}'; the check governs."
        if out.get("cro_citations"):
            text += "\n\nPassages relied on: " + ", ".join(out["cro_citations"])
        msgs.append(_msg("cro", "supervisor", "a2a report", text, verdict=out.get("cro_verdict")))
    elif node == "cio":
        msgs.append(_msg("cio", "committee", "board memo", str(out.get("board_memo", "")),
                         status=out.get("final_status"), weights=out.get("final_weights")))
    for flag in out.get("bias_flags") or []:
        msgs.append(_msg("system", "team", "bias screen", str(flag)))
    return msgs


def dumps(obj: Any) -> str:
    return json.dumps(obj, default=str)
