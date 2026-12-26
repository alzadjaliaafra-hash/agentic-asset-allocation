"""Turn each step of the workflow into chat messages for the team thread.

Every message is built from what a node actually produced. Each has a short line (`text`), composed
here from the real figures, names and verdicts of that step, and the agent's full output (`detail`),
shown folded under it. The sentence describing each assignment is fixed wording; everything else in a
message comes from the run.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List

# key -> (name, role, colour)
TEAM = {
    "client": ("Board Chair", "Pension fund client", "#475569"),
    "system": ("Compliance", "Compliance Officer", "#64748b"),
    "supervisor": ("Layla", "Head of Multi-Asset Solutions", "#4f46e5"),
    "macro": ("Omar", "Chief Economist", "#0891b2"),
    "forecasts": ("Noor", "Head of Capital Market Assumptions", "#0d9488"),
    "covariance": ("Yusuf", "Head of Quantitative Risk", "#7c3aed"),
    "panel": ("PM desk", "Portfolio Management team", "#b45309"),
    "cro": ("Huda", "Chief Risk Officer", "#dc2626"),
    "cio": ("Karim", "Chief Investment Officer", "#0f766e"),
    "committee": ("You", "Chair, Investment Committee", "#111827"),
    "team": ("Team", "Everyone", "#64748b"),
}
# method key -> (name, professional title, colour, the technical method, kept for the folded detail)
BUILDERS = {
    "policy_target": ("Salma", "Portfolio Manager, Strategic Asset Allocation", "#b45309", "policy target weights"),
    "inverse_volatility": ("Tariq", "Portfolio Manager, Systematic Multi-Asset", "#c2410c", "inverse volatility"),
    "minimum_variance": ("Maryam", "Portfolio Manager, Low Volatility Strategies", "#a16207", "minimum variance"),
    "risk_parity": ("Rania", "Portfolio Manager, Risk Parity", "#be185d", "risk parity"),
    "max_sharpe": ("Zaid", "Quantitative Portfolio Manager", "#9333ea", "maximum Sharpe ratio"),
    "adversarial_diversifier": ("Idris", "Portfolio Manager, Diversifying Strategies", "#475569", "adversarial diversifier"),
}
ROSTER_ORDER = ["supervisor", "macro", "forecasts", "covariance", "panel", "cro", "cio"]
ASSET_SHORT = {"global_equity": ("Equity", "#4f46e5"), "private_equity": ("PE", "#7c3aed"),
               "private_credit": ("Pvt credit", "#be185d"), "non_core_real_assets": ("Non-core RA", "#c2410c"),
               "core_fixed_income": ("Fixed inc.", "#0891b2"), "core_real_assets": ("Core RA", "#a16207"),
               "tips": ("TIPS", "#0d9488")}
ASSIGNMENT = {
    "macro": "what kind of market are we in right now? Tell us what we should be positioning for.",
    "forecasts": "what returns should we expect from each asset class, and how far do the forecasting methods disagree?",
    "covariance": "where is the risk in this book, and what actually diversifies it?",
    "construction": "each of you build your best portfolio inside the client's limits, using your own approach. Then challenge two colleagues and vote.",
    "cro": "over to you. Check every proposed portfolio against the client's policy. Tell me what passes and what does not; do not pick a favourite.",
    "cio": "you have the proposals, the vote and Huda's sign-off. Choose one, or blend them, and write the recommendation for the committee.",
}
PHASE = {"macro": "Market view", "forecasts": "Market view", "covariance": "Market view", "construction": "Portfolio proposals",
         "cro": "Risk sign-off", "cio": "Recommendation"}
WORKING = {"supervisor": "is deciding the next step", "macro": "is reading the markets",
           "forecasts": "is running the return forecasts", "covariance": "is testing the risk model",
           "panel": "are building their portfolios", "cro": "is checking every portfolio against the client's policy",
           "cio": "is writing the recommendation"}
FIT = {"APPROVE": "inside every client limit and meets the return target",
       "ESCALATE": "inside every client limit, but short of the return target",
       "REJECT": "breaks a client limit"}
ASSET_WORDS = {"global_equity": "global equity", "private_equity": "private equity", "private_credit": "private credit",
               "non_core_real_assets": "non-core real assets", "core_fixed_income": "core fixed income",
               "core_real_assets": "core real assets", "tips": "TIPS"}


def pct(text: Any) -> str:
    """Show weights, returns and limits written as decimals (0.3520) as percentages (35.2%)."""
    return re.sub(r"(?<![\w.])0\.(\d{4})(?!\d)", lambda m: f"{int(m.group(1)) / 100:g}%", str(text))


def who(key: str) -> Dict[str, str]:
    if key.startswith("c:"):
        name, role, colour, _ = BUILDERS.get(key[2:], (key[2:], "Portfolio manager", "#b45309", key[2:]))
        return {"name": name, "role": role, "colour": colour}
    name, role, colour = TEAM.get(key, (key, "", "#64748b"))
    return {"name": name, "role": role, "colour": colour}


def builder_name(method: str) -> str:
    return BUILDERS.get(method, (method,))[0]


def nice(text: Any) -> str:
    """Show builders by their chat names where a check or proof refers to them by method key."""
    t = str(text)
    for method, (name, _, _, _) in BUILDERS.items():
        t = t.replace(f"'{method}'", name).replace(f"{method}:", f"{name}'s portfolio:").replace(method, name)
    for key, words in ASSET_WORDS.items():
        t = t.replace(key, words)
    return pct(t).replace("['", "").replace("']", "").replace("', '", ", ")


def _first(text: str, limit: int = 230) -> str:
    """The opening sentence of an agent's own text, trimmed. Used as the short line of a message."""
    flat = re.sub(r"\s+", " ", str(text or "")).strip()
    cut = re.split(r"(?<=[.!?])\s", flat, maxsplit=1)[0]
    return cut if len(cut) <= limit else cut[:limit].rsplit(" ", 1)[0] + "…"


def _msg(sender: str, to: str, kind: str, phase: str, text: str = "", **extra) -> Dict[str, Any]:
    return {"sender": sender, "to": to, "kind": kind, "phase": phase, "text": text or "", **extra}


def _tools(trace: List[Dict[str, Any]], agent: str) -> List[Dict[str, Any]]:
    out = []
    for e in trace:
        if e.get("agent") == agent:
            args = {k: v for k, v in e["args"].items() if k != "case_id"}
            out.append({"call": f"{e['tool']}({', '.join(f'{k}={v}' for k, v in args.items())})",
                        "result": str(e.get("result", ""))[:600]})
    return out


def _scrutiny(plan: str, stage: str) -> str:
    for line in (plan or "").splitlines():
        if line.strip().lower().startswith(f"- {stage}:"):
            return line.strip()[2:].split(":", 1)[1].strip()
    return ""


def _plan_line(plan: str) -> str:
    m = re.search(r"RATIONALE[:\s]+(.+)", plan or "")
    steps = len(re.findall(r"^\s*\d+\.", plan or "", flags=re.M))
    head = f"Team, here is how we will run this, in {steps} steps." if steps else "Team, here is how we will run this."
    return head + (f" {_first(m.group(1))}" if m else "")


def messages_for(node: str, out: Dict[str, Any], state: Dict[str, Any]) -> List[Dict[str, Any]]:
    """state = the run's state AFTER this node's output was applied."""
    out = out or {}
    msgs: List[Dict[str, Any]] = []
    if node == "initialize":
        msgs.append(_msg("system", "supervisor", "intake", "The client's request",
                         "The client's name, contacts and account number are removed. The team works on the mandate only.",
                         detail=str(state.get("request", {}).get("instruction", "")), detail_label="Request as the team sees it"))
    elif node == "supervisor":
        if out.get("supervisor_plan"):
            msgs.append(_msg("supervisor", "team", "plan", "Intake", _plan_line(out["supervisor_plan"]),
                             detail=out["supervisor_plan"], detail_label="Full plan"))
        history = out.get("plan_history") or []
        if history and str(history[-1]).startswith("REWORK"):
            n = state.get("revision_count")
            msgs.append(_msg("supervisor", "panel", "rework", "Back to the desk",
                             "Huda is right, those cannot go forward. I am re-issuing the client's current policy to the desk. "
                             "Please rebuild every portfolio against it.",
                             detail=nice(history[-1]), detail_label=f"Rework order {n}",
                             chips=[f"policy copy {state.get('construction_mandate_id')}"]))
        nxt = out.get("next_agent")
        if out.get("final_status") == "REJECT":
            msgs.append(_msg("supervisor", "committee", "stopped", "Recommendation",
                             "I have to stop here. These limits cannot all be met at once, so there is no portfolio "
                             "we can responsibly put in front of you. The policy needs to change first.",
                             bullets=[nice(r) for r in out.get("review_reasons", [])], status="REJECT"))
        elif nxt and nxt != "end":
            target = "panel" if nxt == "construction" else nxt
            chips = []
            if nxt == "construction":
                chips.append(f"policy copy {state.get('construction_mandate_id')}")
            if nxt in ("cro", "cio"):
                chips.append(f"client policy {state.get('mandate_id')}")
            point = _scrutiny(state.get("supervisor_plan", ""), nxt)
            msgs.append(_msg("supervisor", target, "task", PHASE[nxt], ASSIGNMENT[nxt], chips=chips,
                             note=f"From my plan: {point}" if point else ""))
    elif node in ("macro", "forecasts", "covariance"):
        key = {"macro": "macro_analysis", "forecasts": "forecast_analysis", "covariance": "covariance_analysis"}[node]
        agent = {"macro": "macro", "forecasts": "forecast", "covariance": "covariance"}[node]
        trace = out.get("tool_trace", [])
        tools = _tools(trace, agent) or [{"call": f"{e['tool']}(…)", "result": str(e.get("result", ""))[:600]} for e in trace]
        full = str(out.get(key, ""))
        text = _first(full)
        if node == "macro" and out.get("regime"):
            text = f"We are in a **{out['regime']}** market. " + text
        msgs.append(_msg(node, "supervisor", "note", "Market view", text, detail=full, detail_label="Full note", tools=tools))
    elif node == "construction":
        trace = out.get("tool_trace", [])
        analysis = out.get("construction_analysis") or {}
        for method, cand in (out.get("candidates") or {}).items():
            report, check = cand.get("report", {}), cand.get("own_check", {})
            text = (f"Here is mine. Expected return **{report.get('expected_return', 0):.2%}** a year, risk "
                    f"**{report.get('volatility', 0):.2%}**. By my copy of the policy it is "
                    f"{FIT.get(check.get('status'), str(check.get('status')))}.")
            rationale = analysis.get(method) if isinstance(analysis, dict) else ""
            msgs.append(_msg(f"c:{method}", "panel", "candidate", "Portfolio proposals", text, weights=cand.get("weights"),
                             detail=str(rationale or ""), chips=[f"method: {BUILDERS.get(method, ('', '', '', method))[3]}"],
                             detail_label="My reasoning",
                             tools=_tools(trace, f"construction:{method}")))
        reviews = out.get("peer_reviews") or {}
        for reviewer, r in reviews.items():
            for crit in r.get("critiques", []):
                msgs.append(_msg(f"c:{reviewer}", f"c:{crit.get('method')}", "review", "Colleagues challenge each other",
                                 str(crit.get("critique", ""))))
        for reviewer, r in reviews.items():
            order = " › ".join(builder_name(m) for m in r.get("ranking", []))
            msgs.append(_msg(f"c:{reviewer}", "panel", "vote", "Vote",
                             f"My order of preference: {order}. The one I would drop: **{builder_name(r.get('bottom'))}**."))
        tally = out.get("vote_tally") or {}
        if tally.get("ranking"):
            msgs.append(_msg("panel", "supervisor", "tally", "Vote",
                             f"The desk has voted. **{builder_name(tally['ranking'][0])}** comes out on top. Nobody could vote for their own portfolio.",
                             table=[(builder_name(m), f"score {tally.get('final_score', {}).get(m, 0):.2f}",
                                     f"{tally.get('points', {}).get(m)} vote pts") for m in tally["ranking"]]))
    elif node == "cro":
        n = len(state.get("candidates") or {})
        verdict = out.get("cro_verdict")
        violations = [nice(v) for v in out.get("policy_violations") or []]
        if violations:
            k = len(violations)
            text = (f"I cannot sign this off. **{k} portfolio{'s' if k > 1 else ''}** break{'' if k > 1 else 's'} "
                    "the client's limits, so they cannot go to the committee:")
        else:
            text = (f"Signed off on limits: all {n} portfolios stay inside the client's policy. "
                    "What I would raise with the committee is in my report.")
        note = ""
        if out.get("cro_model_verdict") not in (None, verdict):
            note = f"My own read was '{out.get('cro_model_verdict')}'. The policy check decides."
        msgs.append(_msg("cro", "supervisor", "risk sign-off", "Risk sign-off", text, bullets=violations, note=note,
                         detail=str(out.get("cro_report", "")), detail_label="Full risk report",
                         chips=[f"{n} portfolios received over A2A", f"client policy {state.get('mandate_id')}"]
                         + [f"cites {c}" for c in (out.get("cro_citations") or [])], verdict=verdict))
    elif node == "cio":
        sel, rep = out.get("selection") or {}, out.get("final_report") or {}
        members = [builder_name(m) for m in (sel.get("members") or [])]
        pick = (f"a blend of {' and '.join(members)}" if len(members) > 1 else f"{members[0]}'s portfolio") if members else "the selected portfolio"
        status = out.get("final_status")
        closing = {"APPROVE": "It meets the policy and the return target, so it can go ahead.",
                   "ESCALATE": "It respects every limit, but I need your sign-off on the points below.",
                   "REJECT": "I cannot recommend a portfolio."}.get(status, "")
        text = (f"My recommendation is **{pick}**. Expected return **{rep.get('expected_return', 0):.2%}** a year, "
                f"risk **{rep.get('volatility', 0):.2%}**. {closing}")
        msgs.append(_msg("cio", "committee", "recommendation", "Recommendation", text, weights=out.get("final_weights"),
                         bullets=[nice(r) for r in out.get("review_reasons") or []],
                         detail=str(out.get("board_memo", "")), detail_label="Read the board memo", status=status))
    for flag in out.get("bias_flags") or []:
        msgs.append(_msg("system", "team", "bias check", "Checks", str(flag)))
    return msgs
