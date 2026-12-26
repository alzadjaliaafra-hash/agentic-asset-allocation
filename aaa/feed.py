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
    "committee": ("You", "Chair, Investment Committee", "#4338ca"),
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


def _spoken(node: str, trace: List[Dict[str, Any]]) -> str:
    """An analyst's short line, said from the figures their tool returned. Empty if they cannot be read."""
    import json
    try:
        d = json.loads(trace[-1]["result"])
        if node == "macro":
            ind = d["indicators"]
            return (f"Global equities are {'up' if ind['global_equity_12m_return_pct'] >= 0 else 'down'} "
                    f"{abs(ind['global_equity_12m_return_pct']):.1f}% over twelve months, the 10-year yields "
                    f"{ind['ten_year_yield_pct']:.2f}% and the VIX is at {ind['vix']:.0f} against a five-year median of "
                    f"{ind['vix_5y_median']:.0f}.")
        if node == "forecasts":
            f, gap = d["house_forecast"], d["method_disagreement"]
            hi, lo, wide = max(f, key=f.get), min(f, key=f.get), max(gap, key=gap.get)
            return (f"Best expected return is {ASSET_WORDS[hi]} at {f[hi]:.1%} a year, lowest is {ASSET_WORDS[lo]} at "
                    f"{f[lo]:.1%}. The methods disagree most on {ASSET_WORDS[wide]}, by {gap[wide] * 100:.1f} points, "
                    "so treat that number with care.")
        if node == "covariance":
            names, c = d["asset_classes"], d["correlation"]
            pairs = [(c[i][j], names[i], names[j]) for i in range(len(names)) for j in range(i + 1, len(names))]
            top, low = max(pairs), min(pairs)
            return (f"The biggest overlap is {ASSET_WORDS[top[1]]} and {ASSET_WORDS[top[2]]}, which move together "
                    f"(correlation {top[0]:.2f}). The real diversification comes from {ASSET_WORDS[low[1]]} against "
                    f"{ASSET_WORDS[low[2]]} ({low[0]:.2f}).")
    except Exception:
        pass
    return ""


ASK = {
    "macro": "what kind of market are we in?",
    "forecasts": "what returns should we plan on from each asset class?",
    "covariance": "where is the risk in this book, and what diversifies it?",
    "construction": "build me your best portfolio inside the client's limits, each in your own style. Then challenge each other and vote.",
    "cro": "the desk's portfolios are with you. Which ones respect the client's policy?",
    "cio": "you have the proposals, the desk's vote and Huda's sign-off. What do we recommend?",
}


def _ack(nxt: str, state: Dict[str, Any]) -> str:
    """Layla's short reply to what she just heard, built from the state at that moment."""
    if nxt == "forecasts":
        return f"Thanks Omar, {state.get('regime')} it is. "
    if nxt == "covariance":
        return "Thanks Noor. "
    if nxt == "construction" and not state.get("revision_count"):
        return "Thanks Yusuf. That gives us the full picture. "
    if nxt == "cro":
        return "Good work, everyone. "
    if nxt == "cio":
        return "Thanks Huda. "
    return ""


def _desk(out: Dict[str, Any]) -> Dict[str, Any]:
    """One message for the whole desk: six portfolios, how they challenged each other, and the vote."""
    rows, challenges = [], []
    for method, cand in (out.get("candidates") or {}).items():
        report, check = cand.get("report", {}), cand.get("own_check", {})
        rows.append({"key": f"c:{method}", "name": builder_name(method), "ret": report.get("expected_return", 0),
                     "risk": report.get("volatility", 0), "fit": check.get("status"), "weights": cand.get("weights")})
    for reviewer, r in (out.get("peer_reviews") or {}).items():
        for crit in r.get("critiques", []):
            challenges.append(f"{builder_name(reviewer)} to {builder_name(crit.get('method'))}: {crit.get('critique', '')}")
    for reviewer, r in (out.get("peer_reviews") or {}).items():
        challenges.append(f"{builder_name(reviewer)} would drop {builder_name(r.get('bottom'))}; prefers "
                          + ", ".join(builder_name(m) for m in r.get("ranking", [])[:3]))
    ranking = (out.get("vote_tally") or {}).get("ranking") or []
    vote = ""
    if ranking:
        vote = f" Our vote puts **{builder_name(ranking[0])}** first" + (f" and **{builder_name(ranking[1])}** second." if len(ranking) > 1 else ".")
    steps = len(out.get("tool_trace", [])) + len(challenges)
    return _msg("panel", "supervisor", "desk", "", f"Six portfolios are in.{vote}", rows=rows,
                detail="\n".join(challenges), detail_label=f"Processed {steps} steps: calculations, challenges and ballots")


def messages_for(node: str, out: Dict[str, Any], state: Dict[str, Any]) -> List[Dict[str, Any]]:
    """state = the run's state AFTER this node's output was applied."""
    out = out or {}
    msgs: List[Dict[str, Any]] = []
    if node == "initialize":
        msgs.append({"kind": "aside", "sender": "system", "to": "team", "phase": "",
                     "text": "Compliance removed the client's name, contacts and account number before the team saw the request."})
    elif node == "supervisor":
        nxt = out.get("next_agent")
        history = out.get("plan_history") or []
        rework = bool(history and str(history[-1]).startswith("REWORK"))
        if out.get("final_status") == "REJECT":
            msgs.append(_msg("supervisor", "client", "stopped", "",
                             "I have to stop here. These limits cannot all be met at once, so there is no portfolio "
                             "we can responsibly put in front of the committee. The policy needs to change first.",
                             bullets=[nice(r) for r in out.get("review_reasons", [])], status="REJECT",
                             detail=out.get("supervisor_plan", ""), detail_label="My reasoning"))
        elif nxt and nxt != "end":
            target = "panel" if nxt == "construction" else nxt
            opening, detail, label = _ack(nxt, state), "", ""
            if out.get("supervisor_plan"):
                opening = "On it. " + _first(re.sub(r"^.*?RATIONALE[:\s]+", "", out["supervisor_plan"], flags=re.S)) + " "
                detail, label = out["supervisor_plan"], "My plan"
            if rework:
                opening = "Huda is right, those cannot go forward. I am re-issuing the client's current policy. "
                ask = "please rebuild every portfolio against it."
                detail, label = nice(history[-1]), "Rework order"
            else:
                ask = ASK[nxt]
            msgs.append(_msg("supervisor", target, "ask", "", ask, opening=opening, detail=detail, detail_label=label))
    elif node in ("macro", "forecasts", "covariance"):
        key = {"macro": "macro_analysis", "forecasts": "forecast_analysis", "covariance": "covariance_analysis"}[node]
        agent = {"macro": "macro", "forecasts": "forecast", "covariance": "covariance"}[node]
        trace = out.get("tool_trace", [])
        tools = _tools(trace, agent) or [{"call": f"{e['tool']}(…)", "result": str(e.get("result", ""))[:600]} for e in trace]
        full = str(out.get(key, ""))
        text = _spoken(node, trace) or _first(full)
        if node == "macro" and out.get("regime"):
            text = f"**{str(out['regime']).capitalize()}.** " + text
        msgs.append(_msg(node, "supervisor", "note", "", text, detail=full, detail_label="My full note", tools=tools, plain=True))
    elif node == "construction":
        msgs.append(_desk(out))
    elif node == "cro":
        n = len(state.get("candidates") or {})
        verdict = out.get("cro_verdict")
        violations = [nice(v) for v in out.get("policy_violations") or []]
        if violations:
            k = len(violations)
            text = f"I cannot sign this off. **{k} of the {n}** break the client's limits:"
        else:
            text = f"All {n} stay inside the client's limits, so they can go to Karim. My points for the committee are in the report."
        note = ""
        if out.get("cro_model_verdict") not in (None, verdict):
            note = f"My own read was '{out.get('cro_model_verdict')}'. The policy check decides."
        msgs.append(_msg("cro", "supervisor", "risk sign-off", "", text, bullets=violations, note=note, plain=True,
                         detail=str(out.get("cro_report", "")), detail_label="My full risk report", verdict=verdict))
    elif node == "cio":
        sel, rep = out.get("selection") or {}, out.get("final_report") or {}
        members = [builder_name(m) for m in (sel.get("members") or [])]
        pick = (f"a blend of {' and '.join(members)}" if len(members) > 1 else f"{members[0]}'s portfolio") if members else "the selected portfolio"
        status = out.get("final_status")
        closing = {"APPROVE": "It meets the policy and the return target, so it can go ahead.",
                   "ESCALATE": "It respects every limit, but I need your decision on this:",
                   "REJECT": "I cannot recommend a portfolio."}.get(status, "")
        text = (f"I recommend **{pick}**: expected return **{rep.get('expected_return', 0):.2%}** a year, "
                f"risk **{rep.get('volatility', 0):.2%}**. {closing}")
        msgs.append(_msg("cio", "committee", "recommendation", "", text, weights=out.get("final_weights"),
                         bullets=[nice(r) for r in out.get("review_reasons") or []] if status == "ESCALATE" else [],
                         detail=str(out.get("board_memo", "")), detail_label="Read the board memo", status=status))
    for flag in out.get("bias_flags") or []:
        msgs.append({"kind": "aside", "sender": "system", "to": "team", "phase": "", "text": f"Bias check: {flag}"})
    return msgs


# ---------- reading a typed request ----------
MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
PERMITTED_WORDS = ("equity", "credit", "fixed income", "bond", "real asset", "tips", "private")
OUTSIDE = ("cryptocurrency", "crypto", "bitcoin", "gold", "hedge funds", "hedge fund", "commodities", "commodity",
           "venture capital", "art", "wine", "nfts", "nft")


def read_request(text: str, month_ends: List[str]) -> Dict[str, Any]:
    """Pick out what the review can act on from a typed sentence. Anything not recognised is ignored,
    and `understood` says exactly what was picked up so the user can see it."""
    t = text.lower()
    found: Dict[str, Any] = {"as_of": None, "forecasts": "equilibrium", "equity_cap": None, "extra_asset": "",
                             "extra_weight": 0.05, "understood": []}
    m = re.search(r"equit\w*[^.%\d]{0,40}?(\d{1,2})\s?%|(\d{1,2})\s?%[^.%]{0,25}?equit", t)
    if m and re.search(r"cap|limit|max|cut|reduce|slash|no more than|below|under", t):
        cap = int(m.group(1) or m.group(2)) / 100
        if 0.05 <= cap <= 0.52:
            found["equity_cap"] = cap
            found["understood"].append(f"global equity capped at {cap:.0%}")
    for word in OUTSIDE:
        if re.search(rf"\b{re.escape(word)}\b", t):
            w = re.search(rf"(\d{{1,2}})\s?%(?:\s+\w+){{0,3}}?\s+{re.escape(word)}|{re.escape(word)}(?:\s+\w+){{0,3}}?\s+(\d{{1,2}})\s?%", t)
            found["extra_asset"] = word
            if w:
                found["extra_weight"] = int(w.group(1) or w.group(2)) / 100
            found["understood"].append(f"a request for {found['extra_weight']:.0%} in {word}")
            break
    y = re.search(r"\b(20(?:1[6-9]|2\d))\b", t)
    if y or "covid" in t or "pandemic" in t:
        year = int(y.group(1)) if y else 2020
        month = next((n for name, n in MONTHS.items() if re.search(rf"\b{name}", t)), 3 if not y or "covid" in t else 12)
        options = [d for d in month_ends if d <= f"{year}-{month:02d}-31"]
        if options:
            found["as_of"] = options[-1]
            found["understood"].append(f"markets as of {options[-1]}")
    if re.search(r"optimis|consultant|recent history|bullish|upbeat", t):
        found["forecasts"] = "conditional"
        found["understood"].append("return forecasts based on recent market history")
    if not found["understood"] and re.search(r"review|allocation|7 ?%|target|rebalanc|portfolio|recommend", t):
        found["understood"].append("the standard annual review on today's markets")
    return found
