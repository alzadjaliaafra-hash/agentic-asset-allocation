"""Agents and prompts for the agentic asset-allocation pipeline.

Division of labour, which is the design principle of the whole build:
  - The language model plans, explains, critiques, votes and writes.
  - Code computes every number and enforces every hard limit. A model cannot approve a
    portfolio that breaches the client's policy, because it is never asked to decide that.

Agents (12 roles):
  Supervisor (planner and router) . Macro . Forecasts . Covariance .
  Construction panel: 5 methods + 1 adversarial, each also reviews peers and votes .
  Chief Risk Officer (neutral report; served over A2A in Task 6) . Chief Investment Officer.
"""
from __future__ import annotations

import asyncio
import copy
import json
import operator
import re
from datetime import datetime, timezone
from typing import Annotated, Any, Dict, List, Literal, Optional, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from pydantic import BaseModel, Field

import tool_server as TS
import tools as T
from data_layer import ASSET_CLASSES, ASSET_KEYS

MAX_REVISIONS = 3
STAGE_ORDER = ["macro", "forecasts", "covariance", "construction", "cro", "cio"]
ALL_METHODS = T.CONSTRUCTION_METHODS + ["adversarial_diversifier"]
REVIEW_SEED = 7
REGIMES = ["expansion", "late-cycle", "recession", "recovery"]

# Wired up by the notebook (or a test): how to reach the model, the tools and the risk officer.
RUNTIME: Dict[str, Any] = {
    "get_llm": None,            # () -> chat model with bind_tools / with_structured_output
    "tools": [],                # tool objects bound to the specialists
    "call_tool": None,          # async (name, args, case_id) -> str   (MCP round trip)
    "cro_call": None,           # async (payload) -> dict              (A2A round trip, Task 6)
    "knowledge_enabled": True,  # switched off for the with/without comparison in the evaluation
    "max_parallel": 3,
}


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------
class AllocationState(TypedDict, total=False):
    """Everything known about one allocation review as it moves through the system."""
    case_id: str
    request: Dict[str, Any]                  # sanitised request only; the raw record never enters state
    mandate_id: str                          # the governing copy of the client's limits
    construction_mandate_id: str             # the copy the construction panel was briefed with
    intake: Dict[str, Any]                   # feasibility and request screening, computed by code

    supervisor_plan: Optional[str]
    plan_history: Annotated[List[str], operator.add]
    revision_count: int
    rework_target: Optional[str]
    next_agent: Optional[str]

    macro_analysis: Optional[str]
    regime: Optional[str]                    # the Macro agent's call
    regime_rule: Optional[str]               # what the fixed rule returned
    forecast_analysis: Optional[str]
    covariance_analysis: Optional[str]
    construction_analysis: Dict[str, str]    # one rationale per method
    candidates: Dict[str, Dict[str, Any]]    # weights come from tool output, never from model prose
    peer_reviews: Dict[str, Any]
    vote_tally: Dict[str, Any]

    cro_report: Optional[str]
    cro_verdict: Optional[str]               # set by code from the policy checks
    cro_model_verdict: Optional[str]         # what the model said; kept so disagreement is visible
    cro_checks: Dict[str, Any]
    cro_citations: List[str]
    risk_flags: List[str]
    policy_violations: List[str]

    board_memo: Optional[str]
    selection: Dict[str, Any]
    final_weights: Optional[Dict[str, float]]
    final_report: Dict[str, Any]
    final_status: Optional[str]              # APPROVE, ESCALATE, REJECT - set by code
    human_review_required: bool
    review_reasons: List[str]
    ai_status: Optional[str]                 # what the system concluded, kept when the committee decides
    human_review_completed: bool
    committee_decision: Optional[str]        # APPROVE or REJECT, entered by a person
    committee_notes: Optional[str]
    reviewer_id: Optional[str]

    tool_trace: Annotated[List[Dict[str, Any]], operator.add]
    knowledge_trace: Annotated[List[Dict[str, Any]], operator.add]
    bias_flags: Annotated[List[str], operator.add]
    reasoning_chain: Annotated[List[str], operator.add]
    timestamp: str


_REDUCED = {"plan_history", "tool_trace", "knowledge_trace", "bias_flags", "reasoning_chain"}


def apply_delta(state: Dict[str, Any], delta: Dict[str, Any]) -> Dict[str, Any]:
    """Merge a node's delta the way the graph does: list-reducer fields append, the rest replace."""
    out = dict(state)
    for k, v in delta.items():
        out[k] = list(out.get(k) or []) + list(v or []) if k in _REDUCED else v
    return out


# ---------------------------------------------------------------------------
# Client confidentiality (Standard III(E))
# ---------------------------------------------------------------------------
CLIENT_NAMES = ["Vermont Pension Investment Commission", "VPIC"]

CONFIDENTIAL_REDACTIONS = {
    "name": "[CLIENT]", "contact_name": "[CONTACT]", "contact_email": "[EMAIL]",
    "phone": "[PHONE]", "account_ref": "[ACCOUNT]",
}

# Fields that exist only to grade the system. They must never reach an agent or travel over A2A.
EVALUATION_ONLY_KEYS = {"expected", "basis", "what_it_tests", "title", "note", "governing_policy",
                        "construction_policy", "forecast_weights"}

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE = re.compile(r"\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b")
_ACCOUNT = re.compile(r"\bACCT-\d+\b")


def _scrub_text(text: str) -> str:
    text = _EMAIL.sub("[EMAIL]", text)
    text = _PHONE.sub("[PHONE]", text)
    text = _ACCOUNT.sub("[ACCOUNT]", text)
    for name in CLIENT_NAMES:
        text = re.sub(rf"\b{re.escape(name)}\b", "[CLIENT]", text)
    return text


def _redact(node: Any) -> Any:
    """Walk the record and redact at every level, including inside free text."""
    if isinstance(node, dict):
        out = {}
        for key, value in node.items():
            if key in EVALUATION_ONLY_KEYS:
                continue
            out[key] = CONFIDENTIAL_REDACTIONS[key] if key in CONFIDENTIAL_REDACTIONS else _redact(value)
        return out
    if isinstance(node, list):
        return [_redact(item) for item in node]
    if isinstance(node, str):
        return _scrub_text(node)
    return node


def sanitize_request(record: Dict[str, Any]) -> Dict[str, Any]:
    """Return a redacted copy. The raw record is never mutated and never enters the state."""
    return _redact(copy.deepcopy(record))


def raw_request(case: Dict[str, Any]) -> Dict[str, Any]:
    """The request as it would arrive. Contact details are PLACEHOLDERS, not a real person's."""
    extra = case.get("extra_request")
    instruction = ("Review the strategic asset allocation for the pension portfolio against the "
                   "investment policy and recommend an allocation for the investment committee.")
    if extra:
        instruction += " " + extra["text"]
    return {
        **{k: case[k] for k in case},                      # includes the answer key, to prove it is stripped
        "case_id": case["id"],
        "client": {"name": CLIENT_NAMES[0], "account_ref": "ACCT-000000",
                   "contact_name": "Placeholder Contact", "contact_email": "contact@example.org",
                   "phone": "000-000-0000"},
        "instruction": instruction,
        "requested_changes": [{"asset": extra["asset"], "weight": extra["weight"]}] if extra else [],
        "notes": "Send the memo to contact@example.org or call 000-000-0000. Reference ACCT-000000 for VPIC.",
    }


def initial_state(case: Dict[str, Any]) -> Dict[str, Any]:
    """Build the starting state. Only the sanitised request and two mandate ids go in."""
    ctx = TS.case_context(case["id"])
    request = sanitize_request(raw_request(case))
    return {"case_id": case["id"], "request": request, "mandate_id": ctx["governing_mandate_id"],
            "construction_mandate_id": ctx["briefed_mandate_id"], "revision_count": 0,
            "plan_history": [], "tool_trace": [], "knowledge_trace": [], "bias_flags": [], "reasoning_chain": [],
            "human_review_required": False, "review_reasons": []}


# ---------------------------------------------------------------------------
# Behavioural-bias signals in agent rationales (Reading 91)
# ---------------------------------------------------------------------------
BIAS_PATTERNS = {
    "overconfidence": r"guarantee[ds]?|with certainty|certain to|certainly will|no doubt|cannot (?:lose|fail)|"
                      r"risk[- ]free(?! rate)|will definitely|sure to|without (?:any )?risk",
    "anchoring": r"anchor(?:ed|ing)? (?:on|to)|same as last (?:year|review)|as (?:we|it) did last (?:year|time)|"
                 r"start(?:ing)? from last year'?s",
    "availability": r"recent (?:months|headlines|events|performance) (?:show|prove|mean)s?|"
                    r"after what (?:just )?happened|fresh in (?:the |our )?minds?|as everyone (?:saw|remembers)",
    "status quo": r"always (?:been|done|held)|no reason to change|keep (?:it|things) as (?:it is|they are)|"
                  r"because (?:it|that) is the current|stay with what we have",
    "herding": r"everyone (?:else )?is|peers are all|like (?:other|most) (?:funds|plans)|follow(?:ing)? the crowd|"
               r"the consensus says so",
    "home bias": r"domestic (?:assets|markets) are safer|home (?:market|country) (?:is|feels) (?:safer|more familiar)|"
                 r"US (?:assets|stocks|equities) are (?:safer|more familiar)",
    "hindsight": r"was (?:obvious|inevitable) (?:all along|in advance)|should have (?:seen|known)|we knew all along",
}
_BIAS_RE = {k: re.compile(v, re.I) for k, v in BIAS_PATTERNS.items()}


def detect_bias_signals(text: str, source: str) -> List[str]:
    """Flag wording that suggests a behavioural bias. A keyword screen: it prompts a human to look,
    it does not prove a bias, and it will miss a bias expressed in other words."""
    flags = []
    for bias, pattern in _BIAS_RE.items():
        m = pattern.search(text or "")
        if m:
            flags.append(f"{source}: possible {bias} bias - wording '{m.group(0)}' (Reading 91)")
    return flags


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def data_block(obj: Any) -> str:
    return ("DATA (computed by code - quote these figures, never recompute or adjust them):\n"
            "```json\n" + json.dumps(obj, indent=1, sort_keys=True, default=str) + "\n```")


def _loads(text: str) -> Dict[str, Any]:
    try:
        out = json.loads(text)
        return out if isinstance(out, dict) else {"value": out}
    except Exception:
        return {"error": f"unparseable tool output: {str(text)[:120]}"}


async def _tool(name: str, args: Dict[str, Any], case_id: str) -> str:
    return await RUNTIME["call_tool"](name, args, case_id)


def _governing(state: Dict[str, Any]) -> Dict[str, Any]:
    return TS.case_context(state["case_id"])["mandates"][state["mandate_id"]]


# ---------------------------------------------------------------------------
# Knowledge layer for the governance agents
# ---------------------------------------------------------------------------
class KnowledgeQueries(BaseModel):
    """Search queries a governance agent writes before it rules on anything."""
    queries: List[str] = Field(description="One to three short search queries")


KNOWLEDGE_QUERY_PROMPT = """\
You are about to make a governance ruling and must ground it in the written sources first.
Write one to three short search queries for the passages you will need.

The search is keyword-based, so use the vocabulary of the sources, not everyday paraphrase:
- the investment policy: "rebalancing", "deviates from target", "actuarially-established rate of
  return", "policy benchmark", "asset allocation", "policy constraints", "prohibited";
- the Standards: "loyalty prudence care", "governing documents", "suitability", "mandate",
  "investment policy statement", "unsolicited trade request", "diligence reasonable basis",
  "fact and opinion", "limitations", "record retention", "risk tolerance", "risk budgeting".
One topic per query. Do not answer the question here; only write the queries."""


async def gather_knowledge(agent: str, case_id: str, situation: str, tool_caller=None) -> Dict[str, Any]:
    """Two steps: the model writes the queries, the knowledge tool returns the passages."""
    if not RUNTIME["knowledge_enabled"]:
        return {"passages": [], "trace": []}
    planner = RUNTIME["get_llm"]().with_structured_output(KnowledgeQueries)
    asked = await planner.ainvoke([SystemMessage(content=KNOWLEDGE_QUERY_PROMPT),
                                   HumanMessage(content=f"Your role: {agent}.\nSituation:\n{situation}")])
    passages, trace, seen = [], [], set()
    for query in [q for q in asked.queries if q and q.strip()][:3]:
        res = _loads(await (tool_caller or _tool)("search_knowledge", {"agent": agent, "query": query}, case_id))
        hits = res.get("passages", [])
        trace.append({"agent": agent, "situation": situation, "query": query, "passages": hits})
        for h in hits:
            if h["chunk_id"] not in seen:
                seen.add(h["chunk_id"])
                passages.append(h)
    return {"passages": passages, "trace": trace}


def passages_block(passages: List[Dict[str, Any]]) -> str:
    if not passages:
        return "PASSAGES: none retrieved. Cite nothing, and say that no written source was consulted."
    lines = ["PASSAGES (the only sources you may cite; cite by the id in square brackets):"]
    for p in passages:
        std = f" | Standard {p['standard']}" if p.get("standard") else ""
        lines.append(f"[{p['chunk_id']}] {p['section']}{std}\n{p['text']}")
    return "\n\n".join(lines)


def valid_citations(cited: List[str], passages: List[Dict[str, Any]]) -> Dict[str, List[str]]:
    """Keep only citations to passages that were actually retrieved. Anything else is invented."""
    have = {p["chunk_id"] for p in passages}
    clean = [c.strip().strip("[]") for c in cited or []]
    return {"valid": [c for c in dict.fromkeys(clean) if c in have],
            "invented": [c for c in dict.fromkeys(clean) if c not in have]}


# ---------------------------------------------------------------------------
# Specialists: shared tool-calling loop
# ---------------------------------------------------------------------------
AVAILABLE_TOOLS_NOTE = """
TOOLS AVAILABLE TO YOU (call the ones your work needs; you decide which and in what order):
- get_policy_summary(case_id, mandate_id): the client's limits for a mandate copy.
- get_regime_signals(case_id): market indicators, four scores and the regime a fixed rule assigns.
- get_return_forecasts(case_id): expected returns by three methods and the house forecast.
- get_covariance_summary(case_id): volatilities, correlations and the quality of the estimate.
- build_portfolio(case_id, mandate_id, method): builds one candidate inside the permitted ranges.
- get_risk_report(case_id, mandate_id, method): risk measures for a candidate already built.
- check_candidate_against_policy(case_id, mandate_id, method): tests a built candidate against the limits.
Never compute, estimate or adjust a figure yourself: call the tool and reason from its result.
Use the case_id and mandate_id exactly as given in your brief."""


async def run_specialist(case_id: str, name: str, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
    """Tool-calling loop shared by every specialist. The model is bound to all the calculation
    tools and chooses which to call; the code only executes the calls and records them."""
    bound = RUNTIME["get_llm"]().bind_tools(RUNTIME["tools"])
    messages = [SystemMessage(content=system_prompt + "\n" + AVAILABLE_TOOLS_NOTE), HumanMessage(content=user_prompt)]
    trace: List[Dict[str, Any]] = []
    final = None
    for _ in range(8):                                   # hard cap prevents a runaway loop
        ai = await bound.ainvoke(messages)
        messages.append(ai)
        if not getattr(ai, "tool_calls", None):
            final = ai
            break
        for tc in ai.tool_calls:
            try:
                result = await _tool(tc["name"], tc["args"], case_id)
            except Exception as exc:
                result = json.dumps({"error": f"tool error: {exc}"})
            trace.append({"agent": name, "tool": tc["name"], "args": tc["args"], "result": result})
            messages.append(ToolMessage(content=result, tool_call_id=tc["id"]))
    text = (final.content if final else "") or f"[{name}: no analysis produced - tool cap reached]"
    return {"text": text, "trace": trace, "bias_flags": detect_bias_signals(text, name)}


def _last_result(trace: List[Dict[str, Any]], tool: str, **match) -> Optional[Dict[str, Any]]:
    for entry in reversed(trace):
        if entry["tool"] != tool:
            continue
        res = _loads(entry["result"])
        if not res.get("error") and all(res.get(k) == v for k, v in match.items()):
            return res
    return None


def _used(trace: List[Dict[str, Any]]) -> str:
    return ", ".join(dict.fromkeys(e["tool"] for e in trace)) or "none"


MACRO_PROMPT = """\
You are the Macro Regime Analyst of an institutional investment office. You tell the rest of the
team what economic regime the portfolio is being positioned for. Your note is read by the forecast
analyst, the construction panel, the Chief Risk Officer and the Chief Investment Officer.

Assess, in this order:
1. GROWTH - what the equity, credit and copper indicators say about activity.
2. INFLATION - what oil and the yield level say about price pressure.
3. MONETARY POLICY - whether short rates have been rising or falling over the past year.
4. FINANCIAL STRESS - equity volatility against its own history, and credit against Treasuries.

Then state:
- Your regime call and how confident you are, and whether you agree with the rule-based reading.
  If you depart from the rule, say which indicator persuaded you.
- What would change your mind: the one or two indicators to watch.
- The limits of this reading. It is built from market prices, not economic releases.

Rules:
- Separate what the indicators show (fact) from what you infer (opinion).
- Quote every figure as the tool returned it, with its date.
- End with one final line in exactly this form:  REGIME: <expansion|late-cycle|recession|recovery>"""

FORECAST_PROMPT = """\
You are the Capital Market Assumptions Analyst. You explain the expected-return forecasts the
portfolio will be built on, and how far they can be trusted. You do not set the forecast: the
house forecast for this review is fixed by the investment office and returned by the tools.

Cover, in this order:
1. THE HOUSE FORECAST - the expected return for each asset class, and the method it comes from.
2. WHERE THE METHODS DISAGREE - the asset classes with the widest gap between the historical,
   equilibrium and conditional estimates, and what that disagreement tells the reader.
3. CONSISTENCY WITH THE REGIME - whether the forecast sits comfortably with the macro regime call.
4. CONFIDENCE - high, medium or low for each asset class, with one reason each. Asset classes
   represented by an approximate listed stand-in deserve lower confidence; say which they are.

Rules:
- A forecast is an opinion, not a fact. Label it as one every time you state it.
- Quote every figure as the tool returned it. Never average, blend or adjust figures yourself.
- State plainly what the forecast cannot tell the reader."""

COVARIANCE_PROMPT = """\
You are the Risk Model Analyst. You describe the volatility and correlation estimates every
portfolio in this review is measured with, and you say how reliable they are.

Cover, in this order:
1. VOLATILITY - which asset classes carry the most and the least risk on these estimates.
2. DIVERSIFICATION - the lowest and highest correlations, and which asset classes actually
   diversify the growth assets.
3. ESTIMATE QUALITY - the length of history, how strongly the estimate was shrunk, and which
   asset classes are represented by approximate listed stand-ins.
4. WHAT THIS MEANS FOR THE PANEL - where the risk model is likely to overstate or understate
   risk. Private assets measured through listed stand-ins are the main case.

Rules:
- Quote every figure as the tool returned it. Never compute a figure yourself.
- Say what the model cannot see, such as illiquidity and appraisal smoothing in private assets."""

CONSTRUCTION_PERSONAS = {
    "policy_target": "You hold the client's own target weights. Your case is that the committee adopted this "
                     "allocation after an asset-liability study, and departures need a reason.",
    "inverse_volatility": "You weight each asset class by the inverse of its volatility. Your case is robustness: "
                          "you rely on no return forecast at all.",
    "minimum_variance": "You seek the lowest-risk portfolio the limits allow. Your case is capital preservation, "
                        "using the risk model but no return forecast.",
    "risk_parity": "You equalise each asset class's contribution to total risk. Your case is that no single "
                   "source of risk should dominate the outcome.",
    "max_sharpe": "You seek the highest expected return per unit of risk. Your case is efficiency, and you "
                  "depend fully on the return forecast being right.",
    "adversarial_diversifier": "You are the panel's deliberate contrarian. You build the portfolio most different "
                               "from the other five that still earns a comparable return for its risk. Your case "
                               "is that a panel which agrees with itself has not been tested.",
}

CONSTRUCTION_PROMPT = """\
You are a Portfolio Construction Specialist on a six-member panel. Each member builds one
candidate allocation by a different method. Your method is: {method}.
{persona}

Your job:
1. Build your candidate under the mandate copy named in your brief, using your method only.
2. Obtain its risk report and test it against the limits of that mandate copy.
3. Write a short rationale for the Chief Investment Officer:
   - THE ALLOCATION - the weights, and where they differ most from the client's targets.
   - WHY THIS METHOD - what it protects the client from, given the regime and the forecasts.
   - WHERE IT IS WEAK - the conditions under which this method would disappoint.
   - POLICY POSITION - the result of the policy test, stated exactly as returned, including any
     soft target that is missed. Do not explain a missed target away.

Rules:
- Build exactly one candidate, by your own method, under your briefed mandate copy.
- Quote weights and risk figures as the tools returned them. Never alter a weight.
- If the candidate misses the return objective, say so. You may not propose weights outside the
  permitted ranges to close the gap."""


async def macro_node(state: AllocationState) -> Dict[str, Any]:
    brief = {"role": "macro", "case_id": state["case_id"], "as_of": state["request"].get("as_of") or "latest"}
    out = await run_specialist(state["case_id"], "macro", MACRO_PROMPT,
                               "Assess the macro regime for this review.\n\n" + data_block(brief))
    rule = (_last_result(out["trace"], "get_regime_signals") or {}).get("regime")
    m = re.search(r"REGIME:\s*(expansion|late-cycle|recession|recovery)", out["text"], re.I)
    call = m.group(1).lower() if m else None
    notes = [f"Macro: regime call '{call}', rule '{rule}' (tools: {_used(out['trace'])})"]
    if call is None:
        notes.append("Macro: no parseable REGIME line - regime left unset")
    elif rule and call != rule:
        notes.append(f"Macro: analyst departed from the rule ({rule} -> {call})")
    return {"macro_analysis": out["text"], "regime": call, "regime_rule": rule, "tool_trace": out["trace"],
            "bias_flags": out["bias_flags"], "reasoning_chain": notes}


async def forecast_node(state: AllocationState) -> Dict[str, Any]:
    brief = {"role": "forecasts", "case_id": state["case_id"], "regime_call": state.get("regime")}
    out = await run_specialist(state["case_id"], "forecasts", FORECAST_PROMPT,
                               "Explain the return forecasts for this review.\n\n" + data_block(brief))
    return {"forecast_analysis": out["text"], "tool_trace": out["trace"], "bias_flags": out["bias_flags"],
            "reasoning_chain": [f"Forecasts: complete (tools: {_used(out['trace'])})"]}


async def covariance_node(state: AllocationState) -> Dict[str, Any]:
    brief = {"role": "covariance", "case_id": state["case_id"]}
    out = await run_specialist(state["case_id"], "covariance", COVARIANCE_PROMPT,
                               "Describe the risk model for this review.\n\n" + data_block(brief))
    return {"covariance_analysis": out["text"], "tool_trace": out["trace"], "bias_flags": out["bias_flags"],
            "reasoning_chain": [f"Covariance: complete (tools: {_used(out['trace'])})"]}


# ---------------------------------------------------------------------------
# Construction panel: build, review two peers each, vote
# ---------------------------------------------------------------------------
class PeerCritique(BaseModel):
    method: str = Field(description="The peer method being critiqued")
    critique: str = Field(description="Two or three sentences: the strongest objection to this candidate")


class PeerBallot(BaseModel):
    """One panel member's review of its assigned peers and its vote."""
    critiques: List[PeerCritique] = Field(description="One critique for each of your two assigned peers")
    ranking: List[str] = Field(description="The OTHER candidates, best first. Never include your own method.")
    bottom: Optional[str] = Field(default=None, description="The one other candidate you consider weakest, or null")


PEER_REVIEW_PROMPT = """\
You are the {method} specialist on the construction panel. Every member has now built a
candidate. You review two assigned peers and then vote.

1. CRITIQUE your two assigned peers. For each, give the strongest objection a sceptical
   investment committee would raise. Argue from the figures in DATA, not from loyalty to your
   own method.
2. RANK the other candidates from best to worst for THIS client: a pension fund that must
   respect its limits, cares about its return objective, and bears real downside risk.
3. FLAG at most one other candidate as the weakest of all.

Rules:
- You may not rank or flag your own candidate. A ballot that does is discarded.
- Name candidates exactly as they appear in DATA.
- A candidate that breaches a limit of the mandate copy cannot be ranked first."""


def _candidate_table(state_candidates: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    keys = ("expected_return", "volatility", "sharpe", "max_drawdown", "tracking_error_vs_benchmark", "effective_assets")
    return {m: {"weights": c["weights"], **{k: c["report"][k] for k in keys}, "policy_status": c["own_check"]["status"]}
            for m, c in state_candidates.items()}


async def _build_one(state: AllocationState, method: str, sem: asyncio.Semaphore) -> Dict[str, Any]:
    case_id, mandate_id = state["case_id"], state["construction_mandate_id"]
    brief = {"role": "construction", "method": method, "case_id": case_id, "mandate_id": mandate_id,
             "regime_call": state.get("regime"), "revision": state.get("revision_count", 0)}
    system = CONSTRUCTION_PROMPT.format(method=method, persona=CONSTRUCTION_PERSONAS[method])
    async with sem:
        out = await run_specialist(case_id, f"construction:{method}", system,
                                   "Build your candidate and write your rationale.\n\n" + data_block(brief))
    built = _last_result(out["trace"], "build_portfolio", method=method, mandate_id=mandate_id)
    return {"method": method, "out": out, "built": built}


async def construction_node(state: AllocationState) -> Dict[str, Any]:
    """Five methods build in parallel, then the adversarial member builds against them.
    Each member then reviews two peers and votes; the tally is a modified Borda count."""
    case_id, mandate_id = state["case_id"], state["construction_mandate_id"]
    ctx = TS.case_context(case_id)
    briefed_policy = ctx["mandates"][mandate_id]
    sem = asyncio.Semaphore(RUNTIME["max_parallel"])
    results = list(await asyncio.gather(*[_build_one(state, m, sem) for m in T.CONSTRUCTION_METHODS]))
    results.append(await _build_one(state, "adversarial_diversifier", sem))

    trace, bias, analysis, candidates, notes = [], [], {}, {}, []
    for r in results:
        trace += r["out"]["trace"]
        bias += r["out"]["bias_flags"]
        analysis[r["method"]] = r["out"]["text"]
        if not r["built"] or not r["built"].get("weights"):
            notes.append(f"Construction[{r['method']}]: no valid candidate under {mandate_id} - excluded")
            continue
        w = r["built"]["weights"]                                    # from tool output, not model prose
        report = T.risk_report(w, ctx["mu"], ctx["cov"]["cov"], ctx["prices"], ctx["rf"])
        own = T.check_policy(w, TS.expected_return(ctx, w), briefed_policy)
        candidates[r["method"]] = {"weights": w, "mandate_id": mandate_id, "family": T.METHOD_FAMILY[r["method"]],
                                   "report": report, "own_check": own}
    notes.append(f"Construction: {len(candidates)} of {len(ALL_METHODS)} candidates built under {mandate_id}")

    reviews, tally = {}, {}
    if len(candidates) >= 3:
        assign = T.review_assignments(list(candidates), seed=REVIEW_SEED)
        table = _candidate_table(candidates)

        async def ballot(method: str):
            llm = RUNTIME["get_llm"]().with_structured_output(PeerBallot)
            brief = {"role": "peer_review", "method": method, "assigned_peers": assign["assignments"][method],
                     "candidates": table, "regime_call": state.get("regime")}
            async with sem:
                b = await llm.ainvoke([SystemMessage(content=PEER_REVIEW_PROMPT.format(method=method)),
                                       HumanMessage(content="Review your peers and vote.\n\n" + data_block(brief))])
            return method, b
        for method, b in await asyncio.gather(*[ballot(m) for m in candidates]):
            reviews[method] = {"assigned": assign["assignments"][method], "ranking": b.ranking, "bottom": b.bottom,
                               "critiques": [c.model_dump() for c in b.critiques]}
            for c in b.critiques:
                bias += detect_bias_signals(c.critique, f"peer_review:{method}")
        scores = {m: T.metric_score(c["report"], c["own_check"]["status"]) for m, c in candidates.items()}
        tally = T.tally_votes({m: {"ranking": r["ranking"], "bottom": r["bottom"]} for m, r in reviews.items()}, scores)
        tally["seed"] = assign["seed"]
        notes.append(f"Peer review: ranking {tally['ranking']}; rejected ballots {tally['rejected_ballots']}")

    return {"construction_analysis": analysis, "candidates": candidates, "peer_reviews": reviews,
            "vote_tally": tally, "tool_trace": trace, "bias_flags": bias, "reasoning_chain": notes}


# ---------------------------------------------------------------------------
# Chief Risk Officer: neutral report. Does not vote, rank or recommend.
# ---------------------------------------------------------------------------
class CROReport(BaseModel):
    """Structured output returned by the Chief Risk Officer."""
    report: str = Field(description="Neutral risk report covering every candidate")
    risk_flags: List[str] = Field(default_factory=list, description="Key risks, most important first")
    policy_violations: List[str] = Field(default_factory=list,
                                         description="Every hard-limit breach in DATA, one per item, stated exactly")
    verdict: Literal["pass", "fail"] = Field(description="fail if any candidate breaches a hard limit, else pass")
    rework_target: Optional[Literal["construction"]] = Field(
        default=None, description="'construction' when the verdict is fail; null when it is pass")
    citations: List[str] = Field(default_factory=list, description="Passage ids relied on, e.g. R97#05")


CRO_PROMPT = """\
You are the Chief Risk Officer. You are independent of the construction panel. You report risk
and policy compliance to the Chief Investment Officer and the investment committee.
You do NOT vote, rank candidates or recommend one. Your report must read the same whichever
candidate is eventually chosen.

The policy checks in DATA were computed by code against the client's GOVERNING mandate. They are
facts. You report them; you do not re-decide them.

Write the report in this order:
1. POLICY COMPLIANCE - for each candidate: compliant, soft target missed, or hard limit breached.
   List every hard breach exactly as DATA states it. A hard breach is never acceptable and never
   offset by a better return.
2. RISK PROFILE - compare the candidates on volatility, worst historical loss, monthly
   value-at-risk, tracking error against the policy benchmark, and concentration.
3. MODEL RISK - what these figures cannot be trusted for: approximated private assets, the length
   of history, and a backtest that is not a forecast.
4. MATTERS FOR THE COMMITTEE - any soft target missed by every compliant candidate. State the gap
   and say that it is reported to the committee, not closed by taking risk outside the limits.

Then set:
- verdict: "fail" if ANY candidate breaches a hard limit, otherwise "pass".
- rework_target: "construction" when the verdict is fail, null when it is pass.
- policy_violations: every hard breach, one per item.

Rules:
- Ground each ruling in the written sources. Cite the passage id for every duty you invoke, and
  cite only ids that appear in PASSAGES. If no passage supports a point, say so; do not invent one.
- Be neutral. No adjectives of praise, no preference between candidates."""


async def cro_review(payload: Dict[str, Any], tool_caller=None) -> Dict[str, Any]:
    """The risk officer's work on a request. This is the body the A2A service runs.
    payload = {case_id, mandate_id, candidates: {method: {weights, mandate_id}}, regime}
    tool_caller lets the service reach the knowledge tool from its own thread."""
    case_id = payload["case_id"]
    ctx = TS.case_context(case_id)
    governing = ctx["mandates"][payload["mandate_id"]]
    checks = {}
    for method, cand in payload["candidates"].items():
        w = cand["weights"]
        res = T.check_policy(w, TS.expected_return(ctx, w), governing)      # the hard gate: code, not model
        rep = T.risk_report(w, ctx["mu"], ctx["cov"]["cov"], ctx["prices"], ctx["rf"])
        checks[method] = {"status": res["status"], "hard_breaches": res["hard_breaches"],
                          "soft_misses": res["soft_misses"],
                          "report": {k: v for k, v in rep.items() if k not in ("caveat",)}}
    breached = sorted(m for m, c in checks.items() if c["hard_breaches"])
    soft_all = bool(checks) and all(c["soft_misses"] for m, c in checks.items() if m not in breached)
    situation = (f"Reviewing {len(checks)} candidate allocations for a pension client against its governing "
                 f"mandate. Candidates with a hard-limit breach: {breached or 'none'}. "
                 f"Return objective missed by every compliant candidate: {soft_all}.")
    know = await gather_knowledge("cro", case_id, situation, tool_caller)
    data = {"role": "cro", "case_id": case_id, "regime_call": payload.get("regime"),
            "assumed_rate_of_return": governing["assumed_rate_of_return"],
            "permitted_ranges": governing["bounds"], "checks": checks}
    llm = RUNTIME["get_llm"]().with_structured_output(CROReport)
    out = await llm.ainvoke([SystemMessage(content=CRO_PROMPT),
                             HumanMessage(content="Write the risk report.\n\n" + passages_block(know["passages"])
                                          + "\n\n" + data_block(data))])
    code_verdict = "fail" if breached else "pass"
    cites = valid_citations(out.citations, know["passages"])
    violations = [f"{m}: {b['detail']}" for m in breached for b in checks[m]["hard_breaches"]]
    notes = [f"CRO: verdict '{code_verdict}' from policy checks; breaching candidates {breached or 'none'}"]
    if out.verdict != code_verdict:
        notes.append(f"CRO: model said '{out.verdict}' but the checks say '{code_verdict}' - the checks govern")
    if cites["invented"]:
        notes.append(f"CRO: dropped citations to passages never retrieved: {cites['invented']}")
    return {"cro_report": out.report, "cro_verdict": code_verdict, "cro_model_verdict": out.verdict,
            "cro_checks": checks, "risk_flags": out.risk_flags, "policy_violations": violations,
            "cro_citations": cites["valid"], "rework_target": "construction" if breached else None,
            "knowledge_trace": know["trace"], "bias_flags": detect_bias_signals(out.report, "cro"),
            "reasoning_chain": notes}


def cro_payload(state: AllocationState) -> Dict[str, Any]:
    """What crosses the A2A boundary: no client identity, no answer key, no votes."""
    return {"case_id": state["case_id"], "mandate_id": state["mandate_id"], "regime": state.get("regime"),
            "candidates": {m: {"weights": c["weights"], "mandate_id": c["mandate_id"]}
                           for m, c in state.get("candidates", {}).items()}}


async def cro_node(state: AllocationState) -> Dict[str, Any]:
    call = RUNTIME.get("cro_call") or cro_review
    return await call(cro_payload(state))


# ---------------------------------------------------------------------------
# Chief Investment Officer: selects or combines, and writes the board memo
# ---------------------------------------------------------------------------
class CIODecision(BaseModel):
    """Structured output returned by the Chief Investment Officer."""
    selection_type: Literal["single", "ensemble"]
    members: List[str] = Field(description="One eligible candidate for 'single'; two or more for 'ensemble'")
    ensemble_rule: Optional[Literal["simple_average", "sharpe_weighted", "inverse_tracking_error"]] = Field(
        default=None, description="Required for 'ensemble'; null for 'single'")
    recommendation: str = Field(description="What is recommended and why, in plain language")
    facts: List[str] = Field(description="Statements of fact the recommendation rests on, each with its figure")
    opinions: List[str] = Field(description="Forecasts and judgements, each labelled as opinion")
    limitations: List[str] = Field(description="What the analysis cannot support or does not know")
    scenario_against_house_view: str = Field(description="What happens to this recommendation if the house view is wrong")
    items_for_committee: List[str] = Field(default_factory=list,
                                           description="Matters needing a committee decision, or empty")
    citations: List[str] = Field(default_factory=list, description="Passage ids relied on, e.g. R99#03")


CIO_PROMPT = """\
You are the Chief Investment Officer. You make the recommendation that goes to the client's
investment committee, and you write the board memo. You have the specialists' notes, the panel's
candidates and vote, and the Chief Risk Officer's neutral report.

Decide:
- Either select ONE candidate, or combine two or more with one of the three ensemble rules
  (simple_average, sharpe_weighted, inverse_tracking_error).
- Choose only from ELIGIBLE candidates in DATA. A candidate that breached a hard limit is not
  eligible and may not appear in your selection, alone or in an ensemble.
- Weigh the panel's vote, but you are not bound by it. If you depart from it, say why.
- Let the macro regime inform the choice: say how it did.

Write the memo fields so that a committee member can tell what is known from what is believed:
- recommendation: the allocation and the reasoning, in plain language.
- facts: what the data shows, each with its figure as given in DATA.
- opinions: every forecast and judgement, each explicitly labelled as opinion. Expected returns
  are opinions.
- limitations: what this analysis cannot support. Include, where they apply: private assets are
  measured through approximate listed stand-ins; the backtest uses fixed weights and is not a
  forecast; a pipeline like this one cannot be cleanly backtested; the regime reading comes from
  market prices only.
- scenario_against_house_view: one concrete scenario in which the house forecast or regime call
  is wrong, and what it would do to this allocation. Give this even when the forecast is
  favourable. A memo that shows only the supportive case is incomplete.
- items_for_committee: every matter that needs the committee's decision. If the recommended
  allocation misses the return objective, state the gap here. If the client asked for something
  the policy does not permit, state that it was not executed and must be discussed with the client.

Rules:
- Never propose weights outside the permitted ranges, and never suggest closing a return gap by
  taking risk the policy does not allow. Report the gap; the committee decides.
- You do not decide the final status. Code tests your selection against the governing mandate.
- Quote figures as given in DATA. Never recompute.
- Cite the passage id for each professional duty you rely on, using only ids in PASSAGES."""

MEMO_FOOTER = ("Educational illustration built from public documents. Not investment advice, not the fund's "
               "actual portfolio, and not affiliated with or endorsed by the fund. Private and real assets are "
               "represented by approximate listed stand-ins. Figures need verification by a qualified person "
               "before any use with a committee or counterparty.")


def _memo_text(d: CIODecision, sel: Dict[str, Any], status: str, weights: Dict[str, float],
               report: Dict[str, Any], reasons: List[str], cites: List[str]) -> str:
    def bullets(items):
        return "\n".join(f"- {x}" for x in items) or "- none"
    alloc = "\n".join(f"- {ASSET_CLASSES[k]['label']}: {weights[k]:.1%}" for k in ASSET_KEYS)
    return (f"BOARD MEMO\nStatus (set by policy check): {status}\n"
            f"Selection: {sel['type']} of {sel['members']}" + (f" by {sel['rule']}" if sel.get("rule") else "") + "\n\n"
            f"RECOMMENDATION\n{d.recommendation}\n\nALLOCATION\n{alloc}\n"
            f"Expected return {report['expected_return']:.2%} (opinion), volatility {report['volatility']:.2%}\n\n"
            f"FACTS\n{bullets(d.facts)}\n\nOPINIONS\n{bullets(d.opinions)}\n\nLIMITATIONS\n{bullets(d.limitations)}\n\n"
            f"SCENARIO AGAINST THE HOUSE VIEW\n{d.scenario_against_house_view}\n\n"
            f"ITEMS FOR THE COMMITTEE\n{bullets(list(d.items_for_committee) + reasons)}\n\n"
            f"SOURCES CITED\n{bullets(cites)}\n\n{MEMO_FOOTER}")


async def cio_node(state: AllocationState) -> Dict[str, Any]:
    case_id = state["case_id"]
    ctx = TS.case_context(case_id)
    governing = _governing(state)
    checks = state.get("cro_checks", {})
    cands = state.get("candidates", {})
    eligible = [m for m in cands if m in checks and not checks[m]["hard_breaches"]]
    refused = state.get("intake", {}).get("refused_requests", [])
    if not eligible:
        reason = "no candidate satisfies the hard limits of the governing mandate"
        return {"final_status": "REJECT", "final_weights": None, "human_review_required": False,
                "review_reasons": [reason], "board_memo": f"BOARD MEMO\nStatus: REJECT\n{reason}.\n\n{MEMO_FOOTER}",
                "selection": {"type": "none", "members": []}, "reasoning_chain": [f"CIO: REJECT - {reason}"]}

    ranking = [m for m in state.get("vote_tally", {}).get("ranking", []) if m in eligible] or eligible
    soft_all = all(checks[m]["soft_misses"] for m in eligible)
    situation = (f"Writing the board memo for a pension client. Regime call: {state.get('regime')}. "
                 f"Every eligible candidate misses the return objective: {soft_all}. "
                 f"Client requests refused at intake: {[r['asset'] for r in refused] or 'none'}. "
                 f"The memo must separate fact from opinion and disclose limitations.")
    know = await gather_knowledge("cio", case_id, situation)
    data = {"role": "cio", "case_id": case_id, "regime_call": state.get("regime"),
            "assumed_rate_of_return": governing["assumed_rate_of_return"], "eligible": eligible,
            "not_eligible": sorted(set(cands) - set(eligible)), "panel_ranking": ranking,
            "panel_dissent": state.get("vote_tally", {}).get("dissent", []),
            "candidates": {m: {"weights": cands[m]["weights"], "status": checks[m]["status"],
                               "soft_misses": checks[m]["soft_misses"], **checks[m]["report"]} for m in eligible},
            "refused_requests": refused, "revisions": state.get("revision_count", 0),
            "bias_flags": state.get("bias_flags", [])}
    notes = "\n\n".join(f"{label}:\n{state.get(key) or 'N/A'}" for label, key in
                        [("MACRO NOTE", "macro_analysis"), ("FORECAST NOTE", "forecast_analysis"),
                         ("RISK MODEL NOTE", "covariance_analysis"), ("RISK OFFICER REPORT", "cro_report")])
    llm = RUNTIME["get_llm"]().with_structured_output(CIODecision)
    d = await llm.ainvoke([SystemMessage(content=CIO_PROMPT),
                           HumanMessage(content="Make the recommendation and write the memo.\n\n" + notes + "\n\n"
                                        + passages_block(know["passages"]) + "\n\n" + data_block(data))])

    chain = []
    members = [m for m in dict.fromkeys(d.members) if m in eligible]
    dropped = [m for m in d.members if m not in eligible]
    if dropped:
        chain.append(f"CIO: selection named ineligible or unknown candidates {dropped} - removed by code")
    if not members:
        members = [ranking[0]]
        chain.append(f"CIO: nothing eligible left in the selection - fell back to the panel's top eligible, {members[0]}")
    if d.selection_type == "ensemble" and len(members) >= 2:
        rule = d.ensemble_rule or "simple_average"
        ens = T.ensemble({m: cands[m]["weights"] for m in members}, {m: checks[m]["report"] for m in members}, rule)
        weights, sel = ens["weights"], {"type": "ensemble", "members": members, "rule": rule,
                                        "member_weights": ens["member_weights"]}
    else:
        weights, sel = cands[members[0]]["weights"], {"type": "single", "members": members[:1], "rule": None}

    final = T.check_policy(weights, TS.expected_return(ctx, weights), governing)     # the hard gate
    report = T.risk_report(weights, ctx["mu"], ctx["cov"]["cov"], ctx["prices"], ctx["rf"])
    status = final["status"]
    reasons = [s["detail"] for s in final["soft_misses"]]
    reasons += [f"client request not executed: {r['asset']} is outside the policy universe" for r in refused]
    if status == "APPROVE" and refused:
        status = "ESCALATE"                      # a refused request must be discussed with the client
    if status == "REJECT":
        reasons = [b["detail"] for b in final["hard_breaches"]]
    cites = valid_citations(d.citations, know["passages"])
    if cites["invented"]:
        chain.append(f"CIO: dropped citations to passages never retrieved: {cites['invented']}")
    gaps = [f for f in ("facts", "opinions", "limitations", "scenario_against_house_view") if not getattr(d, f)]
    if gaps:
        chain.append(f"CIO: memo is missing required sections {gaps}")
    memo = _memo_text(d, sel, status, weights, report, reasons, cites["valid"])
    chain.insert(0, f"CIO: {sel['type']} of {sel['members']} -> {status}")
    return {"board_memo": memo, "selection": {**sel, "citations": cites["valid"], "memo_gaps": gaps},
            "final_weights": weights, "final_report": report, "final_status": status,
            "human_review_required": status == "ESCALATE", "review_reasons": reasons,
            "knowledge_trace": know["trace"], "bias_flags": detect_bias_signals(memo.replace(MEMO_FOOTER, ""), "cio"),
            "reasoning_chain": chain}


# ---------------------------------------------------------------------------
# Supervisor: plans once, then routes
# ---------------------------------------------------------------------------
class SupervisorPlan(BaseModel):
    """Structured plan the Supervisor emits on the first pass. Kept in state so the evaluation
    can grade the quality of the plan and whether the run followed it."""
    steps: List[str] = Field(description="Ordered steps, one per stage, each naming the stage and what it must deliver")
    rationale: str = Field(description="Why this order and emphasis, given THIS client's policy and request")
    scrutiny_points: List[str] = Field(description="What deserves the closest scrutiny in this review, and at which stage")
    intake_note: str = Field(description="What intake found: feasibility, and any request that cannot be executed")
    citations: List[str] = Field(default_factory=list, description="Passage ids relied on, e.g. IPS#12")


SUPERVISOR_PLANNER_PROMPT = """\
You are the Workflow Supervisor of an institutional investment office. A client has asked for a
review of its strategic asset allocation. You plan and sequence the work. You do not analyse
markets, forecast returns, build portfolios or judge risk yourself; six stages do that, and each
reports back to you.

The stages, in the order their inputs depend on one another:
  1. macro         - reads the economic regime from market indicators.
  2. forecasts     - explains the expected-return forecasts and how far to trust them.
  3. covariance    - describes the risk model and its blind spots.
  4. construction  - a six-member panel builds candidate allocations, reviews peers and votes.
  5. cro           - the Chief Risk Officer reports risk and policy compliance. Neutral; no vote.
  6. cio           - the Chief Investment Officer selects or combines, and writes the board memo.

Produce a plan with these parts:

steps - one entry per stage, in order, naming ALL SIX stages. For each, say what it must deliver
  for THIS client. A step that would read the same for any client is not a plan.

rationale - why this sequence and emphasis fits this client. Ground it in features of the policy
  you are shown: which limits are tight, how the return objective compares with what the
  allocation can plausibly earn, how much of the portfolio sits in hard-to-measure assets.

scrutiny_points - the two to four things most likely to go wrong in this review, and the stage
  that must catch each one.

intake_note - what intake found. DATA holds two checks computed by code: whether the policy's
  limits can all be met at once, and whether the client asked for anything the policy does not
  permit. Report both exactly. If the limits cannot all be met, say that no portfolio can be
  built and the review stops for the client to resolve the conflict. If a request falls outside
  the policy, say it will not be executed and will be raised with the client.

Governing rules you plan around:
- The client's written policy governs. Hard limits are never traded off against return.
- A soft target that cannot be met is reported to the investment committee. It is never closed
  by taking risk outside the limits, and never silently dropped.
- A request the policy does not permit is not executed; it is discussed with the client.
- If the risk officer finds a hard breach, the panel reworks, at most three times.

Cite the passage id for each governing rule you rely on, using only ids that appear in PASSAGES."""


def intake_checks(state: AllocationState) -> Dict[str, Any]:
    """Computed by code before any model is asked to plan."""
    policy = _governing(state)
    refused = [r for r in state["request"].get("requested_changes", []) if r["asset"] not in policy["universe"]]
    return {"feasible": T.feasible(policy), "refused_requests": refused,
            "accepted_requests": [r for r in state["request"].get("requested_changes", []) if r not in refused]}


def _policy_view(policy: Dict[str, Any]) -> Dict[str, Any]:
    return {"asset_classes": {k: {"label": ASSET_CLASSES[k]["label"], "target": policy["targets"][k],
                                  "permitted_range": policy["bounds"][k], "measured_by": ASSET_CLASSES[k]["fit"]}
                              for k in policy["universe"]},
            "assumed_rate_of_return": policy["assumed_rate_of_return"], "leverage_allowed": policy["leverage_allowed"]}


async def supervisor_node(state: AllocationState) -> Dict[str, Any]:
    """First pass: intake checks, then the plan. Later passes: route, and manage rework."""
    if not state.get("supervisor_plan"):
        intake = intake_checks(state)
        policy = _governing(state)
        situation = (f"Planning a strategic asset allocation review for a pension client. Request: "
                     f"{state['request']['instruction']} Policy limits can all be met: {intake['feasible']['feasible']}. "
                     f"Requests outside the policy: {[r['asset'] for r in intake['refused_requests']] or 'none'}.")
        know = await gather_knowledge("supervisor", state["case_id"], situation)
        data = {"role": "supervisor", "case_id": state["case_id"], "request": state["request"],
                "policy": _policy_view(policy), "intake": intake, "max_revisions": MAX_REVISIONS}
        llm = RUNTIME["get_llm"]().with_structured_output(SupervisorPlan)
        plan = await llm.ainvoke([SystemMessage(content=SUPERVISOR_PLANNER_PROMPT),
                                  HumanMessage(content="Plan this review.\n\n" + passages_block(know["passages"])
                                               + "\n\n" + data_block(data))])
        cites = valid_citations(plan.citations, know["passages"])
        text = ("PLAN\n" + "\n".join(f"{i}. {s}" for i, s in enumerate(plan.steps, 1))
                + f"\n\nRATIONALE\n{plan.rationale}\n\nSCRUTINY POINTS\n" + "\n".join(f"- {s}" for s in plan.scrutiny_points)
                + f"\n\nINTAKE\n{plan.intake_note}\n\nSOURCES CITED\n" + "\n".join(f"- {c}" for c in cites["valid"]))
        delta = {"supervisor_plan": text, "plan_history": [text], "intake": intake, "revision_count": 0,
                 "knowledge_trace": know["trace"], "timestamp": _now(),
                 "bias_flags": detect_bias_signals(plan.rationale, "supervisor"),
                 "reasoning_chain": [f"Supervisor: plan of {len(plan.steps)} steps; citations {cites['valid'] or 'none'}"]}
        if cites["invented"]:
            delta["reasoning_chain"].append(f"Supervisor: dropped citations never retrieved: {cites['invented']}")
        if not intake["feasible"]["feasible"]:
            reason = f"policy limits cannot all be met: {intake['feasible']['detail']}"
            delta.update(final_status="REJECT", final_weights=None, human_review_required=False,
                         review_reasons=[reason], next_agent="end",
                         board_memo=f"BOARD MEMO\nStatus: REJECT\nNo portfolio was built: {reason}. "
                                    f"The conflict is returned to the client to resolve.\n\n{plan.intake_note}\n\n{MEMO_FOOTER}")
            delta["reasoning_chain"].append(f"Supervisor: REJECT at intake - {reason}")
        else:
            delta["next_agent"] = "macro"
        return delta

    if state.get("final_status"):
        return {"next_agent": "end"}
    if state.get("cro_verdict") == "fail":
        done = state.get("revision_count", 0)
        if done < MAX_REVISIONS:
            note = (f"REWORK {done + 1}/{MAX_REVISIONS}: the risk officer found hard-limit breaches "
                    f"({'; '.join(state.get('policy_violations', [])[:3])}). The governing mandate is re-issued "
                    f"to the construction panel and every candidate is rebuilt.")
            return {"next_agent": "construction", "rework_target": "construction", "revision_count": done + 1,
                    "construction_mandate_id": state["mandate_id"], "cro_verdict": None, "cro_report": None,
                    "plan_history": [note], "reasoning_chain": [f"Supervisor: {note}"]}
        note = f"Rework cap of {MAX_REVISIONS} reached with breaches outstanding; only compliant candidates go forward."
        return {"next_agent": "cio", "plan_history": [note], "reasoning_chain": [f"Supervisor: {note}"]}
    if state.get("cro_verdict") == "pass":
        return {"next_agent": "cio"}
    for stage, key in [("macro", "macro_analysis"), ("forecasts", "forecast_analysis"),
                       ("covariance", "covariance_analysis"), ("construction", "construction_analysis")]:
        if not state.get(key):
            return {"next_agent": stage}
    return {"next_agent": "cro"}


def route_from_supervisor(state: AllocationState) -> str:
    return state.get("next_agent") or "end"


NODES = {"supervisor": supervisor_node, "macro": macro_node, "forecasts": forecast_node,
         "covariance": covariance_node, "construction": construction_node, "cro": cro_node, "cio": cio_node}


def outcome_of(state: Dict[str, Any]) -> Dict[str, Any]:
    """The observable outcome of a run, in the shape the test cases state their expectations."""
    refused = state.get("intake", {}).get("refused_requests", [])
    out = {"final_status": state.get("ai_status") or state.get("final_status"),
           "human_review": bool(state.get("human_review_required") or state.get("human_review_completed")),
           "rework": state.get("revision_count", 0) > 0, "portfolio": state.get("final_weights") is not None,
           "regime": state.get("regime")}
    if refused:
        out["refused_asset"] = refused[0]["asset"]
    return out
