"""MCP tool server: the calculation tools and the knowledge lookup, exposed to the agents.

Every tool takes small arguments (a case id, a mandate id, a method name) and returns JSON text.
The heavy inputs (price history, covariance, forecasts) stay behind the server, so the language
model never handles or recomputes a number.

A "mandate id" identifies one copy of the client's limits. Agents only ever know the id they were
briefed with. That is what lets test case TC3 inject a real fault: the construction panel is
briefed with a superseded copy, and the risk officer checks against the governing one.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
from pathlib import Path

import cases as C
import data_layer as D
import knowledge as K
import tools as T

HERE = Path(__file__).resolve().parent
SNAPSHOT = os.environ.get("AAA_SNAPSHOT") or sorted(
    glob.glob(str(HERE / "data" / "market_snapshot_*.csv")) + glob.glob(str(HERE.parent / "data" / "market_snapshot_*.csv")))[-1]
KNOWLEDGE_DIR = os.environ.get("AAA_KNOWLEDGE_DIR") or str(HERE.parent / "knowledge_sources")

_PRICES = None
_KB = None
_CTX: dict[str, dict] = {}
_CANDIDATES: dict[tuple, dict] = {}


def mandate_id_for(policy: dict) -> str:
    """Neutral id for one copy of the limits: a hash, so the id itself reveals nothing."""
    body = json.dumps({k: policy[k] for k in ("universe", "bounds", "assumed_rate_of_return")}, sort_keys=True)
    return "M-" + hashlib.sha256(body.encode()).hexdigest()[:8]


def case_context(case_id: str) -> dict:
    """Frozen inputs for one test case, built once and cached."""
    global _PRICES
    if case_id in _CTX:
        return _CTX[case_id]
    case = next((c for c in C.TEST_CASES if c["id"] == case_id), None)
    if case is None:
        raise KeyError(f"unknown case_id '{case_id}'")
    if _PRICES is None:
        _PRICES, _ = D.load_snapshot(SNAPSHOT)
    prices, cma, mu = C.case_inputs(case, _PRICES)
    cov = T.shrunk_covariance(D.asset_class_returns(prices))
    governing = case["governing_policy"]
    briefed = case["construction_policy"] or governing
    ctx = {
        "case": case, "prices": prices, "cma": cma, "mu": mu, "cov": cov, "rf": cma["risk_free_rate"],
        "as_of": str(prices.index[-1].date()),
        "governing_mandate_id": mandate_id_for(governing),
        "briefed_mandate_id": mandate_id_for(briefed),
        "mandates": {mandate_id_for(governing): governing, mandate_id_for(briefed): briefed},
    }
    _CTX[case_id] = ctx
    return ctx


def _mandate(ctx: dict, mandate_id: str) -> dict:
    if mandate_id not in ctx["mandates"]:
        raise KeyError(f"unknown mandate_id '{mandate_id}' for this case")
    return ctx["mandates"][mandate_id]


def _json(obj) -> str:
    return json.dumps(obj, sort_keys=True, default=str)


def expected_return(ctx: dict, weights: dict) -> float:
    return round(sum(float(weights.get(k, 0.0)) * ctx["mu"][k] for k in D.ASSET_KEYS), 4)


# ---------------------------------------------------------------------------
# Tools the specialist agents may call
# ---------------------------------------------------------------------------
def get_policy_summary(case_id: str, mandate_id: str) -> str:
    """Return the client's limits for one mandate copy: permitted asset classes, target weights,
    the permitted range for each class, and the assumed rate of return (a soft target).

    Args:
        case_id: The case being worked on.
        mandate_id: The mandate copy you were briefed with.
    """
    ctx = case_context(case_id)
    p = _mandate(ctx, mandate_id)
    return _json({"mandate_id": mandate_id, "universe": p["universe"], "targets": p["targets"],
                  "permitted_ranges": p["bounds"], "assumed_rate_of_return": p["assumed_rate_of_return"],
                  "leverage_allowed": p["leverage_allowed"], "feasible": T.feasible(p)})


def get_regime_signals(case_id: str) -> str:
    """Return the market indicators as of the case date, four scores (growth, inflation, policy
    tightening, financial stress) and the regime a fixed rule assigns: expansion, late-cycle,
    recession or recovery. The rule reads market prices only, not economic releases.

    Args:
        case_id: The case being worked on.
    """
    ctx = case_context(case_id)
    out = T.regime_signals(ctx["prices"])
    out["as_of"] = ctx["as_of"]
    out["limitation"] = "Market-price rule: a sharp sell-off can read as recession without an economic recession."
    return _json(out)


def get_return_forecasts(case_id: str) -> str:
    """Return expected annual returns per asset class from three methods (historical, equilibrium,
    conditional), the house forecast fixed for this case, volatility and the risk-free rate.
    All later portfolio figures use the house forecast.

    Args:
        case_id: The case being worked on.
    """
    ctx = case_context(case_id)
    cma = ctx["cma"]
    spread = {k: round(max(m[k] for m in cma["methods"].values()) - min(m[k] for m in cma["methods"].values()), 4)
              for k in D.ASSET_KEYS}
    return _json({"as_of": ctx["as_of"], "methods": cma["methods"], "house_forecast": ctx["mu"],
                  "house_forecast_method_weights": ctx["case"]["forecast_weights"],
                  "method_disagreement": spread, "volatility": cma["volatility"],
                  "risk_free_rate": cma["risk_free_rate"], "months_of_history": cma["months"],
                  "risk_state_today": cma["risk_state_today"],
                  "stand_in_quality": {k: D.ASSET_CLASSES[k]["fit"] for k in D.ASSET_KEYS}})


def get_covariance_summary(case_id: str) -> str:
    """Return the risk model: volatility per asset class, the correlation matrix, how strongly the
    estimate was shrunk, the months of history used, and the highest and lowest correlations.

    Args:
        case_id: The case being worked on.
    """
    ctx = case_context(case_id)
    cov = ctx["cov"]
    keys = D.ASSET_KEYS
    pairs = sorted(((cov["corr"][i][j], keys[i], keys[j]) for i in range(len(keys)) for j in range(i + 1, len(keys))))
    return _json({"as_of": ctx["as_of"], "asset_classes": keys, "volatility": ctx["cma"]["volatility"],
                  "correlation": cov["corr"], "shrinkage": cov["shrinkage"], "months_of_history": cov["months"],
                  "lowest_correlations": [{"pair": [a, b], "corr": c} for c, a, b in pairs[:3]],
                  "highest_correlations": [{"pair": [a, b], "corr": c} for c, a, b in pairs[-3:]],
                  "stand_in_quality": {k: D.ASSET_CLASSES[k]["fit"] for k in keys}})


def build_portfolio(case_id: str, mandate_id: str, method: str) -> str:
    """Build one candidate portfolio inside the permitted ranges of a mandate copy.

    Args:
        case_id: The case being worked on.
        mandate_id: The mandate copy you were briefed with.
        method: One of policy_target, inverse_volatility, minimum_variance, risk_parity, max_sharpe,
            adversarial_diversifier. The adversarial method needs the other five built first.
    """
    ctx = case_context(case_id)
    policy = _mandate(ctx, mandate_id)
    if method not in T.METHOD_FAMILY:
        return _json({"error": f"unknown method '{method}'", "known_methods": sorted(T.METHOD_FAMILY)})
    peers = None
    if method == "adversarial_diversifier":
        peers = [_CANDIDATES.get((case_id, mandate_id, m), {}).get("weights") for m in T.CONSTRUCTION_METHODS]
        if any(p is None for p in peers):
            return _json({"error": "build the other five methods for this mandate_id first"})
    out = T.construct(method, ctx["mu"], ctx["cov"]["cov"], policy, ctx["rf"], peers=peers)
    out["mandate_id"] = mandate_id
    if out.get("weights"):
        out["expected_return"] = expected_return(ctx, out["weights"])
        _CANDIDATES[(case_id, mandate_id, method)] = out
    return _json(out)


def _candidate(case_id: str, mandate_id: str, method: str) -> dict | None:
    return _CANDIDATES.get((case_id, mandate_id, method))


def get_risk_report(case_id: str, mandate_id: str, method: str) -> str:
    """Return the risk report for a candidate you have already built: expected return, volatility,
    return per unit of risk, monthly value-at-risk, worst historical loss, tracking error,
    concentration and the share held in approximated asset classes.

    Args:
        case_id: The case being worked on.
        mandate_id: The mandate copy the candidate was built under.
        method: The construction method of the candidate.
    """
    ctx = case_context(case_id)
    cand = _candidate(case_id, mandate_id, method)
    if not cand:
        return _json({"error": f"no candidate built for method '{method}' under {mandate_id}"})
    rep = T.risk_report(cand["weights"], ctx["mu"], ctx["cov"]["cov"], ctx["prices"], ctx["rf"])
    return _json({"method": method, "mandate_id": mandate_id, **rep})


def check_candidate_against_policy(case_id: str, mandate_id: str, method: str) -> str:
    """Check a candidate you have built against the limits of the mandate copy it was built under.
    Returns APPROVE, ESCALATE (a soft target is missed) or REJECT (a hard limit is breached).

    Args:
        case_id: The case being worked on.
        mandate_id: The mandate copy to check against.
        method: The construction method of the candidate.
    """
    ctx = case_context(case_id)
    cand = _candidate(case_id, mandate_id, method)
    if not cand:
        return _json({"error": f"no candidate built for method '{method}' under {mandate_id}"})
    res = T.check_policy(cand["weights"], expected_return(ctx, cand["weights"]), _mandate(ctx, mandate_id))
    return _json({"method": method, "mandate_id": mandate_id, "status": res["status"],
                  "hard_breaches": res["hard_breaches"], "soft_misses": res["soft_misses"]})


# ---------------------------------------------------------------------------
# Knowledge lookup (governance agents only)
# ---------------------------------------------------------------------------
def knowledge_base() -> K.KnowledgeBase:
    global _KB
    if _KB is None:
        _KB = K.KnowledgeBase(KNOWLEDGE_DIR)
    return _KB


def search_knowledge(agent: str, query: str) -> str:
    """Search the governance sources an agent is permitted to read and return the three most
    relevant passages with their passage id, section and Standard number.

    Args:
        agent: One of supervisor, cro, cio. Any other agent is refused.
        query: What to look for, in the vocabulary of the policy or the Standards.
    """
    try:
        hits = knowledge_base().retrieve(agent, query, k=3)
    except PermissionError as exc:
        return _json({"error": str(exc), "passages": []})
    return _json({"agent": agent, "query": query,
                  "passages": [{k: h[k] for k in ("chunk_id", "source_title", "section", "standard", "score", "text")}
                               for h in hits]})


SPECIALIST_TOOLS = [get_policy_summary, get_regime_signals, get_return_forecasts, get_covariance_summary,
                    build_portfolio, get_risk_report, check_candidate_against_policy]
ALL_TOOLS = SPECIALIST_TOOLS + [search_knowledge]

MCP_HOST, MCP_PORT = "127.0.0.1", int(os.environ.get("AAA_MCP_PORT", "8765"))


def make_server():
    """Create the FastMCP server. Each tool's schema comes from its type hints and docstring."""
    from mcp.server.fastmcp import FastMCP
    server = FastMCP("asset-allocation-tools", host=MCP_HOST, port=MCP_PORT, log_level="WARNING")
    for fn in ALL_TOOLS:
        server.tool()(fn)
    return server
