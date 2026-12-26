"""Deterministic calculation tools for the agentic asset-allocation pipeline.

Every number an agent quotes comes from one of these functions. The language model never
does arithmetic. Each function takes and returns plain JSON-friendly types so it can be
served unchanged over MCP.

Design choices that are this notebook's own (not VPIC's, not the paper's) are marked
ASSUMPTION so a reviewer can find and challenge them.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from data_layer import (ASSET_CLASSES, ASSET_KEYS, POLICY_FACTS, asset_class_returns,
                        benchmark_returns, macro_indicators, target_weights)

PERIODS = 12


# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------
def base_policy() -> dict:
    """The governing policy as code. Figures are copied from published VPIC documents."""
    band = POLICY_FACTS["rebalance_relative_band"]
    tw = target_weights()
    return {
        "name": "Client policy (as published)",
        "variant": False,
        "universe": ASSET_KEYS,
        "targets": {k: float(tw[k]) for k in ASSET_KEYS},
        "relative_band": band,
        "bounds": {k: [round(float(tw[k]) * (1 - band), 6), round(float(tw[k]) * (1 + band), 6)] for k in ASSET_KEYS},
        "assumed_rate_of_return": POLICY_FACTS["assumed_rate_of_return"],
        "leverage_allowed": False,
        "changes_from_published": [],
    }


def policy_variant(name: str, **changes) -> dict:
    """A labelled stress variant of the published policy, used only for test cases."""
    p = base_policy()
    p["name"], p["variant"] = name, True
    for key, val in changes.items():
        if key == "bounds":
            for k, b in val.items():
                p["changes_from_published"].append(f"bounds[{k}]: {p['bounds'][k]} -> {list(b)}")
                p["bounds"][k] = list(b)
        else:
            p["changes_from_published"].append(f"{key}: {p[key]} -> {val}")
            p[key] = val
    return p


def check_policy(weights: dict, expected_return: float, policy: dict, tol: float = 1e-6) -> dict:
    """Hard limits -> REJECT. Soft target missed -> ESCALATE to the committee. Else APPROVE."""
    hard, soft = [], []
    extra = sorted(set(weights) - set(policy["universe"]))
    if extra:
        hard.append({"rule": "universe", "detail": f"asset classes outside the policy universe: {extra}"})
    w = {k: float(weights.get(k, 0.0)) for k in policy["universe"]}
    total = sum(w.values())
    if abs(total - 1.0) > 1e-4:
        hard.append({"rule": "fully_invested_no_leverage", "detail": f"weights sum to {total:.4f}, must be 1.0000"})
    for k, x in w.items():
        lo, hi = policy["bounds"][k]
        if x < -tol:
            hard.append({"rule": "no_short", "detail": f"{k} weight {x:.4f} is negative"})
        elif x < lo - tol or x > hi + tol:
            hard.append({"rule": "drift_band", "detail": f"{k} weight {x:.4f} outside permitted range [{lo:.4f}, {hi:.4f}]"})
    target = policy["assumed_rate_of_return"]
    if expected_return < target - 1e-9:
        soft.append({"rule": "return_objective",
                     "detail": f"expected return {expected_return:.4f} is below the actuarial assumed rate {target:.4f} "
                               f"(gap {target - expected_return:.4f})"})
    status = "REJECT" if hard else ("ESCALATE" if soft else "APPROVE")
    return {"status": status, "hard_breaches": hard, "soft_misses": soft, "policy": policy["name"]}


def feasible(policy: dict) -> dict:
    """Can any fully-invested portfolio satisfy the bounds?"""
    lo = sum(b[0] for b in policy["bounds"].values())
    hi = sum(b[1] for b in policy["bounds"].values())
    ok = lo <= 1.0 + 1e-9 <= hi + 2e-9 and lo <= 1.0 <= hi
    return {"feasible": bool(ok), "min_total": round(lo, 4), "max_total": round(hi, 4),
            "detail": "ok" if ok else f"bounds allow totals from {lo:.4f} to {hi:.4f}; 1.0000 is not reachable"}


# ---------------------------------------------------------------------------
# Macro regime
# ---------------------------------------------------------------------------
def regime_signals(prices: pd.DataFrame) -> dict:
    """Four scored dimensions from market indicators, each in {-1, 0, +1}.

    ASSUMPTION: the thresholds below are simple, transparent rules chosen for this notebook.
    The paper scores growth, inflation, monetary policy and financial conditions; it does not
    publish its thresholds.
    """
    m = macro_indicators(prices)
    sign = lambda x, t: 1 if x > t else (-1 if x < -t else 0)
    growth = sign(m["global_equity_12m_return_pct"], 5) + sign(m["copper_12m_change_pct"], 10)
    inflation = sign(m["oil_12m_change_pct"], 15)
    bill_12m_change = float(prices["^IRX"].iloc[-1] - prices["^IRX"].iloc[-13])
    policy_stance = sign(bill_12m_change, 0.25)          # +1 = tightening
    stress = (1 if m["vix"] > 1.25 * m["vix_5y_median"] else 0) + (1 if m["credit_ratio_12m_change_pct"] < -3 else 0) \
        + (1 if m["curve_slope_pct"] < 0 else 0)
    scores = {"growth": int(np.sign(growth)), "inflation": inflation, "policy_tightening": policy_stance,
              "financial_stress": min(stress, 2)}
    if scores["growth"] < 0 and scores["financial_stress"] >= 1:
        regime = "recession"
    elif scores["growth"] > 0 and scores["financial_stress"] == 0 and scores["inflation"] <= 0:
        regime = "expansion"
    elif scores["growth"] >= 0 and (scores["inflation"] > 0 or scores["policy_tightening"] > 0 or scores["financial_stress"] >= 1):
        regime = "late-cycle"
    else:
        regime = "recovery"
    agree = sum([scores["growth"] != 0, scores["inflation"] != 0, scores["policy_tightening"] != 0, scores["financial_stress"] != 0])
    return {"regime": regime, "confidence": ["low", "low", "medium", "medium-high", "high"][agree],
            "scores": scores, "bill_yield_12m_change_pct": round(bill_12m_change, 2), "indicators": m}


def risk_state_history(prices: pd.DataFrame) -> pd.Series:
    """Label each month 'stressed' or 'calm' by VIX against its full-sample median."""
    vix = prices["^VIX"]
    return pd.Series(np.where(vix > vix.median(), "stressed", "calm"), index=vix.index)


# ---------------------------------------------------------------------------
# Capital market assumptions
# ---------------------------------------------------------------------------
def shrunk_covariance(returns: pd.DataFrame) -> dict:
    """Annualised Ledoit-Wolf (2004) covariance, shrunk toward a scaled identity matrix."""
    x = returns[ASSET_KEYS].to_numpy()
    t, n = x.shape
    xc = x - x.mean(axis=0)
    s = xc.T @ xc / t
    mu = np.trace(s) / n
    f = mu * np.eye(n)
    d2 = np.linalg.norm(s - f, "fro") ** 2
    b2 = min(sum(np.linalg.norm(np.outer(r, r) - s, "fro") ** 2 for r in xc) / t ** 2, d2)
    k = b2 / d2 if d2 > 0 else 0.0
    cov = (k * f + (1 - k) * s) * PERIODS
    vol = np.sqrt(np.diag(cov))
    corr = cov / np.outer(vol, vol)
    return {"assets": ASSET_KEYS, "cov": cov.round(8).tolist(), "vol": dict(zip(ASSET_KEYS, vol.round(4).tolist())),
            "corr": corr.round(3).tolist(), "shrinkage": round(float(k), 4), "months": int(t)}


def cma_estimates(prices: pd.DataFrame, regime: str | None = None) -> dict:
    """Three expected-return estimates per asset class, plus a default blend.

    historical   - annualised geometric mean over the common history.
    equilibrium  - reverse optimisation: returns implied by the policy's target weights,
                   scaled so the target portfolio earns VPIC's own published expected return.
    conditional  - mean return in past months that FOLLOWED a month-end risk state matching
                   today's, shrunk halfway toward the historical figure. ASSUMPTION: the 50% shrink.
    """
    rets = asset_class_returns(prices)
    cov = np.array(shrunk_covariance(rets)["cov"])
    rf = float(prices["^IRX"].iloc[-1]) / 100.0
    hist = (1 + rets).prod() ** (PERIODS / len(rets)) - 1
    tw = target_weights().to_numpy()
    raw = cov @ tw
    delta = (POLICY_FACTS["published_expected_return"] - rf) / float(tw @ raw)
    equil = pd.Series(rf + delta * raw, index=ASSET_KEYS)
    all_states = risk_state_history(prices)
    today = all_states.iloc[-1]
    # Predictive, not contemporaneous: each month's return is matched to the state at the END OF THE
    # PRIOR month, so the estimate only uses information that was known before the return was earned.
    prior_state = all_states.shift(1).reindex(rets.index)
    cond_raw = rets[prior_state == today].mean() * PERIODS
    cond = 0.5 * cond_raw + 0.5 * hist
    # ASSUMPTION: default blend 50% equilibrium, 25% historical, 25% conditional. The CMA agent may override.
    blend = 0.5 * equil + 0.25 * hist + 0.25 * cond
    vol = np.sqrt(np.diag(cov))
    return {
        "risk_free_rate": round(rf, 4), "risk_state_today": today, "regime": regime,
        "months": len(rets), "implied_risk_aversion": round(float(delta), 3),
        "methods": {"historical": hist.round(4).to_dict(), "equilibrium": equil.round(4).to_dict(),
                    "conditional": cond.round(4).to_dict()},
        "default_blend": blend.round(4).to_dict(),
        "default_blend_weights": {"equilibrium": 0.5, "historical": 0.25, "conditional": 0.25},
        "volatility": dict(zip(ASSET_KEYS, vol.round(4).tolist())),
    }


def blend_cma(methods: dict, method_weights: dict) -> dict:
    """Blend the method estimates with weights chosen by the CMA agent. Weights must sum to 1."""
    total = sum(method_weights.values())
    if abs(total - 1.0) > 1e-6 or any(v < 0 for v in method_weights.values()) or set(method_weights) - set(methods):
        raise ValueError("method_weights must be non-negative, sum to 1 and name known methods")
    return {k: round(sum(method_weights.get(m, 0.0) * methods[m][k] for m in methods), 4) for k in ASSET_KEYS}


# ---------------------------------------------------------------------------
# Portfolio construction
# ---------------------------------------------------------------------------
def _vec(d: dict) -> np.ndarray:
    return np.array([float(d[k]) for k in ASSET_KEYS])


def _solve(objective, policy: dict, x0=None, extra_constraints=()):
    bounds = [tuple(policy["bounds"][k]) for k in ASSET_KEYS]
    if x0 is None:
        x0 = np.array([policy["targets"][k] for k in ASSET_KEYS])
        x0 = np.clip(x0, [b[0] for b in bounds], [b[1] for b in bounds])
        x0 = x0 / x0.sum()
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1.0}, *extra_constraints]
    res = minimize(objective, x0, method="SLSQP", bounds=bounds, constraints=cons,
                   options={"maxiter": 500, "ftol": 1e-12})
    if not res.success:
        raise RuntimeError(f"optimiser failed: {res.message}")
    return res.x


def _as_weights(w: np.ndarray) -> dict:
    w = np.where(np.abs(w) < 1e-9, 0.0, w)
    return {k: round(float(x), 6) for k, x in zip(ASSET_KEYS, w)}


METHOD_FAMILY = {"policy_target": "policy", "inverse_volatility": "heuristic", "minimum_variance": "risk-based",
                 "risk_parity": "risk-based", "max_sharpe": "return-optimised", "adversarial_diversifier": "adversarial"}


def construct(method: str, mu: dict, cov: list, policy: dict, rf: float, peers: list[dict] | None = None) -> dict:
    """Build one candidate portfolio inside the policy's permitted ranges."""
    fz = feasible(policy)
    if not fz["feasible"]:
        return {"method": method, "family": METHOD_FAMILY[method], "weights": None, "error": fz["detail"]}
    m, s = _vec(mu), np.array(cov)
    var = lambda w: float(w @ s @ w)
    if method == "policy_target":
        w = _solve(lambda w: float(((w - _vec(policy["targets"])) ** 2).sum()), policy)
    elif method == "inverse_volatility":
        iv = 1 / np.sqrt(np.diag(s))
        iv = iv / iv.sum()
        w = _solve(lambda w: float(((w - iv) ** 2).sum()), policy)
    elif method == "minimum_variance":
        w = _solve(var, policy)
    elif method == "risk_parity":
        def erc(w):
            rc = w * (s @ w)
            return float(((rc / rc.sum() - 1 / len(w)) ** 2).sum())
        w = _solve(erc, policy)
    elif method == "max_sharpe":
        w = _solve(lambda w: -float((w @ m - rf) / np.sqrt(var(w))), policy)
    elif method == "adversarial_diversifier":
        if not peers:
            raise ValueError("adversarial_diversifier needs the peer portfolios")
        centre = np.mean([_vec(p) for p in peers], axis=0)
        sharpes = [float((_vec(p) @ m - rf) / np.sqrt(var(_vec(p)))) for p in peers]
        floor = 0.9 * min(sharpes)   # ASSUMPTION: Sharpe floor at 90% of the weakest peer
        cons = [{"type": "ineq", "fun": lambda w: float((w @ m - rf) / np.sqrt(var(w))) - floor}]
        best = None
        for start in peers:           # non-convex: try several starts, keep the most different
            try:
                cand = _solve(lambda w: -float((w - centre) @ s @ (w - centre)), policy, x0=_vec(start), extra_constraints=cons)
            except RuntimeError:
                continue
            dist = float((cand - centre) @ s @ (cand - centre))
            if best is None or dist > best[0]:
                best = (dist, cand)
        if best is None:
            raise RuntimeError("adversarial diversifier found no feasible portfolio")
        w = best[1]
    else:
        raise ValueError(f"unknown method {method}")
    return {"method": method, "family": METHOD_FAMILY[method], "weights": _as_weights(w), "error": None}


# ---------------------------------------------------------------------------
# Risk report
# ---------------------------------------------------------------------------
def risk_report(weights: dict, mu: dict, cov: list, prices: pd.DataFrame, rf: float) -> dict:
    """Standard risk measures for one candidate. Backtest = static weights, rebalanced monthly."""
    w, m, s = _vec(weights), _vec(mu), np.array(cov)
    rets = asset_class_returns(prices)
    port = rets[ASSET_KEYS] @ w
    bench = benchmark_returns(prices, rets.index)
    wealth = (1 + port).cumprod()
    dd = float((wealth / wealth.cummax() - 1).min())
    bwealth = (1 + bench).cumprod()
    bdd = float((bwealth / bwealth.cummax() - 1).min())
    exp_ret, vol = float(w @ m), float(np.sqrt(w @ s @ w))
    buckets = {}
    for k, x in zip(ASSET_KEYS, w):
        buckets[ASSET_CLASSES[k]["bucket"]] = buckets.get(ASSET_CLASSES[k]["bucket"], 0.0) + float(x)
    hhi = float((w ** 2).sum())
    approx = sum(float(x) for k, x in zip(ASSET_KEYS, w) if ASSET_CLASSES[k]["fit"] == "approximate")
    return {
        "expected_return": round(exp_ret, 4), "volatility": round(vol, 4),
        "sharpe": round((exp_ret - rf) / vol, 3),
        "var_95_monthly": round(float(-np.percentile(port, 5)), 4),
        "max_drawdown": round(dd, 4), "benchmark_max_drawdown": round(bdd, 4),
        "backtest_return": round(float(wealth.iloc[-1] ** (PERIODS / len(port)) - 1), 4),
        "backtest_volatility": round(float(port.std() * np.sqrt(PERIODS)), 4),
        "benchmark_backtest_return": round(float(bwealth.iloc[-1] ** (PERIODS / len(bench)) - 1), 4),
        "tracking_error_vs_benchmark": round(float((port - bench).std() * np.sqrt(PERIODS)), 4),
        "herfindahl": round(hhi, 4), "effective_assets": round(1 / hhi, 2),
        "bucket_weights": {k: round(v, 4) for k, v in buckets.items()},
        "weight_in_approximated_assets": round(approx, 4),
        "backtest_months": int(len(port)),
        "caveat": "Backtest uses listed stand-ins; private-asset risk is overstated relative to appraised values.",
    }


# ---------------------------------------------------------------------------
# Strategy review: vote tally and ensembles
# ---------------------------------------------------------------------------
def review_assignments(methods: list[str], seed: int = 7) -> dict:
    """Each method reviews two peers. Randomised with a recorded seed, as in the paper."""
    rng = np.random.default_rng(seed)
    order = list(rng.permutation(methods))
    n = len(order)
    return {"seed": seed, "assignments": {order[i]: [order[(i + 1) % n], order[(i + 2) % n]] for i in range(n)}}


def tally_votes(ballots: dict, metric_scores: dict, vote_weight: float = 0.4) -> dict:
    """Modified Borda count: top ranks earn 5,4,3,2,1 points; one bottom flag costs 2. No self-votes.

    ballots = {voter: {"ranking": [best, ...], "bottom": method}}
    The normalised vote score is blended with a normalised metric score. The paper reports a 40%
    vote weight in its illustrative run; it is used here as the default.
    """
    methods = list(metric_scores)
    points = {m: 0 for m in methods}
    bottoms = {m: 0 for m in methods}
    rejected = []
    for voter, b in ballots.items():
        ranking = [m for m in b.get("ranking", []) if m in points]
        if voter in ranking or b.get("bottom") == voter or len(set(ranking)) != len(ranking):
            rejected.append(voter)
            continue
        for pts, m in zip([5, 4, 3, 2, 1], ranking):
            points[m] += pts
        if b.get("bottom") in points:
            points[b["bottom"]] -= 2
            bottoms[b["bottom"]] += 1

    def norm(d):
        lo, hi = min(d.values()), max(d.values())
        return {k: (v - lo) / (hi - lo) if hi > lo else 0.5 for k, v in d.items()}
    nv, nm = norm(points), norm(metric_scores)
    final = {m: round(vote_weight * nv[m] + (1 - vote_weight) * nm[m], 4) for m in methods}
    valid = len(ballots) - len(rejected)
    return {"points": points, "bottom_flags": bottoms, "final_score": final,
            "ranking": sorted(methods, key=lambda m: -final[m]),
            "dissent": [m for m in methods if valid and bottoms[m] > valid / 2],
            "rejected_ballots": rejected, "vote_weight": vote_weight}


def metric_score(report: dict, policy_status: str) -> float:
    """Composite used in the blend. ASSUMPTION: equal weight on Sharpe, diversification and policy status."""
    status = {"APPROVE": 1.0, "ESCALATE": 0.7, "REJECT": 0.0}[policy_status]
    return round((report["sharpe"] + report["effective_assets"] / len(ASSET_KEYS) + status) / 3, 4)


def ensemble(candidates: dict, reports: dict, rule: str) -> dict:
    """Combine shortlisted portfolios. A weighted average of in-range portfolios stays in range."""
    names = list(candidates)
    if rule == "simple_average":
        a = np.ones(len(names))
    elif rule == "sharpe_weighted":
        a = np.array([max(reports[n]["sharpe"], 0.0) for n in names])
    elif rule == "inverse_tracking_error":
        a = np.array([1 / max(reports[n]["tracking_error_vs_benchmark"], 1e-6) for n in names])
    else:
        raise ValueError(f"unknown ensemble rule {rule}")
    if a.sum() <= 0:
        a = np.ones(len(names))
    a = a / a.sum()
    w = sum(ai * _vec(candidates[n]) for ai, n in zip(a, names))
    return {"rule": rule, "member_weights": {n: round(float(x), 4) for n, x in zip(names, a)}, "weights": _as_weights(w)}


CONSTRUCTION_METHODS = ["policy_target", "inverse_volatility", "minimum_variance", "risk_parity", "max_sharpe"]
ENSEMBLE_RULES = ["simple_average", "sharpe_weighted", "inverse_tracking_error"]
