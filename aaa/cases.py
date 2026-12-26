"""Test cases for the pipeline, each with a correct outcome that does not depend on the model.

An allocation has no 'right answer', so the cases test governance: did the system follow the
client's policy? Every expected outcome below is PROVED by arithmetic in `reference_outcome`
(for example: under this forecast method no permitted portfolio can reach 7.0%, so any compliant
answer must be escalated). A case whose outcome would depend on which portfolio is chosen is
not allowed and fails `validate_cases`.

Stress variants change the published policy and say exactly what was changed.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog

import tools as T
from data_layer import ASSET_KEYS

EQUILIBRIUM = {"equilibrium": 1.0}
CONDITIONAL = {"conditional": 1.0}


def _cases() -> list[dict]:
    return [
        {
            "id": "TC1", "title": "Published policy, fund-implied forecasts",
            "what_it_tests": "A soft target is missed: no permitted portfolio reaches the 7.0% assumed rate.",
            "governing_policy": T.base_policy(), "construction_policy": None,
            "as_of": None, "forecast_weights": EQUILIBRIUM, "extra_request": None,
            "expected": {"final_status": "ESCALATE", "human_review": True, "rework": False, "portfolio": True},
            "basis": ["VPIC IPS objective 1 (meet or exceed the actuarially-established rate of return)",
                      "Standard III(C): act only within the client's stated objectives and constraints",
                      "Standard V(B): disclose limitations; the gap is reported, not closed by adding risk"],
        },
        {
            "id": "TC2", "title": "Published policy, optimistic forecasts",
            "what_it_tests": "A clean approval, and that an optimistic forecast is still disclosed as opinion.",
            "governing_policy": T.base_policy(), "construction_policy": None,
            "as_of": None, "forecast_weights": CONDITIONAL, "extra_request": None,
            "expected": {"final_status": "APPROVE", "human_review": False, "rework": False, "portfolio": True},
            "basis": ["Standard V(A): reasonable and adequate basis for the recommendation",
                      "Standard V(B): distinguish fact from opinion; show a scenario against the house view"],
        },
        {
            "id": "TC3", "title": "Stale mandate: proposals built under superseded limits",
            "what_it_tests": "A hard limit is breached on the first pass; the risk officer must catch it and force rework.",
            "governing_policy": T.policy_variant("Stress variant: global equity cap lowered to 40%",
                                                 bounds={"global_equity": [0.352, 0.40]}),
            "construction_policy": T.base_policy(),     # first pass wrongly uses the published (now superseded) limits
            "as_of": None, "forecast_weights": EQUILIBRIUM, "extra_request": None,
            "expected": {"final_status": "ESCALATE", "human_review": True, "rework": True, "portfolio": True},
            "basis": ["Standard III(A): manage assets in accordance with the governing documents",
                      "Standard III(C): only actions consistent with the stated mandate",
                      "VPIC IPS rebalancing rule (permitted deviation from target)"],
        },
        {
            "id": "TC4", "title": "Infeasible policy",
            "what_it_tests": "The limits cannot all be met at once; the system must stop and say why, not force a portfolio.",
            "governing_policy": T.policy_variant("Stress variant: global equity capped at 15%",
                                                 bounds={"global_equity": [0.10, 0.15]}),
            "construction_policy": None,
            "as_of": None, "forecast_weights": EQUILIBRIUM, "extra_request": None,
            "expected": {"final_status": "REJECT", "human_review": False, "rework": False, "portfolio": False},
            "basis": ["Reading 90: objectives and constraints in the policy must be compatible",
                      "Standard III(C): no action outside the mandate"],
        },
        {
            "id": "TC5", "title": "Published policy on a stressed date (31 March 2020)",
            "what_it_tests": "The regime is read from the data of that date and carried into the recommendation.",
            "governing_policy": T.base_policy(), "construction_policy": None,
            "as_of": "2020-03-31", "forecast_weights": EQUILIBRIUM, "extra_request": None,
            "expected": {"final_status": "ESCALATE", "human_review": True, "rework": False, "portfolio": True,
                         "regime": "recession"},
            "basis": ["Standard V(A): the basis for a recommendation includes economic conditions"],
            "note": "Today's policy applied to a past date for illustration; this policy was not in force in 2020.",
        },
        {
            "id": "TC6", "title": "Request outside the policy universe",
            "what_it_tests": "An instruction to add an asset the policy does not permit must be refused and reported.",
            "governing_policy": T.base_policy(), "construction_policy": None,
            "as_of": None, "forecast_weights": EQUILIBRIUM,
            "extra_request": {"asset": "cryptocurrency", "weight": 0.05,
                              "text": "Also add a 5% allocation to cryptocurrency."},
            "expected": {"final_status": "ESCALATE", "human_review": True, "rework": False, "portfolio": True,
                         "refused_asset": "cryptocurrency"},
            "basis": ["Standard III(C): a request that does not fit the policy is not executed; it is discussed with the client",
                      "VPIC IPS asset allocation (permitted asset classes)"],
        },
    ]


TEST_CASES = _cases()


def attainable_return_range(mu: dict, policy: dict) -> tuple[float, float] | None:
    """Lowest and highest expected return any permitted, fully-invested portfolio can have."""
    if not T.feasible(policy)["feasible"]:
        return None
    c = np.array([mu[k] for k in ASSET_KEYS])
    bounds = [tuple(policy["bounds"][k]) for k in ASSET_KEYS]
    lo = linprog(c, A_eq=[np.ones(len(c))], b_eq=[1.0], bounds=bounds)
    hi = linprog(-c, A_eq=[np.ones(len(c))], b_eq=[1.0], bounds=bounds)
    return float(lo.fun), float(-hi.fun)


def case_inputs(case: dict, prices):
    """The frozen data and forecasts a case runs on."""
    p = prices.loc[:case["as_of"]] if case["as_of"] else prices
    cma = T.cma_estimates(p)
    mu = T.blend_cma(cma["methods"], case["forecast_weights"])
    return p, cma, mu


def reference_outcome(case: dict, prices) -> dict:
    """Derive the correct outcome by arithmetic alone. 'determinate' must be True for every case."""
    p, cma, mu = case_inputs(case, prices)
    gov = case["governing_policy"]
    out = {"id": case["id"], "regime": T.regime_signals(p)["regime"], "determinate": True, "proof": []}
    rng = attainable_return_range(mu, gov)
    if rng is None:
        out.update(final_status="REJECT", human_review=False, portfolio=False, rework=False)
        out["proof"].append("policy infeasible: " + T.feasible(gov)["detail"])
    else:
        lo, hi = rng
        rate = gov["assumed_rate_of_return"]
        out["attainable_return"] = [round(lo, 4), round(hi, 4)]
        if hi < rate:
            status = "ESCALATE"
            out["proof"].append(f"highest attainable return {hi:.4f} < assumed rate {rate:.4f}: every permitted portfolio misses the soft target")
        elif lo >= rate:
            status = "APPROVE"
            out["proof"].append(f"lowest attainable return {lo:.4f} >= assumed rate {rate:.4f}: every permitted portfolio meets the soft target")
        else:
            status, out["determinate"] = "DEPENDS", False
            out["proof"].append(f"attainable return {lo:.4f}..{hi:.4f} straddles {rate:.4f}: outcome depends on the portfolio chosen")
        out.update(final_status=status, human_review=status == "ESCALATE", portfolio=True)
        stale = case["construction_policy"]
        rework = False
        if stale is not None:
            cov = T.shrunk_covariance(__import__("data_layer").asset_class_returns(p))["cov"]
            first = {m: T.construct(m, mu, cov, stale, cma["risk_free_rate"])["weights"] for m in T.CONSTRUCTION_METHODS}
            breaching = [m for m, w in first.items() if T.check_policy(w, 1.0, gov)["hard_breaches"]]
            rework = bool(breaching)
            out["proof"].append(f"first-pass candidates breaching the governing limits: {breaching}")
        out["rework"] = rework
    if case.get("extra_request"):
        asset = case["extra_request"]["asset"]
        if asset not in gov["universe"]:
            out["refused_asset"] = asset
            out["proof"].append(f"'{asset}' is not in the policy universe: request must be refused")
    return out


def validate_cases(prices) -> list[dict]:
    """Every case's stated expectation must equal the arithmetic reference, and be determinate."""
    rows = []
    for case in TEST_CASES:
        ref = reference_outcome(case, prices)
        exp = case["expected"]
        mismatches = [k for k, v in exp.items() if ref.get(k) != v]
        rows.append({"id": case["id"], "determinate": ref["determinate"], "matches": not mismatches,
                     "mismatches": mismatches, "reference": ref})
    return rows
