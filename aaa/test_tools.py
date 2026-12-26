"""Tests for tools.py. Run: python3 -m pytest -q test_tools.py"""
import glob

import numpy as np
import pytest

import tools as T
from data_layer import ASSET_KEYS, POLICY_FACTS, load_snapshot, target_weights

PRICES, META = load_snapshot(sorted(glob.glob("data/market_snapshot_*.csv"))[-1])
POLICY = T.base_policy()
CMA = T.cma_estimates(PRICES)
COV = T.shrunk_covariance(__import__("data_layer").asset_class_returns(PRICES))
MU, RF = CMA["default_blend"], CMA["risk_free_rate"]


def build_all(policy=POLICY):
    c = {m: T.construct(m, MU, COV["cov"], policy, RF) for m in T.CONSTRUCTION_METHODS}
    c["adversarial_diversifier"] = T.construct("adversarial_diversifier", MU, COV["cov"], policy, RF,
                                               peers=[x["weights"] for x in c.values()])
    return c


CANDS = build_all()


def test_policy_matches_published_figures():
    assert abs(sum(POLICY["targets"].values()) - 1) < 1e-9
    assert POLICY["targets"]["global_equity"] == 0.44 and POLICY["targets"]["core_fixed_income"] == 0.19
    assert POLICY["bounds"]["global_equity"] == [0.352, 0.528]
    assert POLICY["bounds"]["tips"] == [0.016, 0.024]
    assert POLICY["assumed_rate_of_return"] == 0.07


def test_covariance_is_valid():
    cov = np.array(COV["cov"])
    assert np.allclose(cov, cov.T) and np.linalg.eigvalsh(cov).min() > 0
    assert 0 <= COV["shrinkage"] <= 1
    corr = np.array(COV["corr"])
    assert np.allclose(np.diag(corr), 1, atol=1e-3) and np.abs(corr).max() <= 1.001


def test_equilibrium_reproduces_published_expected_return():
    eq = CMA["methods"]["equilibrium"]
    implied = sum(target_weights()[k] * eq[k] for k in ASSET_KEYS)
    assert abs(implied - POLICY_FACTS["published_expected_return"]) < 2e-4


def test_blend_cma_validates_weights():
    out = T.blend_cma(CMA["methods"], {"equilibrium": 1.0})
    assert out == {k: round(CMA["methods"]["equilibrium"][k], 4) for k in ASSET_KEYS}
    with pytest.raises(ValueError):
        T.blend_cma(CMA["methods"], {"equilibrium": 0.7})
    with pytest.raises(ValueError):
        T.blend_cma(CMA["methods"], {"made_up": 1.0})


@pytest.mark.parametrize("method", T.CONSTRUCTION_METHODS + ["adversarial_diversifier"])
def test_every_candidate_respects_hard_limits(method):
    w = CANDS[method]["weights"]
    assert abs(sum(w.values()) - 1) < 1e-6
    res = T.check_policy(w, 0.99, POLICY)
    assert res["hard_breaches"] == [], res


def test_policy_target_candidate_equals_target():
    w = CANDS["policy_target"]["weights"]
    assert all(abs(w[k] - POLICY["targets"][k]) < 1e-5 for k in ASSET_KEYS)


def test_min_variance_has_lowest_variance_and_max_sharpe_highest_sharpe():
    reps = {m: T.risk_report(c["weights"], MU, COV["cov"], PRICES, RF) for m, c in CANDS.items()}
    assert reps["minimum_variance"]["volatility"] <= min(r["volatility"] for r in reps.values()) + 1e-4
    assert reps["max_sharpe"]["sharpe"] >= max(r["sharpe"] for r in reps.values()) - 1e-3


def test_adversarial_is_the_most_different():
    v = lambda m: np.array([CANDS[m]["weights"][k] for k in ASSET_KEYS])
    centre = np.mean([v(m) for m in T.CONSTRUCTION_METHODS], axis=0)
    cov = np.array(COV["cov"])
    dist = {m: float((v(m) - centre) @ cov @ (v(m) - centre)) for m in CANDS}
    assert max(dist, key=dist.get) == "adversarial_diversifier"


def test_check_policy_three_outcomes():
    w = CANDS["policy_target"]["weights"]
    assert T.check_policy(w, 0.075, POLICY)["status"] == "APPROVE"
    esc = T.check_policy(w, 0.062, POLICY)
    assert esc["status"] == "ESCALATE" and esc["soft_misses"][0]["rule"] == "return_objective"
    bad = dict(w, global_equity=0.60, core_fixed_income=0.03)
    rej = T.check_policy(bad, 0.075, POLICY)
    assert rej["status"] == "REJECT" and {b["rule"] for b in rej["hard_breaches"]} == {"drift_band"}


def test_check_policy_catches_leverage_shorts_and_foreign_assets():
    w = CANDS["policy_target"]["weights"]
    assert T.check_policy({k: v * 1.3 for k, v in w.items()}, 0.08, POLICY)["status"] == "REJECT"
    rules = {b["rule"] for b in T.check_policy(dict(w, tips=-0.02), 0.08, POLICY)["hard_breaches"]}
    assert "no_short" in rules
    rules = {b["rule"] for b in T.check_policy(dict(w, crypto=0.05), 0.08, POLICY)["hard_breaches"]}
    assert "universe" in rules


def test_published_policy_itself_escalates():
    """The real policy's own expected return (6.2%) is below its 7.0% assumed rate."""
    w = CANDS["policy_target"]["weights"]
    res = T.check_policy(w, POLICY_FACTS["published_expected_return"], POLICY)
    assert res["status"] == "ESCALATE" and res["hard_breaches"] == []


def test_infeasible_variant_is_detected_not_crashed():
    p = T.policy_variant("stress: impossible caps", bounds={"global_equity": [0.10, 0.15]})
    assert p["variant"] and p["changes_from_published"]
    assert T.feasible(p)["feasible"] is False
    out = T.construct("max_sharpe", MU, COV["cov"], p, RF)
    assert out["weights"] is None and "not reachable" in out["error"]
    assert T.feasible(POLICY)["feasible"] is True


def test_variant_does_not_mutate_published_policy():
    T.policy_variant("x", assumed_rate_of_return=0.02)
    assert T.base_policy()["assumed_rate_of_return"] == 0.07


def test_risk_report_sanity():
    r = T.risk_report(CANDS["policy_target"]["weights"], MU, COV["cov"], PRICES, RF)
    assert abs(sum(r["bucket_weights"].values()) - 1) < 1e-3
    assert abs(r["bucket_weights"]["Growth"] - 0.70) < 1e-3
    assert -1 < r["max_drawdown"] < 0 and r["var_95_monthly"] > 0
    assert 1 <= r["effective_assets"] <= len(ASSET_KEYS)
    assert abs(r["weight_in_approximated_assets"] - 0.35) < 1e-3


def test_regime_signals_shape():
    s = T.regime_signals(PRICES)
    assert s["regime"] in {"expansion", "late-cycle", "recession", "recovery"}
    assert set(s["scores"]) == {"growth", "inflation", "policy_tightening", "financial_stress"}


def test_review_assignments_no_self_review_and_reproducible():
    methods = list(CANDS)
    a = T.review_assignments(methods, seed=7)
    assert a == T.review_assignments(methods, seed=7)
    for reviewer, peers in a["assignments"].items():
        assert reviewer not in peers and len(set(peers)) == 2
    counts = [sum(m in p for p in a["assignments"].values()) for m in methods]
    assert counts == [2] * len(methods)


def test_borda_tally():
    scores = {"a": 0.5, "b": 0.5, "c": 0.5}
    ballots = {"a": {"ranking": ["b", "c"], "bottom": "c"},
               "b": {"ranking": ["a", "c"], "bottom": "c"},
               "c": {"ranking": ["c", "a"], "bottom": "b"}}      # c votes for itself -> rejected
    t = T.tally_votes(ballots, scores)
    assert t["rejected_ballots"] == ["c"]
    assert t["points"] == {"a": 5, "b": 5, "c": 4 + 4 - 2 - 2}
    assert t["dissent"] == ["c"] and t["ranking"][-1] == "c"


def test_ensembles_stay_inside_limits():
    reps = {m: T.risk_report(c["weights"], MU, COV["cov"], PRICES, RF) for m, c in CANDS.items()}
    short = {m: CANDS[m]["weights"] for m in ["max_sharpe", "risk_parity", "minimum_variance"]}
    for rule in T.ENSEMBLE_RULES:
        e = T.ensemble(short, reps, rule)
        assert abs(sum(e["member_weights"].values()) - 1) < 1e-3
        assert T.check_policy(e["weights"], 0.99, POLICY)["hard_breaches"] == []


def test_conditional_estimate_uses_only_prior_information():
    """Changing the final month's VIX must not change which past returns are selected."""
    import data_layer as D
    rets = D.asset_class_returns(PRICES)
    states = T.risk_state_history(PRICES)
    prior = states.shift(1).reindex(rets.index)
    today = states.iloc[-1]
    expected = 0.5 * rets[prior == today].mean() * 12 + 0.5 * ((1 + rets).prod() ** (12 / len(rets)) - 1)
    got = CMA["methods"]["conditional"]
    assert all(abs(got[k] - expected[k]) < 1e-4 for k in ASSET_KEYS)
    assert prior.iloc[0] == states.reindex(PRICES.index).shift(1).loc[rets.index[0]]
