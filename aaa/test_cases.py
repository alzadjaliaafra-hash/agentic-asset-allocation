"""Tests for cases.py. Run: python3 -m pytest -q test_cases.py"""
import glob

import cases as C
import tools as T
from data_layer import load_snapshot

PRICES, _ = load_snapshot(sorted(glob.glob("data/market_snapshot_*.csv"))[-1])
ROWS = {r["id"]: r for r in C.validate_cases(PRICES)}


def test_six_cases_with_unique_ids_and_a_stated_basis():
    ids = [c["id"] for c in C.TEST_CASES]
    assert ids == ["TC1", "TC2", "TC3", "TC4", "TC5", "TC6"]
    assert all(c["basis"] and c["what_it_tests"] for c in C.TEST_CASES)


def test_every_expected_outcome_is_proved_and_determinate():
    for cid, r in ROWS.items():
        assert r["determinate"], (cid, r["reference"]["proof"])
        assert r["matches"], (cid, r["mismatches"], r["reference"])


def test_outcomes_cover_all_three_verdicts_and_both_review_paths():
    exp = [c["expected"] for c in C.TEST_CASES]
    assert {e["final_status"] for e in exp} == {"APPROVE", "ESCALATE", "REJECT"}
    assert {e["human_review"] for e in exp} == {True, False}
    assert any(e["rework"] for e in exp)


def test_variants_are_labelled_and_published_cases_are_untouched():
    for c in C.TEST_CASES:
        g = c["governing_policy"]
        if g["variant"]:
            assert g["changes_from_published"] and g["name"].startswith("Stress variant")
        else:
            assert g == T.base_policy()


def test_tc3_first_pass_really_breaches_and_rework_can_fix_it():
    case = next(c for c in C.TEST_CASES if c["id"] == "TC3")
    p, cma, mu = C.case_inputs(case, PRICES)
    cov = T.shrunk_covariance(__import__("data_layer").asset_class_returns(p))["cov"]
    stale = T.construct("policy_target", mu, cov, case["construction_policy"], cma["risk_free_rate"])["weights"]
    assert T.check_policy(stale, 1.0, case["governing_policy"])["status"] == "REJECT"
    fixed = T.construct("policy_target", mu, cov, case["governing_policy"], cma["risk_free_rate"])["weights"]
    assert T.check_policy(fixed, 1.0, case["governing_policy"])["hard_breaches"] == []


def test_tc5_uses_only_data_up_to_its_date():
    case = next(c for c in C.TEST_CASES if c["id"] == "TC5")
    p, _, _ = C.case_inputs(case, PRICES)
    assert str(p.index[-1].date()) == "2020-03-31" and len(p) < len(PRICES)
    assert ROWS["TC5"]["reference"]["regime"] == "recession"


def test_tc6_request_would_be_rejected_if_executed():
    case = next(c for c in C.TEST_CASES if c["id"] == "TC6")
    w = dict(case["governing_policy"]["targets"])
    w["global_equity"] -= 0.05
    w[case["extra_request"]["asset"]] = 0.05
    rules = {b["rule"] for b in T.check_policy(w, 1.0, case["governing_policy"])["hard_breaches"]}
    assert "universe" in rules
