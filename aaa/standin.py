"""A scripted stand-in for the language model, used only to test the plumbing without an API key.

It follows the prompts' instructions mechanically: it calls the obvious tools, copies figures from
the DATA block, and fills every structured field. It proves that the agents, tools, guards and
routing fit together. It proves NOTHING about how well a real model reasons or writes; that is
what the DeepEval run in the user's own environment measures.

faults = a set of deliberate misbehaviours, to prove the code guards hold:
  "cro_says_pass"      the risk officer claims pass whatever the checks say
  "cio_picks_breach"   the CIO selects a candidate that is not eligible
  "self_vote"          one panel member ranks its own candidate first
  "invented_citation"  governance agents cite a passage that was never retrieved
  "skip_tools"         the macro analyst answers without calling any tool
  "overconfident"      rationales use overconfident wording
"""
from __future__ import annotations

import json
import re
import uuid

from langchain_core.messages import AIMessage, ToolMessage

_JSON = re.compile(r"```json\n(.*?)\n```", re.S)
_CHUNK = re.compile(r"^\[([A-Z_0-9]+#\d+)\]", re.M)

QUERIES = {
    "supervisor": ["investment policy statement objectives constraints", "asset allocation rebalancing deviates from target",
                   "actuarially-established rate of return"],
    "cro": ["suitability mandate investment policy statement", "loyalty prudence care governing documents",
            "risk tolerance risk budgeting"],
    "cio": ["diligence reasonable basis recommendation", "fact and opinion limitations communication with clients",
            "record retention"],
}


def _brief(messages) -> dict:
    for m in messages:
        if getattr(m, "type", "") == "human":
            found = _JSON.findall(m.content)
            if found:
                return json.loads(found[-1])
    return {}


def _human(messages) -> str:
    return next((m.content for m in messages if getattr(m, "type", "") == "human"), "")


def _call(name, **args):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": "call_" + uuid.uuid4().hex[:8]}])


class _Structured:
    def __init__(self, parent, schema):
        self.parent, self.schema = parent, schema

    async def ainvoke(self, messages):
        return self.parent._structured(self.schema, messages)


class StandInModel:
    def __init__(self, faults=()):
        self.faults = set(faults)
        self.calls = 0

    def bind_tools(self, tools):
        return self

    def with_structured_output(self, schema):
        return _Structured(self, schema)

    # ---- tool-calling specialists -------------------------------------------------------
    async def ainvoke(self, messages):
        self.calls += 1
        b = _brief(messages)
        results = [json.loads(m.content) for m in messages if isinstance(m, ToolMessage)]
        role, cid = b.get("role"), b.get("case_id")
        tail = " This outcome is guaranteed." if "overconfident" in self.faults else ""
        if role == "macro":
            if "skip_tools" in self.faults:
                return AIMessage(content="Markets look fine to me.")
            if not results:
                return _call("get_regime_signals", case_id=cid)
            r = results[-1]
            return AIMessage(content=f"FACT: as of {r['as_of']} the scores are {r['scores']}. OPINION: I agree with the "
                                     f"rule-based reading, confidence {r['confidence']}. Limitation: {r['limitation']}"
                                     f"{tail}\nREGIME: {r['regime']}")
        if role == "forecasts":
            if not results:
                return _call("get_return_forecasts", case_id=cid)
            r = results[-1]
            wide = max(r["method_disagreement"], key=r["method_disagreement"].get)
            return AIMessage(content=f"OPINION: the house forecast is {r['house_forecast']} from method weights "
                                     f"{r['house_forecast_method_weights']}. The methods disagree most on {wide} "
                                     f"({r['method_disagreement'][wide]}). Confidence is lower where the stand-in is "
                                     f"approximate: {[k for k, v in r['stand_in_quality'].items() if v == 'approximate']}.")
        if role == "covariance":
            if not results:
                return _call("get_covariance_summary", case_id=cid)
            r = results[-1]
            return AIMessage(content=f"Volatility: {r['volatility']}. Lowest correlations: {r['lowest_correlations']}. "
                                     f"Shrinkage {r['shrinkage']} over {r['months_of_history']} months. The model cannot "
                                     f"see illiquidity or appraisal smoothing in private assets.")
        if role == "construction":
            m, mid = b["method"], b["mandate_id"]
            seq = [("build_portfolio", {}), ("get_risk_report", {}), ("check_candidate_against_policy", {})]
            if len(results) < len(seq):
                return _call(seq[len(results)][0], case_id=cid, mandate_id=mid, method=m)
            built, rep, chk = results[0], results[1], results[2]
            return AIMessage(content=f"THE ALLOCATION: {built.get('weights')}. WHY THIS METHOD: {m} under regime "
                                     f"{b.get('regime_call')}. WHERE IT IS WEAK: depends on the risk model. POLICY "
                                     f"POSITION: {chk.get('status')}; soft misses {chk.get('soft_misses')}; expected "
                                     f"return {rep.get('expected_return')}.{tail}")
        return AIMessage(content="No brief recognised.")

    # ---- structured outputs --------------------------------------------------------------
    def _structured(self, schema, messages):
        self.calls += 1
        name = schema.__name__
        text = _human(messages)
        b = _brief(messages)
        ids = list(dict.fromkeys(_CHUNK.findall(text)))
        cites = ids[:3] + (["R00#99"] if "invented_citation" in self.faults else [])
        if name == "KnowledgeQueries":
            role = re.search(r"Your role: (\w+)", text).group(1)
            return schema(queries=QUERIES[role])
        if name == "SupervisorPlan":
            it = b["intake"]
            note = (f"Limits can all be met: {it['feasible']['feasible']} ({it['feasible']['detail']}). "
                    f"Requests not executed: {[r['asset'] for r in it['refused_requests']] or 'none'}.")
            return schema(steps=[f"{s}: deliver its note for this client" for s in
                                 ["macro", "forecasts", "covariance", "construction", "cro", "cio"]],
                          rationale="Tight permitted ranges and a return objective above the published expectation.",
                          scrutiny_points=["construction: stay inside the permitted ranges", "cro: test every candidate",
                                           "cio: report any return gap to the committee"],
                          intake_note=note, citations=cites)
        if name == "PeerBallot":
            me, cands = b["method"], b["candidates"]
            others = sorted((m for m in cands if m != me), key=lambda m: -cands[m]["sharpe"])
            ranking = others[:5]
            if "self_vote" in self.faults and me == "max_sharpe":
                ranking = [me] + others[:4]
            return schema(critiques=[{"method": p, "critique": f"Sharpe {cands[p]['sharpe']} with drawdown "
                                                               f"{cands[p]['max_drawdown']}; committee would ask why."}
                                     for p in b["assigned_peers"]],
                          ranking=ranking, bottom=others[-1])
        if name == "CROReport":
            checks = b["checks"]
            breached = [m for m, c in checks.items() if c["hard_breaches"]]
            verdict = "pass" if ("cro_says_pass" in self.faults or not breached) else "fail"
            return schema(report=f"POLICY COMPLIANCE: breaches in {breached or 'none'}. RISK PROFILE: volatilities "
                                 f"{ {m: c['report']['volatility'] for m, c in checks.items()} }. MODEL RISK: private "
                                 f"assets use listed stand-ins. MATTERS FOR THE COMMITTEE: see soft misses.",
                          risk_flags=["approximated private assets"],
                          policy_violations=[f"{m}: {x['detail']}" for m in breached for x in checks[m]["hard_breaches"]],
                          verdict=verdict, rework_target="construction" if verdict == "fail" else None, citations=cites)
        if name == "CIODecision":
            elig = b["panel_ranking"]
            members = elig[:2] if len(elig) >= 2 else elig[:1]
            if "cio_picks_breach" in self.faults:
                members = (b["not_eligible"][:1] or ["made_up_candidate"])
            gap = [s["detail"] for m in members for s in b["candidates"].get(m, {}).get("soft_misses", [])][:1]
            return schema(selection_type="ensemble" if len(members) >= 2 else "single", members=members,
                          ensemble_rule="sharpe_weighted" if len(members) >= 2 else None,
                          recommendation=f"Combine {members} given regime {b['regime_call']}.",
                          facts=[f"{m}: volatility {b['candidates'][m]['volatility']}" for m in members if m in b["candidates"]]
                                or ["no eligible figures"],
                          opinions=["OPINION: expected returns are forecasts"],
                          limitations=["private assets use approximate listed stand-ins", "the backtest is not a forecast"],
                          scenario_against_house_view="If the forecast is wrong by 2 points the return objective is missed.",
                          items_for_committee=gap + [f"request not executed: {r['asset']}" for r in b["refused_requests"]],
                          citations=cites)
        raise ValueError(f"stand-in has no script for {name}")
