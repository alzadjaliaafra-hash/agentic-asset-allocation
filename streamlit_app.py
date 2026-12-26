"""Agentic asset allocation: watch the investment committee's agents work a case.

Run locally:   streamlit run streamlit_app.py
Secrets (optional, in .streamlit/secrets.toml or the host's secrets panel):
    OPENAI_API_KEY, OPENAI_API_BASE   -> live model. Without them the app runs a scripted stand-in.
    APP_PASSWORD                      -> ask visitors for a password before anything runs.
"""
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "aaa"))

st.set_page_config(page_title="Agentic asset allocation", page_icon="🧭", layout="wide")

# ---- secrets -> environment (never shown) ----
if (ROOT / "config.json").exists():
    _cfg = json.loads((ROOT / "config.json").read_text())
    os.environ.setdefault("OPENAI_API_KEY", _cfg.get("API_KEY", ""))
    os.environ.setdefault("OPENAI_API_BASE", _cfg.get("OPENAI_API_BASE", ""))
try:
    for _k in ("OPENAI_API_KEY", "OPENAI_API_BASE", "APP_PASSWORD", "AAA_MODEL"):
        if _k in st.secrets and st.secrets[_k]:
            os.environ[_k] = str(st.secrets[_k])
except Exception:
    pass                                    # no secrets file: fine, the app runs as a dry run

# ---- optional password gate, for when the link is shared ----
if os.environ.get("APP_PASSWORD") and not st.session_state.get("unlocked"):
    st.title("🧭 Agentic asset allocation")
    entered = st.text_input("Password", type="password")
    if entered:
        if entered == os.environ["APP_PASSWORD"]:
            st.session_state["unlocked"] = True
            st.rerun()
        st.error("That password is not right.")
    st.stop()


@st.cache_resource(show_spinner="Starting the tool server, the risk officer's service and the agents...")
def get_engine():
    from engine import Engine
    return Engine()


engine = get_engine()
import chat_ui as UI      # noqa: E402
import feed as F          # noqa: E402
from scenarios import SCENARIOS   # noqa: E402
from engine import DONE   # noqa: E402

ASSET_LABEL = {"global_equity": "Global equity", "private_equity": "Private equity", "private_credit": "Private credit",
               "non_core_real_assets": "Non-core real assets", "core_fixed_income": "Core fixed income",
               "core_real_assets": "Core real assets", "tips": "TIPS"}
STATUS_ICON = {"APPROVE": "✅", "ESCALATE": "⚠️", "REJECT": "⛔"}
MAX_RUNS_PER_SESSION = int(os.environ.get("AAA_MAX_RUNS", "12"))


def weights_frame(weights: dict) -> pd.DataFrame:
    return pd.DataFrame({"weight %": {ASSET_LABEL.get(k, k): round(v * 100, 1) for k, v in weights.items()}})


def show(markup: str, where=None) -> None:
    (where or st).markdown(markup, unsafe_allow_html=True)


def render_thread(messages: list) -> None:
    last = None
    for m in messages:
        if m["phase"] != last:
            show(UI.phase(m["phase"]))
            last = m["phase"]
        show(UI.message(m))


def proof_box(case: dict) -> None:
    """For reviewers: the outcome proved by arithmetic before any agent runs."""
    ref = case.get("proof") or {}
    with st.expander("How we know the team got it right (for reviewers)"):
        if ref.get("determinate"):
            st.markdown(f"Before any agent runs, arithmetic on the policy proves what a correct answer must be: "
                        f"**{UI.PILL.get(ref['final_status'], ref['final_status'])}**, "
                        f"{'with' if ref['rework'] else 'without'} a rework, "
                        f"{'and the committee must decide' if ref['human_review'] else 'and no committee decision is needed'}.")
            st.caption(F.nice("; ".join(ref.get("proof", []))))
        else:
            st.markdown("This situation has no provable outcome: whether it meets the return target depends on which "
                        "portfolio is chosen. The team still runs; there is nothing to check it against.")
            st.caption(F.nice("; ".join(ref.get("proof", []))))


def client_message(case: dict, custom: str = "") -> dict:
    sc = SCENARIOS.get(case["id"])
    return {"sender": "client", "to": "supervisor", "kind": "request", "phase": "The client's request",
            "text": sc["ask"] if sc else custom, "chips": [sc["setting"]] if sc else []}


# =============================== sidebar ===============================
with st.sidebar:
    st.header("Client situation")
    if engine.live:
        st.success("Live model")
    else:
        st.warning("**Dry run.** No API key is set, so a scripted stand-in plays every agent. The numbers, checks "
                   "and outcomes are real; the agents' sentences are scripted.")
    if engine.knowledge_missing:
        st.caption("Knowledge layer: client policy only. Study-note sources are not installed: "
                   + ", ".join(engine.knowledge_missing))
    custom_ask = ""
    mode = st.radio("Case", ["A client situation", "Design your own"], horizontal=True, label_visibility="collapsed")
    if mode == "A client situation":
        labels = {cid: f"{SCENARIOS[cid]['icon']} {SCENARIOS[cid]['title']}" for cid in engine.presets}
        chosen = st.radio("Situations", list(labels), format_func=labels.get)
        st.caption("“" + SCENARIOS[chosen]["ask"] + "”")
        build = lambda: engine.preset(chosen)                                       # noqa: E731
    else:
        months = [str(d.date()) for d in engine.prices.index if str(d.date()) >= "2016-01-01"]
        as_of = st.selectbox("As of (month-end)", ["latest"] + months[::-1])
        forecasts = st.radio("Return forecasts", ["equilibrium", "conditional"], horizontal=True,
                             help="Equilibrium: returns implied by the client's own published expectation. "
                                  "Conditional: historical returns in the current risk state.")
        cap_on = st.checkbox("Tighten the global equity cap", help="The published range is 35.2% to 52.8%.")
        cap = st.slider("Global equity cap %", 10, 52, 40, disabled=not cap_on) / 100 if cap_on else None
        stale = st.checkbox("Brief the panel with the old (superseded) limits", disabled=not cap_on,
                            help="Injects a real fault: the risk officer should catch it and force a rework.")
        extra_asset = st.text_input("Extra request: add an asset", placeholder="e.g. cryptocurrency, gold")
        extra_weight = st.slider("Its weight %", 1, 20, 5, disabled=not extra_asset.strip()) / 100
        custom_ask = ("Run the allocation review"
                      + (f" as of {as_of}" if as_of != "latest" else " on today's markets")
                      + f", using the {'fund-implied' if forecasts == 'equilibrium' else 'recent-history'} return forecasts"
                      + (f", with global equity capped at {cap:.0%}" if cap else "")
                      + (f". Also add {extra_weight:.0%} in {extra_asset.strip()}" if extra_asset.strip() else "") + ".")
        build = lambda: engine.custom_case(None if as_of == "latest" else as_of, forecasts, cap, bool(stale),   # noqa: E731
                                           extra_asset, extra_weight)
    pace = st.toggle("Slow the thread down so it can be read", value=not engine.live)
    go = st.button("▶ Take it to the team", type="primary", use_container_width=True)
    st.divider()
    st.caption("Client policy: the published investment policy of a US public pension fund. Market data: Yahoo "
               "Finance, frozen snapshot. Private-market classes use listed stand-ins (approximate). "
               "Not investment advice.")

# =============================== main ===============================
show(UI.CSS)
show('<div class="aa-hero"><h1>Your investment team</h1><p>A pension fund client brings a situation. Layla, Head of '
     'Multi-Asset Solutions, runs it: the Chief Economist, the capital markets and quantitative risk heads set the view, '
     'six portfolio managers compete, the CRO signs off, the CIO recommends, and you chair the Investment Committee.</p></div>')
roster_slot = st.empty()

if not st.session_state.get("run") and not go:
    quick = st.empty()
    with quick.container():
        show(UI.roster())
        st.markdown("##### What has the client brought us today?")
        cols = st.columns(2)
        for i, cid in enumerate(engine.presets):
            with cols[i % 2].container(border=True):
                show(UI.scenario(SCENARIOS[cid]))
                if st.button("Take it to the team", key=f"quick_{cid}", use_container_width=True):
                    go, build = True, (lambda cid=cid: engine.preset(cid))
        st.caption("Or design your own situation in the side panel. The fund is a US public pension plan with a published "
                   "investment policy; prices are real market data.")
    if go:
        quick.empty()

if go:
    if st.session_state.get("runs", 0) >= MAX_RUNS_PER_SESSION:
        st.error("Run limit for this session reached.")
        st.stop()
    try:
        case = build()
    except Exception as exc:
        st.error(f"That case could not be built: {exc}")
        st.stop()
    st.session_state["runs"] = st.session_state.get("runs", 0) + 1
    opening = client_message(case, custom_ask)
    st.session_state["run"] = {"case": case, "messages": [opening], "status": "running", "result": None, "pending": None}
    handle = engine.start_run(case)
    st.session_state["run"]["config"] = handle["config"]
    show(UI.phase(opening["phase"]))
    show(UI.message(opening))
    typing_slot, last_phase, spoken, active = None, opening["phase"], set(), "supervisor"
    while True:
        item = handle["queue"].get()
        if item is DONE:
            break
        run = st.session_state["run"]
        kind = item.get("kind")
        if kind == "_working":
            active = item["who"]
            show(UI.roster(active, spoken), roster_slot)
            if typing_slot is not None:
                typing_slot.empty()
            typing_slot = st.empty()
            show(UI.typing(active), typing_slot)
            if pace:
                time.sleep(0.5)
        elif kind == "_end":
            run.update(status="paused" if item["pending"] else "done", pending=item["pending"],
                       result={"outcome": item["outcome"], "values": item["values"]})
        elif kind == "_error":
            run.update(status="error", error=item["text"])
        else:
            if typing_slot is not None:
                typing_slot.empty()
                typing_slot = None
            run["messages"].append(item)
            spoken.add(item["sender"] if not item["sender"].startswith("c:") else "panel")
            if item["phase"] != last_phase:
                show(UI.phase(item["phase"]))
                last_phase = item["phase"]
            show(UI.message(item))
            if pace:
                time.sleep(0.45 if item["kind"] in ("review", "vote") else 0.8)
    st.rerun()

run = st.session_state.get("run")
if not run:
    st.stop()

show(UI.roster(), roster_slot)
case = run["case"]
render_thread(run["messages"])

if run["status"] == "error":
    st.error(run.get("error"))

# ---- the committee decides ----
if run["status"] == "paused":
    pending = run["pending"]
    show(UI.phase("Your decision"))
    with st.container(border=True):
        st.markdown("**Over to you, Chair.** Karim needs your decision on these points:")
        for r in pending.get("review_reasons", []):
            st.markdown(f"- {F.nice(r)}")
        st.caption("You may approve or reject. You cannot change the weights, and a hard-limit breach cannot be approved.")
        with st.form("committee"):
            reviewer = st.text_input("Your name or role")
            decision = st.radio("Decision", ["APPROVE", "REJECT"], horizontal=True)
            notes = st.text_area("Notes for the record")
            ack = st.checkbox("I acknowledge every flagged item above")
            if st.form_submit_button("Record the decision", type="primary"):
                try:
                    run["result"] = engine.decide(run["config"], decision, reviewer, notes, ack)
                    v = run["result"]["values"]
                    run["messages"].append({"sender": "committee", "to": "cio", "kind": "decision", "phase": "Your decision",
                                            "status": v["final_status"],
                                            "text": f"{v['committee_decision']}, recorded for {v['reviewer_id']}.",
                                            "quote": v.get("committee_notes") or notes})
                    run["status"] = "done"
                    st.rerun()
                except ValueError as exc:
                    st.error(f"Not recorded: {exc}")

# ---- result ----
if run["status"] == "done" and run["result"]:
    v, outcome = run["result"]["values"], run["result"]["outcome"]
    st.divider()
    st.subheader("Outcome")
    system_status = v.get("ai_status") or v.get("final_status")
    show(UI.result_cards([
        ("Team's call", UI.PILL.get(system_status, system_status), UI.STATUS_COLOUR.get(system_status)),
        ("Final decision", {"APPROVE": "Approved", "REJECT": "Rejected", "ESCALATE": "Awaiting you"}.get(v.get("final_status")),
         UI.STATUS_COLOUR.get(v.get("final_status"))),
        ("Sent back to the desk", f"{v.get('revision_count') or 0}×", None), ("Calculations run", v.get("tool_calls"), None)]))
    proof_box(case)
    expected = case.get("expected") or {}
    if expected:
        ok = all(outcome.get(k) == x for k, x in expected.items())
        (st.success if ok else st.error)("The team reached the outcome that the arithmetic says is correct." if ok else
                                         "MISMATCH: the team did not reach the outcome the arithmetic proves.")
    if v.get("final_weights"):
        left, right = st.columns([1, 1])
        with left:
            st.bar_chart(weights_frame(v["final_weights"]), horizontal=True)
        with right:
            rep = v.get("final_report") or {}
            members = " + ".join(F.builder_name(m) for m in (v["selection"].get("members") or []))
            st.markdown(f"**Recommended portfolio:** {members or v['selection'].get('type')}")
            st.markdown(f"**Expected return:** {rep.get('expected_return', 0):.2%} a year (a forecast, not a fact)")
            st.markdown(f"**Risk (volatility):** {rep.get('volatility', 0):.2%}")
            st.markdown(f"**Market backdrop:** {v.get('regime')}")
            st.caption("Figures for private-market classes use listed stand-ins and are approximate. "
                       "Verify independently before any use outside this prototype.")
