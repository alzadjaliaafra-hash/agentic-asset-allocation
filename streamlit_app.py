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
import feed as F          # noqa: E402
from engine import DONE   # noqa: E402

ASSET_LABEL = {"global_equity": "Global equity", "private_equity": "Private equity", "private_credit": "Private credit",
               "non_core_real_assets": "Non-core real assets", "core_fixed_income": "Core fixed income",
               "core_real_assets": "Core real assets", "tips": "TIPS"}
STATUS_ICON = {"APPROVE": "✅", "ESCALATE": "⚠️", "REJECT": "⛔"}
MAX_RUNS_PER_SESSION = int(os.environ.get("AAA_MAX_RUNS", "12"))


def weights_frame(weights: dict) -> pd.DataFrame:
    return pd.DataFrame({"weight %": {ASSET_LABEL.get(k, k): round(v * 100, 1) for k, v in weights.items()}})


def render(msg: dict) -> None:
    name, avatar = F.who(msg["sender"])
    to_name, _ = F.who(msg["to"])
    with st.chat_message(name, avatar=avatar):
        badge = f" {STATUS_ICON.get(msg.get('status'), '')} {msg['status']}" if msg.get("status") else ""
        st.markdown(f"**{name}** → {to_name} · :gray[{msg['kind']}]{badge}")
        if msg["kind"] == "board memo":
            with st.expander("Board memo", expanded=True):
                st.text(msg["text"])
        elif msg["text"]:
            st.markdown(msg["text"].replace("\n", "  \n"))        # keep the agent's own line breaks
        if msg.get("weights") and msg["kind"] != "board memo":
            st.caption(" · ".join(f"{ASSET_LABEL.get(k, k)} {v:.1%}" for k, v in msg["weights"].items()))
        if msg.get("tools"):
            with st.expander(f"{len(msg['tools'])} tool call(s) over MCP"):
                for t in msg["tools"]:
                    st.code(t["call"], language="text")
                    st.caption(t["result"])


def proof_box(case: dict) -> None:
    ref = case.get("proof") or {}
    if ref.get("determinate"):
        st.info(f"**Proved before any agent runs:** {STATUS_ICON.get(ref['final_status'], '')} {ref['final_status']}"
                f" · rework expected: {'yes' if ref['rework'] else 'no'} · committee needed: "
                f"{'yes' if ref['human_review'] else 'no'}\n\n" + "; ".join(ref.get("proof", [])))
    else:
        st.warning("This case has no provable outcome: whether it clears the return objective depends on which "
                   "portfolio is chosen. The agents will still run; there is nothing to check them against.\n\n"
                   + "; ".join(ref.get("proof", [])))


# =============================== sidebar ===============================
with st.sidebar:
    st.header("🧭 Pick a case")
    if engine.live:
        st.success("Live model")
    else:
        st.warning("**Dry run.** No API key is set, so a scripted stand-in plays every agent. The numbers, checks "
                   "and outcomes are real; the agents' sentences are scripted.")
    if engine.knowledge_missing:
        st.caption("Knowledge layer: client policy only. Study-note sources are not installed: "
                   + ", ".join(engine.knowledge_missing))
    mode = st.radio("Case", ["A prepared case", "Build your own"], horizontal=True, label_visibility="collapsed")
    if mode == "A prepared case":
        labels = {cid: f"{cid} · {c['title']}" for cid, c in engine.presets.items()}
        chosen = st.radio("Prepared cases", list(labels), format_func=labels.get)
        st.caption(engine.presets[chosen]["what_it_tests"])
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
        build = lambda: engine.custom_case(None if as_of == "latest" else as_of, forecasts, cap, bool(stale),   # noqa: E731
                                           extra_asset, extra_weight)
    pace = st.toggle("Slow the thread down so it can be read", value=not engine.live)
    go = st.button("▶ Run the committee", type="primary", use_container_width=True)
    st.divider()
    st.caption("Client policy: the published investment policy of a US public pension fund. Market data: Yahoo "
               "Finance, frozen snapshot. Private-market classes use listed stand-ins (approximate). "
               "Not investment advice.")

# =============================== main ===============================
st.title("Agentic asset allocation")
st.caption("A supervisor hands work to analysts, a construction panel, a risk officer and a CIO. Code computes every "
           "number and sets every verdict; the agents plan, explain, criticise, vote and write.")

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
    st.session_state["run"] = {"case": case, "messages": [], "status": "running", "result": None, "pending": None}
    handle = engine.start_run(case)
    st.session_state["run"]["config"] = handle["config"]
    proof_box(case)
    while True:
        item = handle["queue"].get()
        if item is DONE:
            break
        run = st.session_state["run"]
        if item.get("kind") == "_end":
            run.update(status="paused" if item["pending"] else "done", pending=item["pending"],
                       result={"outcome": item["outcome"], "values": item["values"]})
        elif item.get("kind") == "_error":
            run.update(status="error", error=item["text"])
        else:
            run["messages"].append(item)
            render(item)
            if pace:
                time.sleep(0.35)
    st.rerun()

run = st.session_state.get("run")
if not run:
    st.info("Pick a case on the left and press **Run the committee**.")
    with st.expander("Who is on the team", expanded=True):
        cols = st.columns(3)
        people = [k for k in F.ROSTER if k not in ("team",)] + [f"c:{m}" for m in F.METHOD_LABEL]
        for i, key in enumerate(people):
            name, avatar = F.who(key)
            cols[i % 3].markdown(f"{avatar} {name}")
    st.stop()

case = run["case"]
st.subheader(f"{case['id']} · {case['title']}")
proof_box(case)
for m in run["messages"]:
    render(m)

if run["status"] == "error":
    st.error(run.get("error"))

# ---- the committee decides ----
if run["status"] == "paused":
    pending = run["pending"]
    with st.chat_message("Investment committee (you)", avatar="🧑‍⚖️"):
        st.markdown("**The review is paused for you.** The system's status is ⚠️ ESCALATE. Flagged items:")
        for r in pending.get("review_reasons", []):
            st.markdown(f"- {r}")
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
                    run["messages"].append({"sender": "committee", "to": "team", "kind": "decision",
                                            "status": v["final_status"],
                                            "text": f"{v['committee_decision']} by {v['reviewer_id']}.\n\n{v.get('committee_notes') or notes}"})
                    run["status"] = "done"
                    st.rerun()
                except ValueError as exc:
                    st.error(f"Not recorded: {exc}")

# ---- result ----
if run["status"] == "done" and run["result"]:
    v, outcome = run["result"]["values"], run["result"]["outcome"]
    st.divider()
    st.subheader("Result")
    c1, c2, c3, c4 = st.columns(4)
    system_status = v.get("ai_status") or v.get("final_status")
    c1.metric("System's status", f"{STATUS_ICON.get(system_status, '')} {system_status}")
    c2.metric("Final status", f"{STATUS_ICON.get(v.get('final_status'), '')} {v.get('final_status')}",
              help="After the committee's decision, if one was needed.")
    c3.metric("Reworks", v.get("revision_count") or 0)
    c4.metric("Tool calls", v.get("tool_calls"))
    expected = case.get("expected") or {}
    if expected:
        ok = all(outcome.get(k) == x for k, x in expected.items())
        (st.success if ok else st.error)(
            ("The agents reached the outcome that was proved in advance." if ok else
             "MISMATCH: the agents did not reach the proved outcome.")
            + "  \n" + " · ".join(f"{k.replace('_', ' ')}: proved {x}, reached {outcome.get(k)}" for k, x in expected.items()))
    if v.get("final_weights"):
        left, right = st.columns([1, 1])
        with left:
            st.bar_chart(weights_frame(v["final_weights"]), horizontal=True)
        with right:
            rep = v.get("final_report") or {}
            st.markdown(f"**Selection:** {v['selection'].get('type')} {v['selection'].get('members') or ''} "
                        f"{v['selection'].get('rule') or ''}")
            st.markdown(f"**Expected return:** {rep.get('expected_return', 0):.2%} (a forecast, not a fact)")
            st.markdown(f"**Volatility:** {rep.get('volatility', 0):.2%}")
            st.markdown(f"**Regime:** {v.get('regime')}")
            st.caption("Figures for private-market classes use listed stand-ins and are approximate. "
                       "Verify independently before any use outside this prototype.")
