"""Agentic asset allocation: watch the investment committee's agents work a case.

Run locally:   streamlit run streamlit_app.py
Secrets (optional, in .streamlit/secrets.toml or the host's secrets panel):
    OPENAI_API_KEY, OPENAI_API_BASE   -> live model. Without them the app runs a scripted stand-in.
    APP_PASSWORD                      -> ask visitors for a password before anything runs.
"""
import json
import os
import re
import sys
import time
from pathlib import Path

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
from engine import DONE   # noqa: E402
from scenarios import SCENARIOS   # noqa: E402

MAX_RUNS_PER_SESSION = int(os.environ.get("AAA_MAX_RUNS", "12"))
MONTH_ENDS = [str(d.date()) for d in engine.prices.index if str(d.date()) >= "2016-01-01"]
ss = st.session_state
ss.setdefault("thread", [])
ss.setdefault("run", None)          # {"case", "config", "status": running|paused|done, "pending", "result"}


def show(markup: str, where=None) -> None:
    (where or st).markdown(markup, unsafe_allow_html=True)


def say(msg: dict, where=None) -> None:
    ss["thread"].append(msg)
    show(UI.message(msg), where)


def aside(text: str) -> dict:
    return {"kind": "aside", "sender": "system", "to": "team", "phase": "", "text": text}


def bubble(sender: str, to: str, text: str, **extra) -> dict:
    return {"sender": sender, "to": to, "kind": "chat", "phase": "", "text": text, **extra}


def closing(run: dict) -> list:
    """Layla's last word and the check against the proved outcome, built from the run's real result."""
    v, outcome, case = run["result"]["values"], run["result"]["outcome"], run["case"]
    out, status, decided = [], v.get("final_status"), v.get("committee_decision")
    rep = v.get("final_report") or {}
    if decided == "APPROVE":
        out.append(bubble("supervisor", "committee", "Recorded, thank you. I will take the approved allocation to the client: expected "
                          f"return **{rep.get('expected_return', 0):.2%}**, risk **{rep.get('volatility', 0):.2%}**.",
                          weights=v.get("final_weights"), status="APPROVED", plain=True))
    elif decided == "REJECT":
        out.append(bubble("supervisor", "committee", "Recorded. The recommendation is withdrawn and I will go back to the client.",
                          status="REJECTED", plain=True))
    elif status == "APPROVE":
        out.append(bubble("supervisor", "client", "That is a clean one: inside every limit and it meets the return target, so it "
                          "does not need the committee. The allocation is yours.", weights=v.get("final_weights"),
                          status="APPROVE", plain=True))
    expected = case.get("expected") or {}
    if expected:
        ok = all(outcome.get(k) == x for k, x in expected.items())
        out.append(aside("✓ Checked: the team reached the outcome that arithmetic on the policy proves is correct."
                         if ok else "✗ MISMATCH: the team did not reach the outcome the policy arithmetic proves."))
    return out


def stream(case: dict, chat, roster_slot, pace: bool) -> None:
    """Run the team on a case and write the conversation into the chat as it happens."""
    handle = engine.start_run(case)
    ss["run"] = {"case": case, "config": handle["config"], "status": "running", "pending": None, "result": None}
    typing_slot, spoken = None, set()
    while True:
        item = handle["queue"].get()
        if item is DONE:
            break
        kind = item.get("kind")
        if kind == "_working":
            show(UI.roster(item["who"], spoken), roster_slot)
            if typing_slot is not None:
                typing_slot.empty()
            typing_slot = chat.empty()
            show(UI.typing(item["who"]), typing_slot)
            if pace:
                time.sleep(0.9)
        elif kind == "_end":
            ss["run"].update(status="paused" if item["pending"] else "done", pending=item["pending"],
                             result={"outcome": item["outcome"], "values": item["values"]})
        elif kind == "_error":
            ss["run"]["status"] = "done"
            say(aside(f"Something went wrong: {item['text']}"), chat)
        else:
            if typing_slot is not None:
                typing_slot.empty()
                typing_slot = None
            spoken.add("panel" if item["sender"].startswith("c:") else item["sender"])
            say(item, chat)
            if pace:
                time.sleep(1.1)
    if typing_slot is not None:
        typing_slot.empty()
    run = ss["run"]
    if run["status"] == "done" and run["result"]:
        for m in closing(run):
            say(m, chat)


# =============================== page ===============================
show(UI.CSS)
with st.sidebar:
    st.subheader("About this demo")
    if engine.live:
        st.success("Live model")
    else:
        st.warning("**Demo mode.** No API key is set, so the team's sentences are scripted. The numbers, limits, checks "
                   "and outcomes are real.")
    pace = st.toggle("Natural pace", value=True, help="Off: the conversation appears as fast as it is computed.")
    if st.button("Start a new conversation", use_container_width=True):
        ss["thread"], ss["run"] = [], None
        st.rerun()
    st.caption("The fund is a US public pension plan with a published investment policy. Market data: Yahoo Finance, "
               "frozen snapshot. Private-market classes use listed stand-ins (approximate). Not investment advice.")
    if engine.knowledge_missing:
        st.caption("Knowledge layer: client policy only. Not installed: " + ", ".join(engine.knowledge_missing))
    run_now = ss["run"]
    if run_now and (run_now["case"].get("proof") or {}).get("proof"):
        with st.expander("For reviewers: the proved outcome"):
            st.caption(F.nice("; ".join(run_now["case"]["proof"]["proof"])))

show('<div class="aa-hero slim"><h1>Your investment team</h1>'
     + ('' if engine.live else '<span>demo mode</span>') + '</div>')
roster_slot = st.empty()
show(UI.roster(), roster_slot)

chat = st.container(key="chat", height=520, autoscroll=True)
if not ss["thread"]:
    ss["thread"].append(bubble("supervisor", "committee", "Hi, I am Layla. I run the multi-asset team. Tell me what the client "
                               "needs, or pick a situation below, and I will get everyone on it.", plain=True))
for m in ss["thread"]:
    show(UI.message(m), chat)

run = ss["run"]
busy = bool(run and run["status"] == "running")
paused = bool(run and run["status"] == "paused")
action = None
chips = st.empty()
with chips.container(key="chips", horizontal=True, wrap=False):
    if paused:
        if st.button("✓ Approve, I accept the flagged points", type="primary"):
            action = ("decide", "APPROVE", "Approved. I accept the flagged points.")
        if st.button("✗ Reject"):
            action = ("decide", "REJECT", "Rejected.")
    elif not busy:
        for cid in engine.presets:
            if st.button(f"{SCENARIOS[cid]['icon']} {SCENARIOS[cid]['title']}", key=f"chip_{cid}"):
                action = ("preset", cid)
typed = st.chat_input("Approve, reject, or add a note…" if paused else "Ask the team… e.g. cap equity at 40% and add 5% gold")
if typed and not action:
    action = ("text", typed.strip()[:500])

if action:
    chips.empty()
    if action[0] == "text" and paused:
        word = action[1].lower()
        action = (("decide", "APPROVE", action[1]) if re.search(r"\bapprov|\baccept|\byes\b|go ahead", word) else
                  ("decide", "REJECT", action[1]) if re.search(r"\breject|\bdecline|\bno\b", word) else ("waiting", action[1]))
    if action[0] == "waiting":
        say(bubble("committee", "cio", action[1]), chat)
        say(bubble("cio", "committee", "I need a clear decision before we can move: approve or reject?", plain=True), chat)
    elif action[0] == "decide":
        say(bubble("committee", "cio", action[2]), chat)
        try:
            run["result"] = engine.decide(run["config"], action[1], "Chair, Investment Committee", action[2], action[1] == "APPROVE")
            run["status"] = "done"
            for m in closing(run):
                say(m, chat)
        except ValueError as exc:
            say(aside(f"Not recorded: {exc}"), chat)
    elif ss.get("runs", 0) >= MAX_RUNS_PER_SESSION:
        say(aside("Run limit for this session reached."), chat)
    else:
        case = None
        if action[0] == "preset":
            sc = SCENARIOS[action[1]]
            say(bubble("client", "supervisor", sc["ask"], chips=[sc["setting"]]), chat)
            case = engine.preset(action[1])
        else:
            say(bubble("committee", "supervisor", action[1]), chat)
            got = F.read_request(action[1], MONTH_ENDS)
            if not got["understood"]:
                say(bubble("supervisor", "committee", "I can run an allocation review for the client. Tell me what to change: a date "
                           "(\"as of March 2020\"), an equity cap (\"cap equity at 40%\"), the consultant's optimistic "
                           "forecasts, or an asset to add (\"5% in gold\"). Or pick a situation below.", plain=True), chat)
            else:
                say(aside("Layla understood: " + "; ".join(got["understood"]) + "."), chat)
                try:
                    case = engine.custom_case(got["as_of"], got["forecasts"], got["equity_cap"], False,
                                              got["extra_asset"], got["extra_weight"])
                except Exception as exc:
                    say(aside(f"That request could not be set up: {exc}"), chat)
        if case:
            ss["runs"] = ss.get("runs", 0) + 1
            stream(case, chat, roster_slot, pace)
    st.rerun()
