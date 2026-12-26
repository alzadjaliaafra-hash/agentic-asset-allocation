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
import importlib          # noqa: E402
import chat_ui as UI      # noqa: E402
import faces              # noqa: E402
import feed as F          # noqa: E402
import scenarios          # noqa: E402
from engine import DONE   # noqa: E402

# The host updates files in place without restarting Python, so reload the wording and styling
# modules whenever their files change. Otherwise an update shows old text until a manual reboot.
for _mod in (faces, scenarios, F, UI):
    _stamp = os.path.getmtime(_mod.__file__)
    if getattr(_mod, "_loaded_stamp", _stamp) != _stamp:
        importlib.reload(_mod)
    _mod._loaded_stamp = _stamp
SCENARIOS = scenarios.SCENARIOS

MAX_RUNS_PER_SESSION = int(os.environ.get("AAA_MAX_RUNS", "12"))
ss = st.session_state
ss.setdefault("thread", [])
ss.setdefault("run", None)          # {"case", "config", "status": running|paused|done, "pending", "result"}


def show(markup: str, where=None) -> None:
    (where or st).markdown(markup, unsafe_allow_html=True)


def last_speaker():
    for m in reversed(ss["thread"]):
        if m.get("kind") != "aside":
            return m["sender"]
    return None


def say(msg: dict, where=None, fresh: bool = False) -> None:
    """Add a message to the chat. A second message in a row from one person drops the repeated name and face."""
    grouped = msg.get("kind") != "aside" and last_speaker() == msg["sender"]
    ss["thread"].append(msg)
    show(UI.message(msg, grouped=grouped, fresh=fresh), where)


def aside(text: str) -> dict:
    return {"kind": "aside", "sender": "system", "to": "team", "phase": "", "text": text}


def bubble(sender: str, to: str, text: str, **extra) -> dict:
    return {"sender": sender, "to": to, "kind": "chat", "phase": "", "text": text, **extra}


def closing(run: dict) -> list:
    """The lead's last word and the check against the proved outcome, built from the run's real result."""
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


def stream(case: dict, chat, roster_slot, tray_slot, pace: bool) -> None:
    """Run the team on a case and write the conversation into the chat as it happens.
    Each person is shown writing first; their message then takes the place of the writing bubble."""
    handle = engine.start_run(case)
    ss["run"] = {"case": case, "config": handle["config"], "status": "running", "pending": None, "result": None}
    state = {"slot": None, "who": None, "stage": 0}
    spoken, briefed = set(), None

    def writing(who: str) -> None:
        if state["slot"] is not None and state["who"] == who:
            return
        if state["slot"] is not None:
            state["slot"].empty()
        if who != "supervisor":
            state["stage"] = max(state["stage"], UI.STEP_OF.get(who, 0))
        show(UI.status(who, spoken, state["stage"]), roster_slot)
        state["slot"], state["who"] = chat.empty(), who
        show(UI.typing(who, grouped=last_speaker() == who), state["slot"])

    def deliver(msg: dict) -> None:
        who = "panel" if msg["sender"].startswith("c:") else msg["sender"]
        writing(who)
        if pace:
            time.sleep(min(3.4, 1.1 + len(msg.get("text", "")) / 75))
        grouped = last_speaker() == msg["sender"]
        if pace and UI.has_extras(msg):
            # words first, then the table, chart or notes unfold a moment later
            extras = ("rows", "quote", "bullets", "table", "weights", "note", "chips", "detail", "tools")
            show(UI.message({k: v for k, v in msg.items() if k not in extras}, grouped=grouped, fresh=True), state["slot"])
            time.sleep(0.9)
            ss["thread"].append(msg)
            show(UI.message(msg, grouped=grouped, late=True), state["slot"])
        else:
            say(msg, state["slot"], fresh=True)
        state["slot"], state["who"] = None, None
        spoken.add(who)
        if pace:
            time.sleep(0.9)

    show('<div class="aa-working"><i></i>The team is working on it</div>', tray_slot)
    while True:
        item = handle["queue"].get()
        if item is DONE:
            break
        kind = item.get("kind")
        if kind == "_working":
            who = item["who"]
            if pace and who in F.ON_IT and briefed != who:
                briefed = who
                deliver(bubble(who, "supervisor", F.ON_IT[who], plain=True))
            writing(who)
        elif kind == "_end":
            ss["run"].update(status="paused" if item["pending"] else "done", pending=item["pending"],
                             result={"outcome": item["outcome"], "values": item["values"]})
        elif kind == "_error":
            ss["run"]["status"] = "done"
            say(aside(f"Something went wrong: {item['text']}"), chat)
        elif kind == "aside":
            if state["slot"] is not None:                  # keep the note above whoever is writing
                state["slot"].empty()
                state["slot"], state["who"] = None, None
            say(item, chat)
        else:
            deliver(item)
    if state["slot"] is not None:
        state["slot"].empty()
    run = ss["run"]
    if run["status"] == "done" and run["result"]:
        for m in closing(run):
            say(m, chat, fresh=True)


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
    st.caption("The fund is a US public pension plan with a published investment policy. Market data: Yahoo Finance, "
               "frozen snapshot. Private-market classes use listed stand-ins (approximate). Not investment advice.")
    if engine.knowledge_missing:
        st.caption("Knowledge layer: client policy only. Not installed: " + ", ".join(engine.knowledge_missing))
    run_now = ss["run"]
    if run_now and (run_now["case"].get("proof") or {}).get("proof"):
        with st.expander("For reviewers: the proved outcome"):
            st.caption(F.nice("; ".join(run_now["case"]["proof"]["proof"])))

with st.container(key="topbar", horizontal=True):
    show(UI.brand(engine.live))
    if st.button("New review", key="reset", help="Clear the chat and start again"):
        ss["thread"], ss["run"] = [], None
        st.rerun()


def progress() -> tuple:
    """Stage and whether it is finished, from the conversation so far."""
    run, step = ss["run"], None
    for m in ss["thread"]:
        if m.get("kind") != "aside" and run:
            key = "panel" if m["sender"].startswith("c:") else m["sender"]
            step = max(step or 0, UI.STEP_OF.get(key, 0))
    return step, bool(run and run["status"] == "done")


roster_slot = st.empty()
show(UI.status(None, None, *progress()), roster_slot)

chat = st.container(key="chat", height=520, autoscroll=True)
if not ss["thread"]:
    ss["thread"].append(bubble("supervisor", "committee", "Hi, I am Afra. I run the multi-asset team. Pick a client "
                               "situation below and I will get everyone on it.", plain=True))
_prev = None
for m in ss["thread"]:
    show(UI.message(m, grouped=m.get("kind") != "aside" and _prev == m["sender"]), chat)
    if m.get("kind") != "aside":
        _prev = m["sender"]

run = ss["run"]
busy = bool(run and run["status"] == "running")
paused = bool(run and run["status"] == "paused")
action = None
chips = st.empty()
fresh = len(ss["thread"]) <= 1
with chips.container():
    if paused:
        with st.container(key="tray_decide", horizontal=True):
            if st.button("Approve", key="approve", help="You accept the flagged points"):
                action = ("decide", "APPROVE", "Approved. I accept the flagged points.")
            if st.button("Reject", key="reject"):
                action = ("decide", "REJECT", "Rejected.")
    elif not busy:
        if not fresh:
            show('<div class="aa-traylabel">Bring the team another situation</div>')
        with st.container(key="tray_grid" if fresh else "tray_row", horizontal=True, wrap=fresh):
            for cid in engine.presets:
                if st.button(f"{SCENARIOS[cid]['icon']}  {SCENARIOS[cid]['title']}", key=f"chip_{cid}"):
                    action = ("preset", cid)

if action:
    chips.empty()
    if action[0] == "decide":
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
        sc = SCENARIOS[action[1]]
        say(bubble("client", "supervisor", sc["ask"], chips=[sc["setting"]]), chat)
        case = engine.preset(action[1])
        if case:
            ss["runs"] = ss.get("runs", 0) + 1
            stream(case, chat, roster_slot, chips, pace)
    st.rerun()
