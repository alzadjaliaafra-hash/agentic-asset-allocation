"""HTML for the team chat. Every piece of agent or user text is escaped before it is placed in markup."""
from __future__ import annotations

import html
import re
from typing import Any, Dict, List, Optional

import faces
import feed as F

PILL = {"APPROVED": "Approved", "REJECTED": "Rejected", "APPROVE": "Good to go", "ESCALATE": "Needs your sign-off", "REJECT": "Cannot proceed", "pass": "Passed", "fail": "Not signed off",
        "pass_with_conditions": "Passed with conditions"}
STATUS_COLOUR = {"APPROVED": "#059669", "REJECTED": "#dc2626", "pass_with_conditions": "#d97706", "APPROVE": "#059669", "ESCALATE": "#d97706", "REJECT": "#dc2626", "pass": "#059669", "fail": "#dc2626"}

CSS = """
<style>
.block-container {max-width: 880px; padding-top: 2.2rem;}
.aa-hero h1 {font-size: 1.7rem; margin: 0 0 .2rem 0; letter-spacing: -.02em;}
.aa-hero p {color: #64748b; margin: 0; font-size: .92rem;}
.aa-roster {display: flex; flex-wrap: wrap; gap: .45rem; margin: 1rem 0 .4rem 0;}
.aa-chip {display: flex; align-items: center; gap: .45rem; padding: .28rem .7rem .28rem .3rem; border-radius: 999px;
  background: #fff; border: 1px solid #e2e8f0; font-size: .8rem; color: #334155;}
.aa-chip small {color: #94a3b8;}
.aa-chip.on {border-color: var(--c); box-shadow: 0 0 0 3px color-mix(in srgb, var(--c) 18%, transparent); color: #0f172a;}
.aa-chip.done {opacity: .55;}
.aa-av {width: 44px; height: 44px; border-radius: 50%; flex: none; box-shadow: 0 1px 3px rgba(15, 23, 42, .15);}
.aa-chip .aa-av {width: 28px; height: 28px; box-shadow: none;}
.aa-typing .aa-av {width: 32px; height: 32px;}
.aa-scn {display: flex; gap: .7rem; align-items: flex-start;}
.aa-scn .aa-av {width: 40px; height: 40px;}
.aa-scn b {font-size: .98rem;} .aa-scn p {margin: .2rem 0 0 0; color: #334155; font-size: .9rem; line-height: 1.45;}
.aa-scn small {display: block; margin-top: .35rem; color: #94a3b8; font-size: .72rem;}
.aa-dot {width: 7px; height: 7px; border-radius: 50%; background: var(--c); animation: aa-pulse 1s infinite;}
.aa-phase {display: flex; align-items: center; gap: .7rem; margin: 1.3rem 0 .7rem 0; color: #94a3b8; font-size: .72rem;
  text-transform: uppercase; letter-spacing: .12em; font-weight: 600;}
.aa-phase:before, .aa-phase:after {content: ""; flex: 1; height: 1px; background: #e2e8f0;}
.aa-msg {display: flex; gap: .65rem; margin: 0 0 .75rem 0; animation: aa-in .25s ease-out;}
.aa-msg.me {flex-direction: row-reverse;}
.aa-body {min-width: 0; max-width: calc(100% - 56px);}
.aa-head {font-size: .8rem; color: #64748b; margin-bottom: .2rem; display: flex; flex-wrap: wrap; gap: .35rem; align-items: baseline;}
.aa-head b {color: var(--c); font-size: .88rem;}
.aa-kind {font-size: .66rem; text-transform: uppercase; letter-spacing: .08em; color: #94a3b8;}
.aa-bubble {background: #fff; border: 1px solid #e2e8f0; border-radius: 4px 14px 14px 14px; padding: .65rem .85rem;
  font-size: .93rem; line-height: 1.5; color: #0f172a; overflow-wrap: anywhere;}
.aa-msg.me .aa-bubble {background: #111827; color: #f8fafc; border-color: #111827; border-radius: 14px 4px 14px 14px;}
.aa-msg.small .aa-bubble {background: #f8fafc; font-size: .87rem; padding: .45rem .75rem;}
.aa-at {display: inline-block; padding: 0 .4rem; border-radius: 6px; font-weight: 600; font-size: .85em;
  background: color-mix(in srgb, var(--t) 13%, #fff); color: var(--t);}
.aa-tags {display: flex; flex-wrap: wrap; gap: .3rem; margin-top: .45rem;}
.aa-tag {font-size: .7rem; padding: .1rem .5rem; border-radius: 6px; background: #f1f5f9; color: #475569;
  font-family: ui-monospace, monospace;}
.aa-note {margin-top: .4rem; font-size: .82rem; color: #64748b; font-style: italic;}
.aa-quote {margin-top: .45rem; padding: .4rem .7rem; border-left: 3px solid #cbd5e1; color: #475569; font-size: .88rem;}
.aa-bubble ul {margin: .4rem 0 0 1.1rem; padding: 0;} .aa-bubble li {margin: .15rem 0; font-size: .87rem;}
.aa-bubble code {background: #f1f5f9; padding: 0 .3rem; border-radius: 4px; font-size: .82em;}
.aa-bar {display: flex; height: 10px; border-radius: 5px; overflow: hidden; margin: .6rem 0 .3rem 0;}
.aa-bar span {display: block; height: 100%;}
.aa-legend {display: flex; flex-wrap: wrap; gap: .2rem .7rem; font-size: .72rem; color: #64748b;}
.aa-legend i {display: inline-block; width: 8px; height: 8px; border-radius: 2px; margin-right: .25rem;}
.aa-pill {display: inline-block; padding: .05rem .55rem; border-radius: 999px; color: #fff; font-size: .7rem; font-weight: 700;
  letter-spacing: .04em; background: var(--s);}
.aa-bubble details {margin-top: .5rem; border-top: 1px dashed #e2e8f0; padding-top: .4rem;}
.aa-bubble summary {cursor: pointer; font-size: .78rem; color: #6366f1; font-weight: 600;}
.aa-bubble pre {white-space: pre-wrap; font-size: .78rem; line-height: 1.45; color: #334155; background: #f8fafc;
  border-radius: 8px; padding: .6rem; margin: .4rem 0 0 0; font-family: ui-monospace, monospace; max-height: 340px; overflow: auto;}
.aa-tally {border-collapse: collapse; margin-top: .45rem; font-size: .85rem;} .aa-tally td {padding: .12rem .9rem .12rem 0; border: 0;}
.aa-typing {display: flex; gap: .65rem; align-items: center; color: #64748b; font-size: .85rem; margin: .2rem 0 1rem 0;}
.aa-typing .dots span {display: inline-block; width: 6px; height: 6px; margin-right: 3px; border-radius: 50%; background: #94a3b8;
  animation: aa-bounce 1s infinite;} .aa-typing .dots span:nth-child(2) {animation-delay: .15s;} .aa-typing .dots span:nth-child(3) {animation-delay: .3s;}
.aa-cards {display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); gap: .6rem; margin: .4rem 0 1rem 0;}
.aa-card {background: #fff; border: 1px solid #e2e8f0; border-radius: 12px; padding: .6rem .8rem;}
.aa-card small {color: #64748b; font-size: .72rem; text-transform: uppercase; letter-spacing: .06em;}
.aa-card div {font-size: 1.15rem; font-weight: 700; margin-top: .15rem;}
.aa-aside {text-align: center; color: #94a3b8; font-size: .74rem; margin: .1rem 1.5rem .8rem 1.5rem;}
.aa-rows {margin-top: .55rem; display: flex; flex-direction: column; gap: .35rem;}
.aa-row {display: flex; align-items: center; gap: .55rem; padding: .35rem .5rem; background: #f8fafc; border-radius: 10px; flex-wrap: wrap;}
.aa-row .aa-av {width: 30px; height: 30px; box-shadow: none;}
.aa-rowmain {flex: 1 1 110px; min-width: 0; line-height: 1.2;} .aa-rowmain b {font-size: .88rem;}
.aa-rowmain small {display: block; color: #94a3b8; font-size: .66rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;}
.aa-rownum {font-weight: 700; font-size: .86rem; text-align: right; line-height: 1.15;} .aa-rownum small {display: block; font-weight: 400; color: #94a3b8; font-size: .62rem;}
.aa-fit {font-size: .66rem; font-weight: 700; color: var(--s); border: 1px solid var(--s); border-radius: 999px; padding: .05rem .45rem; white-space: nowrap;}
.st-key-chat {background: #fff; border-radius: 18px; border: 1px solid #e2e8f0;}
div[data-testid="stLayoutWrapper"]:has(> .st-key-chat) {flex: 0 0 calc(100dvh - 378px) !important; height: calc(100dvh - 378px) !important; min-height: 260px;}
.st-key-chips {overflow-x: auto; flex-wrap: nowrap !important; padding-bottom: .2rem; scrollbar-width: none;}
.st-key-chips > div {flex: none !important; width: auto !important;}
.st-key-chips button p {white-space: nowrap;}
.aa-roster {flex-wrap: nowrap; overflow-x: auto; margin: .2rem 0 .5rem 0; scrollbar-width: none;} .aa-chip {flex: none;}
.aa-hero.slim {display: flex; align-items: baseline; gap: .6rem;} .aa-hero.slim span {color: #94a3b8; font-size: .78rem;}
.st-key-chat .aa-bubble {background: #f6f7fb; border-color: #eef0f6;}
.st-key-chat .aa-msg.me .aa-bubble {background: #111827; border-color: #111827;}
.st-key-chips button {border-radius: 999px; font-size: .8rem; padding: .15rem .8rem; min-height: 0;}
.aa-hero.slim h1 {font-size: 1.2rem;} .block-container {padding-top: 3.2rem; padding-bottom: 1rem;}
@keyframes aa-bounce {0%, 60%, 100% {transform: translateY(0);} 30% {transform: translateY(-4px);}}
@keyframes aa-pulse {0%, 100% {opacity: 1;} 50% {opacity: .3;}}
@keyframes aa-in {from {opacity: 0; transform: translateY(6px);} to {opacity: 1; transform: none;}}
@media (max-width: 640px) {.block-container {padding-left: .8rem; padding-right: .8rem;} .aa-chip small {display: none;}}
</style>
"""


def _fmt(text: str) -> str:
    """Escape, then allow **bold**, `code` and line breaks only."""
    t = html.escape(str(text or ""))
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    return t.replace("\n", "<br>")


def _initials(name: str) -> str:
    return html.escape(name[:2].upper() if " " not in name else "".join(w[0] for w in name.split()[:2]).upper())


def avatar(key: str) -> str:
    look = key if key in faces.LOOKS else "panel"
    return f'<img class="aa-av" src="{faces.data_uri(look)}" alt="">'


def weights_bar(weights: Dict[str, float]) -> str:
    segs, legend = [], []
    for key, w in weights.items():
        label, colour = F.ASSET_SHORT.get(key, (key, "#94a3b8"))
        segs.append(f'<span style="width:{w * 100:.2f}%;background:{colour}" title="{html.escape(label)} {w:.1%}"></span>')
        legend.append(f'<span><i style="background:{colour}"></i>{html.escape(label)} {w:.0%}</span>')
    return f'<div class="aa-bar">{"".join(segs)}</div><div class="aa-legend">{"".join(legend)}</div>'


def phase(title: str) -> str:
    return f'<div class="aa-phase">{html.escape(title)}</div>'


FIT_CHIP = {"APPROVE": ("fits, meets target", "#059669"), "ESCALATE": ("fits, short of target", "#d97706"),
            "REJECT": ("breaks a limit", "#dc2626")}


def desk_rows(rows: List[Dict[str, Any]]) -> str:
    out = []
    for r in rows:
        label, colour = FIT_CHIP.get(r.get("fit"), (str(r.get("fit")), "#64748b"))
        p = F.who(r["key"])
        out.append(f'<div class="aa-row">{avatar(r["key"])}<div class="aa-rowmain"><b>{html.escape(r["name"])}</b>'
                   f'<small>{html.escape(p["role"])}</small></div><div class="aa-rownum">{r["ret"]:.2%}<small>return</small></div>'
                   f'<div class="aa-rownum">{r["risk"]:.2%}<small>risk</small></div>'
                   f'<span class="aa-fit" style="--s:{colour}">{html.escape(label)}</span></div>')
    return f'<div class="aa-rows">{"".join(out)}</div>'


def message(m: Dict[str, Any]) -> str:
    if m.get("kind") == "aside":
        return f'<div class="aa-aside">{_fmt(m.get("text", ""))}</div>'
    s, t = F.who(m["sender"]), F.who(m["to"])
    me = m["sender"] == "committee"
    small = m["kind"] in ("review", "vote")
    parts: List[str] = []
    quiet = m["to"] in ("team",) or m["sender"] in ("client", "committee") or m.get("plain")
    mention = "" if quiet else f'<span class="aa-at" style="--t:{t["colour"]}">@{html.escape(t["name"])}</span> '
    parts.append(_fmt(m.get("opening", "")) + mention + _fmt(m.get("text", "")))
    if m.get("rows"):
        parts.append(desk_rows(m["rows"]))
    if m.get("quote"):
        parts.append(f'<div class="aa-quote">{_fmt(m["quote"])}</div>')
    if m.get("bullets"):
        parts.append("<ul>" + "".join(f"<li>{_fmt(b)}</li>" for b in m["bullets"]) + "</ul>")
    if m.get("table"):
        parts.append('<table class="aa-tally">' + "".join(
            f"<tr><td>{i}.</td><td><b>{html.escape(str(row[0]))}</b></td>"
            + "".join(f"<td>{html.escape(str(c))}</td>" for c in row[1:]) + "</tr>"
            for i, row in enumerate(m["table"], 1)) + "</table>")
    if m.get("weights"):
        parts.append(weights_bar(m["weights"]))
    if m.get("note"):
        parts.append(f'<div class="aa-note">{_fmt(m["note"])}</div>')
    if m.get("chips"):
        parts.append('<div class="aa-tags">' + "".join(f'<span class="aa-tag">{html.escape(str(c))}</span>' for c in m["chips"]) + "</div>")
    if m.get("detail"):
        parts.append(f'<details><summary>{html.escape(m.get("detail_label", "Details"))}</summary><pre>{html.escape(m["detail"])}</pre></details>')
    if m.get("tools"):
        body = "\n\n".join(f'› {t_["call"]}\n  {t_["result"]}' for t_ in m["tools"])
        parts.append(f'<details><summary>Show the working ({len(m["tools"])} tool call{"s" if len(m["tools"]) > 1 else ""})</summary><pre>{html.escape(body)}</pre></details>')
    pill = ""
    flag = m.get("status") or m.get("verdict")
    if flag:
        pill = f'<span class="aa-pill" style="--s:{STATUS_COLOUR.get(flag, "#64748b")}">{html.escape(PILL.get(flag, str(flag)))}</span>'
    return (f'<div class="aa-msg{" me" if me else ""}{" small" if small else ""}">{avatar(m["sender"])}'
            f'<div class="aa-body"><div class="aa-head" style="--c:{s["colour"]}"><b>{html.escape(s["name"])}</b>'
            f'<span>{html.escape(s["role"])}</span>{pill}</div>'
            f'<div class="aa-bubble">{"".join(parts)}</div></div></div>')


def result_cards(cards: List[tuple]) -> str:
    """cards = [(label, value, colour or None)]"""
    cells = "".join(
        f'<div class="aa-card"><small>{html.escape(str(label))}</small>'
        f'<div style="color:{colour or "#0f172a"}">{html.escape(str(value))}</div></div>' for label, value, colour in cards)
    return f'<div class="aa-cards">{cells}</div>'


def scenario(sc: Dict[str, str]) -> str:
    return (f'<div class="aa-scn">{avatar("client")}<div><b>{html.escape(sc["icon"])} {html.escape(sc["title"])}</b>'
            f'<p>“{html.escape(sc["ask"])}”</p><small>{html.escape(sc["setting"])}</small></div></div>')


def typing(key: str) -> str:
    p = F.who(key)
    verb = F.WORKING.get(key, "is working")
    return (f'<div class="aa-typing">{avatar(key)}<span><b style="color:{p["colour"]}">{html.escape(p["name"])}</b> {verb}</span>'
            f'<span class="dots"><span></span><span></span><span></span></span></div>')


def roster(active: Optional[str] = None, spoken: Optional[set] = None) -> str:
    chips = []
    for key in F.ROSTER_ORDER:
        p = F.who(key)
        cls = "on" if key == active else ("done" if spoken and key in spoken and active else "")
        dot = '<span class="aa-dot"></span>' if key == active else ""
        chips.append(f'<div class="aa-chip {cls}" style="--c:{p["colour"]}">{avatar(key)}<span>{html.escape(p["name"])} '
                     f'<small>{html.escape(p["role"])}</small></span>{dot}</div>')
    return f'<div class="aa-roster">{"".join(chips)}</div>'
