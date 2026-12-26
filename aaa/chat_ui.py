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
.aa-av {width: 48px; height: 48px; border-radius: 50%; flex: none; box-shadow: 0 1px 3px rgba(15, 23, 42, .15);}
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
.aa-msg {display: flex; gap: .65rem; margin: 0 0 .75rem 0;}
.aa-msg.me {flex-direction: row-reverse;}
.aa-body {min-width: 0; max-width: calc(100% - 56px);}
.aa-head {font-size: .8rem; color: #64748b; margin-bottom: .2rem; display: flex; flex-wrap: wrap; gap: .35rem; align-items: baseline;}
.aa-head b {color: var(--c); font-size: .88rem;}
.aa-kind {font-size: .66rem; text-transform: uppercase; letter-spacing: .08em; color: #94a3b8;}
.aa-bubble {background: #fff; border: 1px solid #e2e8f0; border-radius: 4px 14px 14px 14px; padding: .65rem .85rem;
  font-size: .93rem; line-height: 1.5; color: #0f172a; overflow-wrap: anywhere;}
.aa-msg.me .aa-bubble {background: #eef2ff; color: #1e1b4b; border-color: #c7d2fe; border-radius: 14px 4px 14px 14px;}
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
.aa-bubble summary {cursor: pointer; font-size: .78rem; color: #0f5c4a; font-weight: 600;}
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
/* ---- committee-room theme: evergreen ink, brass accent, mist surfaces ---- */
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700&family=Instrument+Sans:wght@400;500;600;700&display=swap');
:root {--ink: #10231c; --pine: #0f5c4a; --pine-soft: #e3efe9; --brass: #b8892b; --mist: #f1f5f2; --line: #d9e3dd; --clay: #b3402e;}
.stApp, .stApp p, .stApp button, .aa-bubble {font-family: 'Instrument Sans', 'Source Sans', system-ui, sans-serif;}
.stApp {background: var(--mist); color: var(--ink);}
[data-testid="stHeader"] {background: transparent;}
[data-testid="stMain"] {overflow: hidden !important;}
[data-testid="stMainBlockContainer"] {height: 100%; box-sizing: border-box; padding: 3.4rem .85rem .85rem .85rem !important; max-width: 780px;}
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] {height: 100%; min-height: 0; display: flex; flex-direction: column; flex-wrap: nowrap; gap: .55rem;}
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > * {flex: 0 0 auto;}
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"]:has(style) {display: none;}
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > div:has(> .st-key-chat) {flex: 1 1 0 !important; height: auto !important; min-height: 0;}
.st-key-chat {height: 100% !important; overflow-y: auto; background: #fff; border: 1px solid var(--line); border-radius: 20px; box-shadow: 0 10px 30px -18px rgba(16, 35, 28, .35);}
[data-testid="stBottom"], [data-testid="manage-app-button"], [class*="viewerBadge"], footer {display: none !important;}

/* top bar */
.st-key-topbar {align-items: center; justify-content: space-between; flex-wrap: nowrap !important;}
.aa-brand {display: flex; align-items: center; gap: .55rem; min-width: 0;}
.aa-mark {width: 30px; height: 30px; border-radius: 9px; background: var(--pine); display: grid; place-items: center; flex: none;}
.aa-brand h1 {font-family: 'Bricolage Grotesque', sans-serif; font-size: 1.12rem; font-weight: 700; letter-spacing: -.01em; margin: 0; padding: 0; color: var(--ink); white-space: nowrap;}
.aa-mode {font-size: .68rem; font-weight: 600; color: var(--brass); border: 1px solid color-mix(in srgb, var(--brass) 45%, transparent); border-radius: 999px; padding: .05rem .45rem; white-space: nowrap;}
.st-key-topbar button {border-radius: 999px; border: 1px solid var(--line); background: #fff; color: var(--pine); font-weight: 600; font-size: .8rem; min-height: 0; padding: .3rem .8rem;}
.st-key-topbar button:hover {border-color: var(--pine); color: var(--pine);}

/* agenda: where the review is */
.aa-agenda {display: flex; align-items: flex-start; margin: .1rem .1rem 0 .1rem;}
.aa-step {flex: 1; position: relative; text-align: center; font-size: .68rem; font-weight: 600; color: #8a9a92;}
.aa-step i {display: block; width: 12px; height: 12px; border-radius: 50%; margin: 0 auto .28rem auto; background: #fff; border: 2px solid var(--line); position: relative; z-index: 1;}
.aa-step::before {content: ""; position: absolute; top: 5px; left: -50%; width: 100%; height: 2px; background: var(--line);}
.aa-step:first-child::before {display: none;}
.aa-step.done {color: var(--pine);} .aa-step.done i {background: var(--pine); border-color: var(--pine);} .aa-step.done::before, .aa-step.now::before {background: var(--pine);}
.aa-step.now {color: var(--ink);} .aa-step.now i {background: var(--brass); border-color: var(--brass); box-shadow: 0 0 0 4px color-mix(in srgb, var(--brass) 25%, transparent);}

/* who is in the room */
.aa-roster {display: flex; flex-wrap: nowrap; overflow-x: auto; gap: .35rem; margin: 0; padding: 2px; scrollbar-width: none;}
.aa-chip {flex: none; background: #fff; border-color: var(--line); padding: .2rem .6rem .2rem .22rem; font-size: .78rem;}
.aa-chip small {display: none;}

/* chat */
.st-key-chat .aa-bubble {background: var(--mist); border-color: #e6ede8; color: var(--ink);}
.st-key-chat .aa-msg.me .aa-bubble {background: var(--pine-soft); border-color: #c5dccf; color: var(--ink);}
.aa-bubble summary {color: var(--pine);}
.aa-row {background: #fff; border: 1px solid #e6ede8;}

/* action tray */
[class*="st-key-tray_"] {gap: .45rem !important;}
[class*="st-key-tray_"] button {width: 100%; justify-content: flex-start; text-align: left; border-radius: 14px; border: 1px solid var(--line); background: #fff; color: var(--ink); font-weight: 600; font-size: .84rem; line-height: 1.25; padding: .6rem .75rem; min-height: 3.1rem; box-shadow: 0 1px 0 rgba(16, 35, 28, .04); transition: border-color .12s, transform .08s, background .12s;}
[class*="st-key-tray_"] button p {font-size: .84rem; font-weight: 600;}
[class*="st-key-tray_"] button:hover {border-color: var(--pine); background: #fbfdfc; color: var(--ink);}
[class*="st-key-tray_"] button:active {transform: scale(.985); background: var(--pine-soft);}
[class*="st-key-tray_"] button:focus-visible {outline: 2px solid var(--brass); outline-offset: 2px;}
.st-key-tray_grid button p, .st-key-tray_grid button div {white-space: normal !important; overflow: visible !important; text-overflow: clip !important; text-align: left;}
.st-key-tray_grid button {font-size: .8rem; padding: .5rem .65rem;} .st-key-tray_grid button p {font-size: .8rem !important; line-height: 1.2;}
.st-key-tray_grid > div {flex: 1 1 calc(50% - .45rem) !important; min-width: calc(50% - .45rem); max-width: calc(50% - .225rem);}
.st-key-tray_row {flex-wrap: nowrap !important; overflow-x: auto; scrollbar-width: none; padding-bottom: 2px;}
.st-key-tray_row > div {flex: none !important; width: auto !important;}
.st-key-tray_row button {min-height: 0; padding: .45rem .8rem; border-radius: 999px; white-space: nowrap;} .st-key-tray_row button p {white-space: nowrap;}
.st-key-tray_decide > div {flex: 1 1 0 !important;}
.st-key-tray_decide button {justify-content: center; text-align: center; min-height: 3rem; font-size: .92rem;}
.st-key-approve button {background: var(--pine) !important; border-color: var(--pine) !important; color: #fff !important; box-shadow: 0 8px 18px -10px var(--pine);}
.st-key-approve button:hover {background: #0c4a3c !important;}
.st-key-reject button {color: var(--clay) !important; border-color: color-mix(in srgb, var(--clay) 45%, transparent) !important;}
.aa-traylabel {font-size: .74rem; font-weight: 600; color: #6b7c74; margin: 0 .2rem;}
@media (max-width: 380px) {.aa-mode {display: none;}}
/* conversation rhythm */
.aa-msg.fresh {animation: aa-in .45s cubic-bezier(.22, .8, .3, 1) both;}
.aa-msg.fresh .aa-bubble {transform-origin: top left; animation: aa-pop .45s cubic-bezier(.22, .8, .3, 1) both;}
.aa-extra.late {animation: aa-unfold .7s cubic-bezier(.22, .8, .3, 1) both;}
@keyframes aa-pop {from {transform: scale(.96);} to {transform: none;}}
@keyframes aa-unfold {from {opacity: 0; transform: translateY(-6px);} to {opacity: 1; transform: none;}}
.st-key-chat [data-testid="stElementContainer"], .st-key-chat [data-stale="true"] {opacity: 1 !important; transition: none !important;}
.aa-working {display: flex; align-items: center; justify-content: center; gap: .5rem; min-height: 3rem; border-radius: 14px; border: 1px dashed var(--line);
  color: #6b7c74; font-size: .8rem; font-weight: 600; animation: aa-in .4s ease both;}
.aa-working i {width: 7px; height: 7px; border-radius: 50%; background: var(--brass); animation: aa-pulse 1.4s ease-in-out infinite;}
.aa-msg.grouped {margin-top: -.45rem;} .aa-msg.grouped > .aa-av {visibility: hidden; height: 0;}
.aa-chip .aa-av {width: 32px; height: 32px;} .aa-row .aa-av {width: 36px; height: 36px;}
.aa-msg.grouped .aa-bubble {border-top-left-radius: 14px;}
.st-key-chat [data-testid="stElementContainer"]:has(.aa-msg.grouped) {margin-top: -.35rem;}
.aa-writing {display: inline-flex; align-items: center; gap: .55rem; padding: .55rem .8rem; color: #6b7c74;}
.aa-writing em {font-style: normal; font-size: .78rem;}
.aa-writing .dots {display: inline-flex; gap: 4px;}
.aa-writing .dots span {width: 7px; height: 7px; border-radius: 50%; background: var(--pine); opacity: .35; animation: aa-wave 1.2s ease-in-out infinite;}
.aa-writing .dots span:nth-child(2) {animation-delay: .18s;} .aa-writing .dots span:nth-child(3) {animation-delay: .36s;}
@keyframes aa-wave {0%, 70%, 100% {opacity: .3; transform: translateY(0);} 35% {opacity: 1; transform: translateY(-3px);}}
.st-key-chat {padding-bottom: .4rem;}
.aa-step i, .aa-step::before, .aa-chip {transition: background .4s, border-color .4s, box-shadow .4s, opacity .4s;}
@media (prefers-reduced-motion: reduce) {[class*="st-key-tray_"] button {transition: none;} .aa-writing .dots span, .aa-msg.fresh, .aa-msg.fresh .aa-bubble, .aa-extra.late, .aa-working, .aa-working i {animation: none;}}
.aa-roster {flex-wrap: nowrap; overflow-x: auto; margin: .2rem 0 .5rem 0; scrollbar-width: none;} .aa-chip {flex: none;}
.aa-hero.slim {display: flex; align-items: baseline; gap: .6rem;} .aa-hero.slim span {color: #94a3b8; font-size: .78rem;}
.st-key-chat .aa-bubble {background: #f6f7fb; border-color: #eef0f6;}
.st-key-chat .aa-msg.me .aa-bubble {background: #eef2ff; border-color: #c7d2fe;}
.aa-hero.slim h1 {font-size: 1.15rem; margin: 0;} .aa-hero.slim {margin: 0; padding: 0;}
@keyframes aa-bounce {0%, 60%, 100% {transform: translateY(0);} 30% {transform: translateY(-4px);}}
@keyframes aa-pulse {0%, 100% {opacity: 1;} 50% {opacity: .3;}}
@keyframes aa-in {from {opacity: 0; transform: translateY(8px);} to {opacity: 1; transform: none;}}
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


def avatar(key: str, talking: bool = False) -> str:
    look = key if key in faces.LOOKS else "panel"
    return f'<img class="aa-av" src="{faces.data_uri(look, talking)}" alt="">'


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


def has_extras(m: Dict[str, Any]) -> bool:
    return any(m.get(k) for k in ("rows", "quote", "bullets", "table", "weights", "note", "chips", "detail", "tools"))


def message(m: Dict[str, Any], grouped: bool = False, fresh: bool = False, late: bool = False) -> str:
    """`grouped`: the same person spoke just before, so the name and face are not repeated.
    `fresh`: the message has just arrived, so it eases in.
    `late`: the words were already on screen; only the attachments (tables, charts, notes) ease in."""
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
    cls = f'aa-msg{" me" if me else ""}{" small" if small else ""}{" grouped" if grouped else ""}{" fresh" if fresh else ""}'
    head = (f'<div class="aa-head" style="--c:{s["colour"]}"><b>{html.escape(s["name"])}</b>'
            f'<span>{html.escape(s["role"])}</span>{pill}</div>')
    if grouped:
        head = f'<div class="aa-head">{pill}</div>' if pill else ""
    return (f'<div class="{cls}">{avatar(m["sender"])}<div class="aa-body">{head}'
            f'<div class="aa-bubble">{parts[0]}'
            + (f'<div class="aa-extra{" late" if late else ""}">{"".join(parts[1:])}</div>' if len(parts) > 1 else "")
            + '</div></div></div>')


def result_cards(cards: List[tuple]) -> str:
    """cards = [(label, value, colour or None)]"""
    cells = "".join(
        f'<div class="aa-card"><small>{html.escape(str(label))}</small>'
        f'<div style="color:{colour or "#0f172a"}">{html.escape(str(value))}</div></div>' for label, value, colour in cards)
    return f'<div class="aa-cards">{cells}</div>'


def scenario(sc: Dict[str, str]) -> str:
    return (f'<div class="aa-scn">{avatar("client")}<div><b>{html.escape(sc["icon"])} {html.escape(sc["title"])}</b>'
            f'<p>“{html.escape(sc["ask"])}”</p><small>{html.escape(sc["setting"])}</small></div></div>')


def typing(key: str, grouped: bool = False) -> str:
    """The person is writing: their face, a bubble with moving dots, and what they are doing."""
    p = F.who(key)
    verb = F.WORKING.get(key, "is working")
    head = "" if grouped else (f'<div class="aa-head" style="--c:{p["colour"]}"><b>{html.escape(p["name"])}</b>'
                               f'<span>{html.escape(p["role"])}</span></div>')
    return (f'<div class="aa-msg fresh{" grouped" if grouped else ""}" aria-live="polite">{avatar(key, talking=True)}<div class="aa-body">{head}'
            f'<div class="aa-bubble aa-writing"><span class="dots"><span></span><span></span><span></span></span>'
            f'<em>{html.escape(verb.replace("is ", "").replace("are ", ""))}</em></div></div></div>')


STEPS = ["Brief", "Research", "Portfolios", "Risk", "Decision"]
STEP_OF = {"client": 0, "supervisor": 0, "macro": 1, "forecasts": 1, "covariance": 1, "panel": 2, "cro": 3, "cio": 4, "committee": 4}
MARK = ('<svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true"><rect x="2" y="10" width="3" height="6" rx="1" fill="#fff"/>'
        '<rect x="7.5" y="6" width="3" height="10" rx="1" fill="#fff"/><rect x="13" y="2" width="3" height="14" rx="1" fill="#e0b85a"/></svg>')


def brand(live: bool) -> str:
    mode = "" if live else '<span class="aa-mode">demo</span>'
    return f'<div class="aa-brand"><div class="aa-mark">{MARK}</div><h1>Investment team</h1>{mode}</div>'


def agenda(step: Optional[int] = None, finished: bool = False) -> str:
    """The five stages of a review. `step` is the stage in progress; None before a review starts."""
    out = []
    for i, name in enumerate(STEPS):
        cls = "" if step is None else ("done" if (i < step or finished) else ("now" if i == step else ""))
        out.append(f'<div class="aa-step {cls}"><i></i>{name}</div>')
    return f'<div class="aa-agenda" role="list" aria-label="Review progress">{"".join(out)}</div>'


def status(active: Optional[str] = None, spoken: Optional[set] = None, step: Optional[int] = None, finished: bool = False) -> str:
    return agenda(step, finished) + roster(active, spoken)


def roster(active: Optional[str] = None, spoken: Optional[set] = None) -> str:
    chips = []
    for key in F.ROSTER_ORDER:
        p = F.who(key)
        cls = "on" if key == active else ("done" if spoken and key in spoken and active else "")
        dot = '<span class="aa-dot"></span>' if key == active else ""
        chips.append(f'<div class="aa-chip {cls}" style="--c:{p["colour"]}">{avatar(key, talking=key == active)}<span>{html.escape(p["name"])} '
                     f'<small>{html.escape(p["role"])}</small></span>{dot}</div>')
    return f'<div class="aa-roster">{"".join(chips)}</div>'
