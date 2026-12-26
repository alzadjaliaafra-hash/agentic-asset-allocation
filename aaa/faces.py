"""Illustrated faces for the team, drawn as SVG in code (original artwork, no external images).

Each face blinks on its own rhythm. `data_uri(key, talking=True)` gives the same face with a moving
mouth, used while that person is writing.
"""
from __future__ import annotations

import base64
from functools import lru_cache

INK = "#2b2330"

# key -> look.  hair styles: short, side, bun, bob, long, curly, scarf, bot
LOOKS = {
    "client":     dict(bg="#dfe6ee", skin="#f2cfae", hair="#b8bfc9", style="side", iris="#5b7a99", top="#44546a", extra=("glasses",)),
    "supervisor": dict(bg="#d9efe6", skin="#eebf99", hair="#0f5c4a", style="scarf", iris="#6b4423", top="#1d3b34", fem=True, mouth="open"),
    "macro":      dict(bg="#cdeef2", skin="#d9a47a", hair="#22252e", style="short", iris="#3b2a1a", top="#27506b", extra=("glasses",)),
    "forecasts":  dict(bg="#d4f3e8", skin="#f6d7bb", hair="#7a3418", style="bun", iris="#3f7d5c", top="#c2410c", fem=True, extra=("earrings",)),
    "covariance": dict(bg="#e6e0fa", skin="#b9805a", hair="#17141c", style="curly", iris="#2a1b12", top="#5b3fa8", extra=("headset",)),
    "panel":      dict(bg="#fbe9c4", skin="#eab890", hair="#8a4b14", style="long", iris="#7a4a1c", top="#a3531a", fem=True, mouth="open"),
    "cro":        dict(bg="#f9dcdc", skin="#e5b08a", hair="#9f2436", style="scarf", iris="#3b2a1a", top="#5c1a24", fem=True, extra=("glasses",)),
    "cio":        dict(bg="#d6f0e0", skin="#d7a07a", hair="#3a3f4a", style="side", iris="#3b2a1a", top="#1f3d33", extra=("beard",), brow="firm"),
    "committee":  dict(bg="#cfe3da", skin="#f2cfae", hair="#c98a1a", style="short", iris="#2f6f8f", top="#0f5c4a", mouth="open"),
    "system":     dict(bg="#e2e8f0", skin="#cbd5e1", hair="#64748b", style="bot", iris="#334155", top="#64748b"),
    "c:policy_target":           dict(bg="#ffe9d2", skin="#f6d7bb", hair="#a3531a", style="bob", iris="#4b6b2f", top="#8a4b14", fem=True),
    "c:inverse_volatility":      dict(bg="#ffe1e4", skin="#b9805a", hair="#26191a", style="short", iris="#2a1b12", top="#a83a1f", mouth="open"),
    "c:minimum_variance":        dict(bg="#fbf3c0", skin="#eebf99", hair="#6b4a12", style="bun", iris="#3b2a1a", top="#806414", fem=True, extra=("glasses",)),
    "c:risk_parity":             dict(bg="#fbe0ee", skin="#eab890", hair="#a81d5c", style="scarf", iris="#3b2a1a", top="#6d1740", fem=True, mouth="open"),
    "c:max_sharpe":              dict(bg="#eedffd", skin="#d9a47a", hair="#2a1b3a", style="curly", iris="#3b2a1a", top="#6d2fb3"),
    "c:adversarial_diversifier": dict(bg="#dde3ea", skin="#f2cfae", hair="#4a5563", style="side", iris="#5b7a99", top="#374151", extra=("glasses", "beard"), brow="firm"),
}


def _shade(colour: str, k: float) -> str:
    """Darken (k < 1) or lighten (k > 1) a hex colour."""
    r, g, b = (int(colour[i:i + 2], 16) for i in (1, 3, 5))
    f = (lambda v: int(v * k)) if k <= 1 else (lambda v: int(v + (255 - v) * (k - 1)))
    return "#%02x%02x%02x" % tuple(max(0, min(255, f(v))) for v in (r, g, b))


def _hair(style: str, c: str) -> tuple[str, str]:
    """Returns (behind the head, in front of the head)."""
    lite = _shade(c, 1.28)
    if style == "scarf":
        behind = f'<path d="M21 52q-2-36 27-36q29 0 27 36q0 24-9 40h-36q-9-16-9-40z" fill="{c}"/>'
        front = (f'<path d="M27 47q0-23 21-23q21 0 21 23q-9-9-21-9q-12 0-21 9z" fill="{c}"/>'
                 f'<path d="M27 49q1 15 11 21q10 6 20 0q10-6 11-21l2 9q-1 20-23 22q-22-2-23-22z" fill="{c}"/>'
                 f'<path d="M30 42q8-8 18-8q10 0 18 8" fill="none" stroke="{lite}" stroke-width="1.6" stroke-linecap="round"/>')
        return behind, front
    if style == "bob":
        behind = f'<path d="M23 50q-3-33 25-33q28 0 25 33v17q-5 6-11 2h-28q-6 4-11-2z" fill="{c}"/>'
        front = (f'<path d="M27 48q-1-25 21-25q22 0 21 25q-4-9-10-12q-12 4-24 0q-5 4-8 12z" fill="{c}"/>'
                 f'<path d="M36 28q8-4 18-1" fill="none" stroke="{lite}" stroke-width="1.8" stroke-linecap="round"/>')
        return behind, front
    if style == "long":
        behind = f'<path d="M22 52q-4-36 26-36q30 0 26 36q2 22 6 34h-22v-20h-20v20h-22q4-12 6-34z" fill="{c}"/>'
        front = (f'<path d="M27 49q-2-26 21-26q23 0 21 26q-3-11-10-15q-6 8-22 8q-7 1-10 7z" fill="{c}"/>'
                 f'<path d="M35 29q9-5 20-1" fill="none" stroke="{lite}" stroke-width="1.8" stroke-linecap="round"/>')
        return behind, front
    if style == "bun":
        behind = f'<circle cx="48" cy="15" r="9" fill="{c}"/><circle cx="45" cy="12" r="2.6" fill="{lite}" opacity=".7"/>'
        front = (f'<path d="M27 48q-2-25 21-25q23 0 21 25q-5-12-21-13q-16 1-21 13z" fill="{c}"/>'
                 f'<path d="M48 23v12" stroke="{_shade(c, .75)}" stroke-width="1.2"/>')
        return behind, front
    if style == "curly":
        spots = [(29, 40), (30, 31), (36, 24), (45, 20), (54, 21), (62, 26), (67, 34), (68, 43), (40, 30), (52, 28), (60, 34)]
        front = "".join(f'<circle cx="{x}" cy="{y}" r="7.2" fill="{c}"/>' for x, y in spots)
        front += "".join(f'<circle cx="{x - 2}" cy="{y - 2}" r="1.6" fill="{lite}" opacity=".6"/>' for x, y in spots[2:7])
        return "", front
    if style == "side":
        front = (f'<path d="M27 49q-3-28 21-28q24 0 21 28q-2-9-6-13q-12-1-20-9q-7 10-16 22z" fill="{c}"/>'
                 f'<path d="M44 25q10-3 19 5" fill="none" stroke="{lite}" stroke-width="1.8" stroke-linecap="round"/>')
        return "", front
    if style == "bot":
        return f'<rect x="46" y="10" width="4" height="12" fill="{c}"/><circle cx="48" cy="9" r="4.5" fill="{c}"/>', ""
    front = (f'<path d="M27 48q-3-27 21-27q24 0 21 27q-3-9-8-13q-13 4-26 0q-5 4-8 13z" fill="{c}"/>'      # short
             f'<path d="M37 26q10-4 21 0" fill="none" stroke="{lite}" stroke-width="1.8" stroke-linecap="round"/>')
    return "", front


def _eye(cx: float, look: dict, blink: float, delay: float) -> str:
    iris, fem = look["iris"], look.get("fem")
    lash = f'<path d="M-5.6 -2.6q5.6-5 11.2 0" fill="none" stroke="{INK}" stroke-width="1.9" stroke-linecap="round"/>'
    if fem:
        side = 1 if cx > 48 else -1
        lash += f'<path d="M{5.2 * side} -2.8l{2.4 * side} -2.2" stroke="{INK}" stroke-width="1.5" stroke-linecap="round"/>'
    return (f'<g transform="translate({cx} 51)"><g>'
            f'<animateTransform attributeName="transform" type="scale" dur="{blink}s" begin="{delay}s" repeatCount="indefinite" '
            f'values="1 1;1 1;1 .08;1 1;1 1" keyTimes="0;.93;.955;.98;1"/>'
            f'<ellipse rx="4.9" ry="5.7" fill="#fff"/><circle cy=".5" r="3.9" fill="{iris}"/><circle cy=".7" r="2" fill="{INK}"/>'
            f'<circle cx="1.5" cy="-1.5" r="1.35" fill="#fff"/><circle cx="-1.5" cy="2" r=".7" fill="#fff" opacity=".8"/>'
            f'</g>{lash}</g>')


def _mouth(look: dict, talking: bool) -> str:
    lip = "#b4505a" if look.get("fem") else "#8a4040"
    if talking:
        return ('<ellipse cx="48" cy="64.5" rx="3.6" ry="1" fill="#7a2331">'
                '<animate attributeName="ry" dur=".85s" repeatCount="indefinite" values="1;3.6;1.4;3.1;.9;2.4;1"/>'
                '<animate attributeName="rx" dur=".85s" repeatCount="indefinite" values="3.6;3;3.6;2.8;3.8;3.2;3.6"/></ellipse>')
    if look.get("mouth") == "open":
        return ('<path d="M42.5 62.5q5.5 7.5 11 0z" fill="#7a2331"/><path d="M45 65.4q3 1.8 6 0q-3 2.4-6 0z" fill="#f08a9a"/>'
                f'<path d="M42.5 62.5q5.5 1.6 11 0" fill="none" stroke="{lip}" stroke-width="1.4" stroke-linecap="round"/>')
    return f'<path d="M43 63q5 4.6 10 0" fill="none" stroke="{lip}" stroke-width="2" stroke-linecap="round"/>'


@lru_cache(maxsize=None)
def svg(key: str, talking: bool = False) -> str:
    look = LOOKS.get(key) or LOOKS["panel"]
    n = sorted(LOOKS).index(key) if key in LOOKS else 0
    blink, delay = 3.6 + (n % 5) * 0.55, (n % 7) * 0.4
    skin, hair, top = look["skin"], look["hair"], look["top"]
    shadow, extra = _shade(skin, .86), look.get("extra", ())
    uid = f"f{n}{'t' if talking else ''}"
    behind, front = _hair(look["style"], hair)
    bits = [f'<defs><radialGradient id="{uid}g" cx=".5" cy=".25" r=".9"><stop offset="0" stop-color="{_shade(look["bg"], 1.5)}"/>'
            f'<stop offset="1" stop-color="{look["bg"]}"/></radialGradient><clipPath id="{uid}c"><circle cx="48" cy="48" r="48"/></clipPath></defs>',
            f'<g clip-path="url(#{uid}c)"><rect width="96" height="96" fill="url(#{uid}g)"/>', behind]
    if look["style"] == "bot":
        bits.append(f'<rect x="24" y="24" width="48" height="44" rx="14" fill="{skin}"/><rect x="30" y="76" width="36" height="24" rx="8" fill="{top}"/>'
                    f'<circle cx="39" cy="46" r="5" fill="{look["iris"]}"/><circle cx="57" cy="46" r="5" fill="{look["iris"]}"/>'
                    f'<rect x="40" y="56" width="16" height="3.5" rx="1.75" fill="{look["iris"]}"/></g>')
        return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 96 96">{"".join(bits)}</svg>'
    # shoulders, collar, neck
    dark = _shade(top, .8)
    bits.append(f'<path d="M12 100q3-25 36-25q33 0 36 25z" fill="{top}"/>'
                f'<path d="M39 76l9 11l9-11l-4-3h-10z" fill="#fff"/><path d="M39 76l9 11l-4 3l-9-11z" fill="{dark}"/>'
                f'<path d="M57 76l-9 11l4 3l9-11z" fill="{dark}"/>'
                f'<path d="M42 62h12v11q-6 5-12 0z" fill="{shadow}"/>')
    if look["style"] != "scarf":
        bits.append(f'<ellipse cx="27.5" cy="52" rx="3.6" ry="5" fill="{skin}"/><ellipse cx="68.5" cy="52" rx="3.6" ry="5" fill="{skin}"/>')
        if "earrings" in extra:
            bits.append('<circle cx="27.5" cy="58.5" r="1.8" fill="#e0b85a"/><circle cx="68.5" cy="58.5" r="1.8" fill="#e0b85a"/>')
    # head
    bits.append(f'<path d="M28 45a20 21 0 0 1 40 0v7q0 12-9 18q-11 7-22 0q-9-6-9-18z" fill="{skin}"/>')
    if "beard" in extra:
        bits.append(f'<path d="M28.5 54q2 20 19.5 21q17.5-1 19.5-21q-6 6-9 5q-10-3-21 0q-3 1-9-5z" fill="{hair}"/>'
                    f'<path d="M41 61.5q7-3.5 14 0q-7 2.5-14 0z" fill="{skin}"/>')
    bits.append(front)
    bits.append('<ellipse cx="35" cy="59" rx="4.4" ry="2.6" fill="#f47c8c" opacity=".38"/>'
                '<ellipse cx="61" cy="59" rx="4.4" ry="2.6" fill="#f47c8c" opacity=".38"/>')
    brow = _shade(hair, .7) if look["style"] != "scarf" else "#4a3328"
    if look.get("brow") == "firm":
        bits.append(f'<path d="M33.5 42.5l10 1.5M62.5 42.5l-10 1.5" stroke="{brow}" stroke-width="2.4" stroke-linecap="round"/>')
    else:
        bits.append(f'<path d="M33.5 44q5-3 10-.5M62.5 44q-5-3-10-.5" fill="none" stroke="{brow}" stroke-width="1.9" stroke-linecap="round"/>')
    bits.append(_eye(39, look, blink, delay) + _eye(57, look, blink, delay))
    bits.append(f'<path d="M46.5 58q1.5 1.3 3 0" fill="none" stroke="{_shade(skin, .72)}" stroke-width="1.3" stroke-linecap="round"/>')
    bits.append(_mouth(look, talking))
    if "glasses" in extra:
        bits.append(f'<g fill="#fff" fill-opacity=".18" stroke="{INK}" stroke-width="1.7"><rect x="31.5" y="44.5" width="15" height="13" rx="5.5"/>'
                    '<rect x="49.5" y="44.5" width="15" height="13" rx="5.5"/></g>'
                    f'<path d="M46.5 50q1.5-1.2 3 0" fill="none" stroke="{INK}" stroke-width="1.7"/>')
    if "headset" in extra:
        bits.append(f'<path d="M26 50a22 24 0 0 1 44 0" fill="none" stroke="{INK}" stroke-width="3"/>'
                    f'<rect x="22" y="46" width="7.5" height="13" rx="3.7" fill="{INK}"/><rect x="66.5" y="46" width="7.5" height="13" rx="3.7" fill="{INK}"/>'
                    f'<path d="M26 58q2 11 14 10" fill="none" stroke="{INK}" stroke-width="1.8"/><circle cx="41" cy="68" r="2.2" fill="{INK}"/>')
    bits.append("</g>")
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 96 96">{"".join(bits)}</svg>'


@lru_cache(maxsize=None)
def data_uri(key: str, talking: bool = False) -> str:
    return "data:image/svg+xml;base64," + base64.b64encode(svg(key, talking).encode()).decode()
