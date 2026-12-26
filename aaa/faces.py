"""Small cartoon faces for the team, drawn as SVG in code (original artwork, no external images)."""
from __future__ import annotations

import base64
from functools import lru_cache

# key -> look
LOOKS = {
    "client":     dict(bg="#e2e8f0", skin="#f1c9a5", hair="#cbd5e1", style="side", extra="glasses"),
    "supervisor": dict(bg="#e0e7ff", skin="#e8b48c", hair="#4f46e5", style="scarf"),
    "macro":      dict(bg="#cffafe", skin="#d9a47a", hair="#1f2937", style="short", extra="glasses"),
    "forecasts":  dict(bg="#ccfbf1", skin="#f3d2b3", hair="#7c2d12", style="bun"),
    "covariance": dict(bg="#ede9fe", skin="#c68e63", hair="#111827", style="curly", extra="headset"),
    "panel":      dict(bg="#fef3c7", skin="#eab890", hair="#b45309", style="cap"),
    "cro":        dict(bg="#fee2e2", skin="#e2ab84", hair="#b91c1c", style="scarf", extra="glasses"),
    "cio":        dict(bg="#d1fae5", skin="#d7a07a", hair="#374151", style="side", extra="beard"),
    "committee":  dict(bg="#111827", skin="#f1c9a5", hair="#f59e0b", style="short"),
    "system":     dict(bg="#e2e8f0", skin="#cbd5e1", hair="#64748b", style="bot"),
    "c:policy_target":           dict(bg="#ffedd5", skin="#f3d2b3", hair="#b45309", style="bob"),
    "c:inverse_volatility":      dict(bg="#ffe4e6", skin="#c68e63", hair="#c2410c", style="short"),
    "c:minimum_variance":        dict(bg="#fef9c3", skin="#e8b48c", hair="#a16207", style="bun", extra="glasses"),
    "c:risk_parity":             dict(bg="#fce7f3", skin="#eab890", hair="#be185d", style="scarf"),
    "c:max_sharpe":              dict(bg="#f3e8ff", skin="#d9a47a", hair="#9333ea", style="curly"),
    "c:adversarial_diversifier": dict(bg="#e2e8f0", skin="#f1c9a5", hair="#475569", style="cap", extra="glasses"),
}


def _hair(style: str, c: str) -> tuple[str, str]:
    """Returns (behind the head, in front of the head)."""
    if style == "scarf":
        return (f'<path d="M9 40a23 25 0 0 1 46 0v10a23 14 0 0 1-46 0z" fill="{c}"/>',
                f'<path d="M14 31a18 17 0 0 1 36 0a18 9 0 0 0-36 0z" fill="{c}"/>')
    if style == "bob":
        return (f'<path d="M11 36a21 21 0 0 1 42 0v13h-42z" fill="{c}"/>',
                f'<path d="M15 31a17 16 0 0 1 34 0q-9-9-20-6q-9 2-14 6z" fill="{c}"/>')
    if style == "bun":
        return (f'<circle cx="32" cy="11" r="7" fill="{c}"/>',
                f'<path d="M15 32a17 17 0 0 1 34 0q-8-8-17-8t-17 8z" fill="{c}"/>')
    if style == "curly":
        dots = "".join(f'<circle cx="{x}" cy="{y}" r="6.5" fill="{c}"/>' for x, y in
                       [(17, 27), (22, 19), (30, 15), (39, 17), (46, 23), (48, 31), (15, 34)])
        return dots, ""
    if style == "cap":
        return ("", f'<path d="M14 29a18 17 0 0 1 36 0z" fill="{c}"/><path d="M12 29h34q9 0 12 5h-46z" fill="{c}"/>')
    if style == "side":
        return ("", f'<path d="M15 31a17 17 0 0 1 34 0q-4-7-13-8q-10 6-21 8z" fill="{c}"/>')
    if style == "bot":
        return (f'<rect x="30.5" y="6" width="3" height="10" fill="{c}"/><circle cx="32" cy="6" r="3.5" fill="{c}"/>', "")
    return ("", f'<path d="M15 30a17 17 0 0 1 34 0q-8-6-17-6t-17 6z" fill="{c}"/>')        # short


@lru_cache(maxsize=None)
def svg(key: str) -> str:
    look = LOOKS.get(key) or LOOKS["panel"]
    behind, front = _hair(look["style"], look["hair"])
    extra = look.get("extra")
    bits = [f'<circle cx="32" cy="32" r="32" fill="{look["bg"]}"/>', behind]
    if look["style"] == "bot":
        bits.append(f'<rect x="14" y="18" width="36" height="32" rx="11" fill="{look["skin"]}"/>')
    else:
        bits.append(f'<ellipse cx="32" cy="37" rx="16.5" ry="16" fill="{look["skin"]}"/>')
    bits.append(front)
    bits.append('<ellipse cx="25" cy="38" rx="2.6" ry="3.3" fill="#1f2937"/><ellipse cx="39" cy="38" rx="2.6" ry="3.3" fill="#1f2937"/>'
                '<circle cx="26" cy="36.8" r="1" fill="#fff"/><circle cx="40" cy="36.8" r="1" fill="#fff"/>')
    if look["style"] != "bot":
        bits.append('<ellipse cx="20.5" cy="43.5" rx="3.2" ry="2" fill="#fb7185" opacity=".45"/>'
                    '<ellipse cx="43.5" cy="43.5" rx="3.2" ry="2" fill="#fb7185" opacity=".45"/>')
    if extra == "beard":
        bits.append(f'<path d="M17 42q15 17 30 0q-2 12-15 12t-15-12z" fill="{look["hair"]}"/>')
    bits.append('<path d="M27.5 45.5q4.5 4 9 0" stroke="#1f2937" stroke-width="1.8" fill="none" stroke-linecap="round"/>')
    if extra == "glasses":
        bits.append('<g fill="none" stroke="#1f2937" stroke-width="1.6"><circle cx="25" cy="38" r="5.6"/><circle cx="39" cy="38" r="5.6"/>'
                    '<path d="M30.6 38h2.8"/></g>')
    if extra == "headset":
        bits.append('<path d="M14 38a18 18 0 0 1 36 0" fill="none" stroke="#1f2937" stroke-width="2.4"/>'
                    '<rect x="11" y="35" width="6" height="10" rx="3" fill="#1f2937"/><rect x="47" y="35" width="6" height="10" rx="3" fill="#1f2937"/>')
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">{"".join(bits)}</svg>'


@lru_cache(maxsize=None)
def data_uri(key: str) -> str:
    return "data:image/svg+xml;base64," + base64.b64encode(svg(key).encode()).decode()
