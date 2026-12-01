#!/usr/bin/env python3
"""Build assets/spinbot.svg and the kill-feed table in README.md.

    python3 scripts/generate.py

If GITHUB_TOKEN is set (the workflow sets it), the pinned repos are read from
GitHub. Otherwise the FALLBACK_PINNED list below is used. Standard library only.
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
import urllib.request
from html import escape
from pathlib import Path

USERNAME = "ZakME"
FALLBACK_PINNED = [
    {"name": "GDPredictiveInputModGeode", "lang": "C++"},
    {"name": "forza-painter-geometrize-gpu", "lang": "Go"},
    {"name": "Easy-Wheel-Replace", "lang": "C#"},
]

ROOT = Path(__file__).resolve().parent.parent
FRAMES_FILE = ROOT / "scripts" / "spinbot_frames.txt"
SVG_OUT = ROOT / "assets" / "spinbot.svg"
README = ROOT / "README.md"

# ---------------------------------------------------------------- look & feel
W, H = 900, 470
MONO = ("ui-monospace,'SFMono-Regular','JetBrains Mono','Cascadia Mono',Menlo,"
        "Consolas,'DejaVu Sans Mono','Liberation Mono',monospace")
CW = 0.6  # advance of one monospace character, in em

C = {
    "bg": "#0b0f14",
    "bg2": "#131a22",
    "frame": "#2a3440",
    "edge": "#e8edf2",
    "fill": "#4a5768",
    "ct": "#8cb8ff",
    "t": "#f0c75e",
    "hud": "#e9e3cc",
    "dim": "#7d8794",
    "money": "#8fd16a",
    "red": "#e5484d",
    "tracer": "#ffe08a",
    "feed_bg": "#000000",
}

# kill-feed icons, in the order the game shows them: weapon, no-scope, headshot.
# The files in assets/icons share one scale, so their relative sizes are the game's.
ICON_DIR = ROOT / "assets" / "icons"
FEED_ICONS = ("ssg08", "noscope", "headshot")
ICON_H = 17           # height of the tallest icon in the feed, in px
TABLE_ICON_H = 13     # height of the weapon icon in the README table

SPIN_FRAME_MS = None  # None = use the GIF's own timing
FIRST_KILL = 1.0      # seconds into the loop
KILL_GAP = 1.5
BANNER_AFTER = 1.1
BANNER_LEN = 3.2
END_PAD = 0.6

START_AMMO, RESERVE = 10, 90
START_MONEY, KILL_REWARD = 4750, 300


# ---------------------------------------------------------------- data
def pinned_repos() -> list[dict]:
    token = os.environ.get("GITHUB_TOKEN")
    if not token:
        return FALLBACK_PINNED
    query = """query($login:String!){user(login:$login){pinnedItems(first:6,types:REPOSITORY){
      nodes{... on Repository{name url description primaryLanguage{name}}}}}}"""
    req = urllib.request.Request(
        "https://api.github.com/graphql",
        data=json.dumps({"query": query, "variables": {"login": USERNAME}}).encode(),
        headers={"Authorization": f"bearer {token}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            data = json.load(r)
        nodes = data["data"]["user"]["pinnedItems"]["nodes"]
    except Exception as e:  # keep the profile working even if the API hiccups
        print(f"could not read pinned repos ({e}); using fallback list", file=sys.stderr)
        return FALLBACK_PINNED
    repos = [{"name": n["name"], "url": n["url"],
              "lang": (n.get("primaryLanguage") or {}).get("name") or "-"}
             for n in nodes if n]
    return repos or FALLBACK_PINNED


def load_frames() -> list[dict]:
    frames, cur = [], None
    for line in FRAMES_FILE.read_text(encoding="utf-8").split("\n"):
        if line.startswith("@frame"):
            cur = {"ms": int(line.split()[1]), "E": [], "F": []}
            frames.append(cur)
        elif line[:2] in ("E|", "F|") and cur is not None:
            cur[line[0]].append(line[2:])
    if not frames:
        sys.exit(f"no frames in {FRAMES_FILE}; run scripts/gif2ascii.py first")
    return frames


# ---------------------------------------------------------------- svg helpers
def pct(t: float, total: float) -> str:
    return f"{max(0.0, min(100.0, t / total * 100)):.3f}%"


def window(name: str, on: float, off: float, total: float, fade: float = 0.0,
           extra_in: str = "", extra_out: str = "") -> str:
    """Keyframes that show an element from `on` to `off` seconds into the loop."""
    a, b = on, on + fade if fade else on + 0.001
    c, d = (off - fade, off) if fade else (off - 0.001, off)
    rows = [f"0%{{opacity:0{extra_in}}}"]
    if a > 0:
        rows.append(f"{pct(a, total)}{{opacity:0{extra_in}}}")
    rows.append(f"{pct(b, total)}{{opacity:1{extra_out}}}")
    rows.append(f"{pct(c, total)}{{opacity:1{extra_out}}}")
    if d < total:
        rows.append(f"{pct(d, total)}{{opacity:0{extra_out}}}")
    rows.append(f"100%{{opacity:{1 if d >= total else 0}{extra_out}}}")
    return f"@keyframes {name}{{{''.join(rows)}}}"


def text(x: float, y: float, s: str, cls: str = "", size: float = 13, fill: str | None = None,
         anchor: str = "start", fit: bool = True, extra: str = "") -> str:
    attrs = [f'x="{x:.1f}"', f'y="{y:.1f}"', f'font-size="{size}"']
    if cls:
        attrs.append(f'class="{cls}"')
    if fill:
        attrs.append(f'fill="{fill}"')
    if anchor != "start":
        attrs.append(f'text-anchor="{anchor}"')
    if fit and s:
        attrs.append(f'textLength="{len(s) * size * CW:.1f}" lengthAdjust="spacingAndGlyphs"')
    return f'<text {" ".join(attrs)}{extra}>{escape(s)}</text>'


def short(name: str, limit: int = 30) -> str:
    return name if len(name) <= limit else name[:limit - 1] + "\u2026"


def load_icon(name: str) -> dict:
    """An icon from assets/icons: its size in the file's units and its <path>."""
    src = (ICON_DIR / f"{name}.svg").read_text(encoding="utf-8")
    w, h = (float(v) for v in re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', src).groups())
    return {"w": w, "h": h, "path": re.search(r"<path[^>]*/>", src).group(0)}


# ---------------------------------------------------------------- build
def build_svg(repos: list[dict]) -> str:
    frames = load_frames()
    n_frames = len(frames)
    frame_ms = SPIN_FRAME_MS or frames[0]["ms"]
    spin = n_frames * frame_ms / 1000

    kills = [FIRST_KILL + i * KILL_GAP for i in range(len(repos))]
    banner_on = kills[-1] + BANNER_AFTER
    banner_off = banner_on + BANNER_LEN
    total = banner_off + END_PAD

    css: list[str] = []
    body: list[str] = []

    # ---- character ------------------------------------------------------
    rows, cols = len(frames[0]["E"]), len(frames[0]["E"][0])
    art_size, art_lh = 12.5, 13.2
    art_w = cols * art_size * CW
    cx = 290
    art_x = cx - art_w / 2
    art_y = 96
    feet_y = art_y + rows * art_lh

    # ground: shadow + spin ring
    body.append(f'<ellipse cx="{cx:.1f}" cy="{feet_y - 6:.1f}" rx="{art_w * 0.55:.1f}" ry="9" fill="#000" opacity=".55"/>')
    ring = "~-._.-~'~-._.-~'~-._.-~"
    for i in range(4):
        r = ring[i * 2:] + ring[:i * 2]
        body.append(text(cx, feet_y + 4, r[:21], cls=f"ring rg{i}", size=11, fill=C["dim"], anchor="middle"))
    css.append("@keyframes rg{0%,24.99%{opacity:1}25%,100%{opacity:0}}")
    css.append(f".ring{{opacity:0;animation:rg {spin:.3f}s linear infinite}}")
    for i in range(4):
        css.append(f".rg{i}{{animation-delay:-{(4 - i) % 4 * spin / 4:.3f}s}}")

    # frames: each one is visible for 1/n of the spin
    css.append(f"@keyframes fr{{0%,{100 / n_frames - 0.01:.3f}%{{opacity:1}}"
               f"{100 / n_frames:.3f}%,100%{{opacity:0}}}}")
    css.append(f".f{{opacity:0;animation:fr {spin:.3f}s linear infinite}}")
    for i, fr in enumerate(frames):
        delay = ((n_frames - i) % n_frames) * frame_ms / 1000
        css.append(f".f{i}{{animation-delay:-{delay:.3f}s}}")
        g = [f'<g class="f f{i}">']
        for r in range(rows):
            y = art_y + (r + 1) * art_lh
            if fr["F"][r].strip():
                g.append(text(art_x, y, fr["F"][r], size=art_size, fill=C["fill"]))
            if fr["E"][r].strip():
                g.append(text(art_x, y, fr["E"][r], size=art_size, fill=C["edge"]))
        g.append("</g>")
        body.append("".join(g))
    # yaw readout in the cheat watermark follows the frames
    wm_len = len(f"{USERNAME.lower()}.cc │ brutality │ yaw ")
    yaw_parts = [f'<g class="f f{i}">' + text(22 + wm_len * 11 * CW, 31, f"{round(i * 360 / n_frames):03d}°", size=11,
                                              fill=C["hud"]) + "</g>" for i in range(n_frames)]

    # nametag
    body.append(text(cx, art_y - 6, USERNAME, size=12, fill=C["ct"], anchor="middle", extra=' font-weight="700"'))
    body.append(text(cx, art_y + 6, "▼", size=8, fill=C["ct"], anchor="middle", fit=False))

    # ---- shots ------------------------------------------------------------
    fs = 13
    feed_right, feed_top, feed_h = W - 18, 58, 27
    icons = {name: load_icon(name) for name in FEED_ICONS}
    icon_px = ICON_H / max(i["h"] for i in icons.values())      # px per icon-file unit
    symbols = [f'<symbol id="i-{name}" viewBox="0 0 {i["w"]:g} {i["h"]:g}">{i["path"]}</symbol>'
               for name, i in icons.items()]
    feed = []
    for k, repo in enumerate(repos):
        # attacker, weapon, no-scope, headshot, victim; the numbers are gaps in px
        row = [(USERNAME, C["ct"]), 12, "ssg08", 8, "noscope", 7, "headshot", 12, (short(repo["name"]), C["t"])]
        widths = [item if isinstance(item, int) else icons[item]["w"] * icon_px if isinstance(item, str)
                  else len(item[0]) * fs * CW for item in row]
        tw = sum(widths)
        x, y = feed_right - tw - 10, feed_top + k * feed_h
        parts = []
        for item, w in zip(row, widths):
            if isinstance(item, str):
                h = icons[item]["h"] * icon_px
                parts.append(f'<use href="#i-{item}" x="{x:.1f}" y="{y + (22 - h) / 2:.1f}" width="{w:.1f}" '
                             f'height="{h:.1f}" fill="{C["hud"]}"/>')
            elif isinstance(item, tuple):
                parts.append(f'<text x="{x:.1f}" y="{y + 15.5:.1f}" font-size="{fs}" fill="{item[1]}" '
                             f'textLength="{w:.1f}" lengthAdjust="spacingAndGlyphs">{escape(item[0])}</text>')
            x += w
        feed.append(("".join(parts), tw, feed_right - tw - 20, y))

    muzzle = (cx + 18, art_y + 118)
    for k, t in enumerate(kills):
        _, _, fx, fy = feed[k]
        css.append(window(f"tr{k}", t, t + 0.14, total))
        css.append(f".tr{k}{{opacity:0;animation:tr{k} {total:.3f}s linear infinite}}")
        body.append(f'<line class="tr{k}" x1="{muzzle[0]:.1f}" y1="{muzzle[1]:.1f}" x2="{fx:.1f}" '
                    f'y2="{fy + 11:.1f}" stroke="{C["tracer"]}" stroke-width="1.6" stroke-dasharray="10 6" stroke-linecap="round"/>')
        css.append(window(f"mz{k}", t, t + 0.1, total))
        css.append(f".mz{k}{{opacity:0;animation:mz{k} {total:.3f}s linear infinite}}")
        body.append(text(muzzle[0], muzzle[1] + 5, "*", cls=f"mz{k}", size=22, fill=C["tracer"], anchor="middle", fit=False))
        # "HEADSHOT" pop above the nametag
        css.append(window(f"hs{k}", t, t + 1.0, total, fade=0.15,
                          extra_in=";transform:translateY(6px)", extra_out=";transform:translateY(-4px)"))
        css.append(f".hs{k}{{opacity:0;animation:hs{k} {total:.3f}s ease-out infinite}}")
        body.append(f'<g class="hs{k}">' + text(cx, art_y - 24, "HEADSHOT", size=12, fill=C["red"], anchor="middle",
                                                extra=' font-weight="700" letter-spacing="2"') + "</g>")

    # ---- kill feed ------------------------------------------------------
    for k, ((parts, tw, x0, y), t) in enumerate(zip(feed, kills)):
        css.append(window(f"kf{k}", t, total - 0.25, total, fade=0.15,
                          extra_in=";transform:translateX(24px)", extra_out=";transform:translateX(0)"))
        css.append(f".kf{k}{{animation:kf{k} {total:.3f}s ease-out infinite}}")
        body.append(
            f'<g class="kf{k}">'
            f'<rect x="{x0:.1f}" y="{y:.1f}" width="{tw + 20:.1f}" height="22" rx="3" fill="{C["feed_bg"]}" '
            f'fill-opacity=".62" stroke="{C["red"]}" stroke-width="1.5"/>'
            + parts + "</g>"
        )

    # ---- HUD ------------------------------------------------------------
    hud: list[str] = []
    # cheat watermark, top left
    wm_w = (wm_len + 5 + 10) * 11 * CW + 16
    hud.append(f'<rect x="14" y="16" width="{wm_w:.1f}" height="22" rx="3" fill="#000" fill-opacity=".55"/>'
               f'<rect x="14" y="16" width="{wm_w:.1f}" height="2" fill="{C["ct"]}"/>')
    wm = f"{USERNAME.lower()}.cc │ 1taps.cfg │ yaw "
    hud.append(text(22, 31, wm, size=11, fill=C["hud"]))
    hud.extend(yaw_parts)
    hud.append(text(22 + (len(wm) + 5) * 11 * CW, 31, "│ 999 fps", size=11, fill=C["dim"]))
    menu = ["[x] anti aim    (rage)", "[x] silent aim", "[x] bone: head", "[x] bhop", "[x] resolver (LBY)"]
    for i, m in enumerate(menu):
        hud.append(text(22, 58 + i * 15, m, size=11, fill=C["dim"] if m.startswith("[ ]") else C["hud"]))

    # round timer, top centre
    timer_start = 102  # seconds left (1:42)
    whole = math.ceil(total)
    for s in range(whole):
        on, off = s, min(s + 1, total)
        name = f"tm{s}"
        css.append(window(name, on, off, total))
        css.append(f".{name}{{opacity:0;animation:{name} {total:.3f}s linear infinite}}")
        left = timer_start - s
        hud.append(text(W / 2, 32, f"{left // 60}:{left % 60:02d}", cls=name, size=15, fill=C["hud"],
                        anchor="middle", extra=' font-weight="700"'))
    # the CTs pick up the round when the banner drops
    for name, on, off, score in (("sc0", 0, banner_on, 15), ("sc1", banner_on, total, 16)):
        css.append(window(name, on, off, total))
        css.append(f".{name}{{opacity:0;animation:{name} {total:.3f}s linear infinite}}")
        hud.append(text(W / 2 - 40, 32, f"CT {score}", cls=name, size=13, fill=C["ct"], anchor="end",
                        extra=' font-weight="700"'))
    hud.append(text(W / 2 + 40, 32, "12 T", size=13, fill=C["t"], extra=' font-weight="700"'))

    # bottom bar
    by = H - 22
    hud.append(f'<rect x="0" y="{H - 44}" width="{W}" height="44" fill="#000" fill-opacity=".35"/>')
    hud.append(text(22, by, "✚ 100", size=17, fill=C["hud"], extra=' font-weight="700"'))
    hud.append(text(104, by, "⛨ 100", size=17, fill=C["hud"], extra=' font-weight="700"'))
    hud.append(text(W / 2, by - 1, f"▸ spectating {USERNAME}", size=12, fill=C["dim"], anchor="middle"))

    # ammo and money change with every kill
    marks = [0.0] + kills + [total]
    for j in range(len(kills) + 1):
        on, off = marks[j], marks[j + 1]
        name = f"am{j}"
        css.append(window(name, on, off, total))
        css.append(f".{name}{{opacity:0;animation:{name} {total:.3f}s linear infinite}}")
        ammo = START_AMMO - j
        money = min(16000, START_MONEY + j * KILL_REWARD)
        hud.append(text(W - 22, by, f"SSG 08  {ammo:>2} / {RESERVE}", cls=name, size=17, fill=C["hud"],
                        anchor="end", extra=' font-weight="700"'))
        hud.append(text(22, by - 30, f"${money}", cls=name, size=15, fill=C["money"], extra=' font-weight="700"'))
    for k, t in enumerate(kills):
        name = f"pm{k}"
        css.append(window(name, t, t + 1.1, total, fade=0.15,
                          extra_in=";transform:translateY(4px)", extra_out=";transform:translateY(-3px)"))
        css.append(f".{name}{{opacity:0;animation:{name} {total:.3f}s ease-out infinite}}")
        hud.append(f'<g class="{name}">' + text(96, by - 30, f"+${KILL_REWARD}", size=13, fill=C["money"]) + "</g>")

    # ---- round end banner -------------------------------------------------
    n_kills = len(repos)
    css.append(window("bn", banner_on, banner_off, total, fade=0.2,
                      extra_in=";transform:scale(.96)", extra_out=";transform:scale(1)"))
    bw, bh = 400, 92
    bx, byy = W - 40 - bw, 250
    css.append(".bn{opacity:0;animation:bn %.3fs ease-out infinite;transform-origin:%dpx %dpx}"
               % (total, bx + bw / 2, byy + bh / 2))
    banner = [
        f'<rect x="{bx}" y="{byy}" width="{bw}" height="{bh}" rx="4" fill="#000" fill-opacity=".72" '
        f'stroke="{C["ct"]}" stroke-width="1.5"/>',
        f'<rect x="{bx}" y="{byy}" width="{bw}" height="3" fill="{C["ct"]}"/>',
        text(bx + bw / 2, byy + 34, "COUNTER-TERRORISTS WIN", size=20, fill=C["ct"], anchor="middle",
             extra=' font-weight="800" letter-spacing="1"'),
        text(bx + bw / 2, byy + 60, f"★ ROUND MVP: {USERNAME}", size=13, fill=C["hud"], anchor="middle",
             extra=' font-weight="700"'),
        text(bx + bw / 2, byy + 79, f"{USERNAME} killed {n_kills} opponent{'' if n_kills == 1 else 's'}", size=12,
             fill=C["dim"], anchor="middle"),
    ]
    body.append(f'<g class="bn">{"".join(banner)}</g>')

    # ---- reduced motion: hold a single readable still ----------------------
    css.append("@media (prefers-reduced-motion:reduce){*{animation:none!important}"
               ".f0,.rg0,.bn,.am%d,.tm0,.sc1,[class^=kf]{opacity:1!important;transform:none!important}}" % len(kills))

    title = f"{USERNAME} spinbotting"
    desc = (f"ASCII art of a counter-terrorist spinning in place while the kill feed shows {USERNAME} "
            "no-scope headshotting each pinned repo with a scout: " + ", ".join(r["name"] for r in repos))

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-labelledby="t d">
<title id="t">{escape(title)}</title>
<desc id="d">{escape(desc)}</desc>
<style>
text{{font-family:{MONO};white-space:pre}}
{chr(10).join(css)}
</style>
<defs>
<radialGradient id="glow" cx="30%" cy="55%" r="70%"><stop offset="0" stop-color="{C['bg2']}"/><stop offset="1" stop-color="{C['bg']}"/></radialGradient>
<pattern id="scan" width="4" height="4" patternUnits="userSpaceOnUse"><rect width="4" height="1" fill="#fff" fill-opacity=".025"/></pattern>
{chr(10).join(symbols)}
</defs>
<rect width="{W}" height="{H}" rx="10" fill="url(#glow)"/>
<rect width="{W}" height="{H}" rx="10" fill="url(#scan)"/>
<g xml:space="preserve">
{chr(10).join(body)}
{chr(10).join(hud)}
</g>
<rect x=".75" y=".75" width="{W - 1.5}" height="{H - 1.5}" rx="10" fill="none" stroke="{C['frame']}" stroke-width="1.5"/>
</svg>
"""


# ---------------------------------------------------------------- readme
def kill_table(repos: list[dict]) -> str:
    # same numbers the game's damage report gives for a one-tap: 100 in 1 hit
    lines = [
        "| | victim | lang | weapon | damage given | hits |",
        "|:-:|:--|:--|:--|:-:|:-:|",
    ]
    gun = f'<img src="./assets/icons/ssg08.svg" height="{TABLE_ICON_H}" alt="">'
    for i, r in enumerate(repos, 1):
        url = r.get("url") or f"https://github.com/{USERNAME}/{r['name']}"
        lines.append(f"| `{i}` | [**{r['name']}**]({url}) | {r['lang']} | {gun} SSG 08 | 299 | 1 |")
    return "\n".join(lines)


def update_readme(repos: list[dict]) -> None:
    if not README.exists():
        return
    text_ = README.read_text(encoding="utf-8")
    new = re.sub(r"(<!-- killfeed:start -->).*?(<!-- killfeed:end -->)",
                 lambda m: f"{m.group(1)}\n{kill_table(repos)}\n{m.group(2)}", text_, flags=re.S)
    if new != text_:
        README.write_text(new, encoding="utf-8")


def main() -> None:
    repos = pinned_repos()
    SVG_OUT.write_text(build_svg(repos), encoding="utf-8")
    update_readme(repos)
    print(f"wrote {SVG_OUT.relative_to(ROOT)} with {len(repos)} kills: {', '.join(r['name'] for r in repos)}")


if __name__ == "__main__":
    main()
