#!/usr/bin/env python3
"""Turn an outlined sprite GIF into ASCII frames.

    python3 scripts/gif2ascii.py assets/spinbot.gif -o scripts/spinbot_frames.txt --rows 30

Every frame is cropped to the same box, so the character doesn't jump around.
Each frame is drawn in two layers:

  edge  the outline, drawn with characters that follow its direction
        ( _ - | / \\ ( ) ' . )
  fill  the inside of the silhouette, shaded with a light ramp

The output file holds one block per frame. Each block starts with a line
`@frame <ms>` and has the edge row, then the fill row, for every row:
`E|<edge row>` and `F|<fill row>`. generate.py reads this format.

Needs Pillow (`pip install pillow`).
"""
from __future__ import annotations

import argparse
import math
import sys

from PIL import Image, ImageChops, ImageFilter, ImageSequence

CHAR_ASPECT = 2.0  # a monospace cell is about twice as tall as it is wide
FILL_RAMP = " .:-=+*#"


def load_frames(path: str, threshold: int) -> tuple[list[Image.Image], list[int]]:
    im = Image.open(path)
    frames, durations = [], []
    for fr in ImageSequence.Iterator(im):
        g = fr.convert("L")
        frames.append(g.point(lambda v: 255 if v > threshold else 0))
        durations.append(int(fr.info.get("duration") or 60))
    return frames, durations


def union_box(frames: list[Image.Image], pad: int) -> tuple[int, int, int, int]:
    box = None
    for f in frames:
        b = f.getbbox()
        if b is None:
            continue
        box = b if box is None else (min(box[0], b[0]), min(box[1], b[1]),
                                     max(box[2], b[2]), max(box[3], b[3]))
    if box is None:
        sys.exit("every frame is empty; try a lower --threshold")
    w, h = frames[0].size
    return (max(0, box[0] - pad), max(0, box[1] - pad),
            min(w, box[2] + pad), min(h, box[3] + pad))


def thin(img: Image.Image) -> Image.Image:
    """Zhang-Suen thinning: shrink the outline to a 1px skeleton so it lands
    in a single column of characters instead of smearing across two."""
    w, h = img.size
    src = img.load()
    g = [[1 if src[x, y] else 0 for x in range(w)] for y in range(h)]

    def nbrs(x, y):
        return [g[y - 1][x], g[y - 1][x + 1], g[y][x + 1], g[y + 1][x + 1],
                g[y + 1][x], g[y + 1][x - 1], g[y][x - 1], g[y - 1][x - 1]]

    changed = True
    while changed:
        changed = False
        for step in (0, 1):
            kill = []
            for y in range(1, h - 1):
                for x in range(1, w - 1):
                    if not g[y][x]:
                        continue
                    p = nbrs(x, y)
                    b = sum(p)
                    if not 2 <= b <= 6:
                        continue
                    a = sum(1 for i in range(8) if p[i] == 0 and p[(i + 1) % 8] == 1)
                    if a != 1:
                        continue
                    if step == 0 and (p[0] * p[2] * p[4] or p[2] * p[4] * p[6]):
                        continue
                    if step == 1 and (p[0] * p[2] * p[6] or p[0] * p[4] * p[6]):
                        continue
                    kill.append((x, y))
            for x, y in kill:
                g[y][x] = 0
            changed = changed or bool(kill)
    out = Image.new("L", (w, h), 0)
    px = out.load()
    for y in range(h):
        for x in range(w):
            if g[y][x]:
                px[x, y] = 255
    return out


def silhouette(outline: Image.Image, close: int) -> Image.Image:
    """Fill the outline: everything the outside can't reach is the body."""
    closed = outline
    for _ in range(close):
        closed = closed.filter(ImageFilter.MaxFilter(3))
    # pad so the flood fill can travel all the way around the sprite
    w, h = closed.size
    canvas = Image.new("L", (w + 2, h + 2), 0)
    canvas.paste(closed, (1, 1))
    from PIL import ImageDraw
    ImageDraw.floodfill(canvas, (0, 0), 128)
    inside = canvas.point(lambda v: 255 if v != 128 else 0).crop((1, 1, w + 1, h + 1))
    for _ in range(close):
        inside = inside.filter(ImageFilter.MinFilter(3))
    # only the inside of the outline, not the outline itself
    return ImageChops.subtract(inside, outline.filter(ImageFilter.MaxFilter(3)))


def edge_char(block: list[tuple[int, int]], cw: float, ch: float) -> str:
    """Pick a character for a cell from the positions of its lit pixels."""
    n = len(block)
    mx = sum(p[0] for p in block) / n
    my = sum(p[1] for p in block) / n
    if n < 3:
        return "'" if my < ch * 0.45 else "."
    # principal axis of the lit pixels, in cell-normalised units
    sxx = sum((p[0] - mx) ** 2 for p in block) / n / (cw * cw)
    syy = sum((p[1] - my) ** 2 for p in block) / n / (ch * ch)
    sxy = sum((p[0] - mx) * (p[1] - my) for p in block) / n / (cw * ch)
    spread = sxx + syy
    if spread < 0.01:
        return "'" if my < ch * 0.4 else ("." if my > ch * 0.6 else "-")
    angle = 0.5 * math.degrees(math.atan2(2 * sxy, sxx - syy))  # 0 = horizontal
    a = abs(angle)
    if a < 22:
        if my > ch * 0.62:
            return "_"
        if my < ch * 0.3:
            return "‾" if False else "-"
        return "-"
    if a > 68:
        if mx < cw * 0.3:
            return "|" if spread > 0.05 else "("
        if mx > cw * 0.7:
            return "|" if spread > 0.05 else ")"
        return "|"
    # y grows downward, so a positive angle runs top-left -> bottom-right
    return "\\" if angle > 0 else "/"


def render(outline: Image.Image, body: Image.Image, cols: int, rows: int, args_min_px: int = 2) -> tuple[list[str], list[str]]:
    w, h = outline.size
    cw, ch = w / cols, h / rows
    opx = outline.load()
    bpx = body.load()
    edges, fills = [], []
    for r in range(rows):
        erow, frow = [], []
        y0, y1 = int(r * ch), max(int(r * ch) + 1, int((r + 1) * ch))
        for c in range(cols):
            x0, x1 = int(c * cw), max(int(c * cw) + 1, int((c + 1) * cw))
            lit = [(x - x0 + 0.5, y - y0 + 0.5)
                   for y in range(y0, min(y1, h)) for x in range(x0, min(x1, w))
                   if opx[x, y]]
            area = max(1, (x1 - x0) * (y1 - y0))
            inside = sum(1 for y in range(y0, min(y1, h)) for x in range(x0, min(x1, w))
                         if bpx[x, y]) / area
            if len(lit) >= args_min_px:
                erow.append(edge_char(lit, x1 - x0, y1 - y0))
                frow.append(" ")
            else:
                erow.append(" ")
                level = 0 if inside < 0.5 else 1 + int((inside - 0.5) * 2 * (len(FILL_RAMP) - 2))
                frow.append(FILL_RAMP[min(level, len(FILL_RAMP) - 1)])
        edges.append("".join(erow))
        fills.append("".join(frow))
    return edges, fills


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gif")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--rows", type=int, default=30, help="height of the art in characters")
    ap.add_argument("--threshold", type=int, default=60, help="brightness that counts as outline (0-255)")
    ap.add_argument("--close", type=int, default=2, help="pixels of gap to close before filling the body")
    ap.add_argument("--fill-char", default=":", help="character used inside the body (empty to leave it hollow)")
    args = ap.parse_args()

    frames, durations = load_frames(args.gif, args.threshold)
    box = union_box(frames, pad=2)
    bw, bh = box[2] - box[0], box[3] - box[1]
    cols = max(1, round(args.rows * (bw / bh) * CHAR_ASPECT))

    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(f"# {len(frames)} frames, {cols}x{args.rows}, from {args.gif.split('/')[-1]}\n")
        for f, ms in zip(frames, durations):
            outline = f.crop(box)
            body = silhouette(outline, args.close)
            edges, fills = render(thin(outline), body, cols, args.rows)
            if args.fill_char != FILL_RAMP:
                fills = ["".join(args.fill_char[:1] if ch != " " else " " for ch in row) for row in fills]
            fh.write(f"@frame {ms}\n")
            for e, fl in zip(edges, fills):
                fh.write(f"E|{e}\nF|{fl}\n")
    print(f"wrote {len(frames)} frames ({cols}x{args.rows}) to {args.out}")


if __name__ == "__main__":
    main()
