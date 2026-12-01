#!/usr/bin/env python3
"""Bake the 3D spinbot (scripts/soldier3d.py) into frames for generate.py.

    python3 scripts/bake3d.py --style outline --glitch 0.22 -o scripts/spinbot_frames.txt
    python3 scripts/bake3d.py --gif assets/spinbot.gif

Those two commands made the frames file and GIF in the repo; run generate.py
afterwards to rebuild the widget from the new frames.

The model is rendered once per frame at twice the widget's resolution; every
style then turns those renders into a grid of characters:

  shaded   a brightness ramp inside, and characters picked to match the shape
           of the silhouette along the edge
  outline  the silhouette traced in white with line characters, darker
           shading inside (the look of the old outline, but real 3D)
  braille  2x4 dots per character, dithered
  pixels   no characters: the render itself, embedded as WebP images

--glitch (0..1) breaks the character art up: the fill thins out in drifting
streaks, the odd character is swapped, the outline flickers and now and then a
row tears sideways. The model spins several times per loop (--turns) with a
different glitch each turn, so the pattern doesn't visibly repeat.

Needs numpy and Pillow. The output is plain text, so generate.py (and the
workflow) still run on the standard library alone.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import soldier3d as s3  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
F = np.float32

# ---------------------------------------------------------------- the shot
SCALE = 185.0            # widget pixels per metre
HALF_W = 0.70            # metres either side of the spin axis
Y_HI, Y_LO = 0.78, -1.02  # metres above / below the camera target
PITCH = 9.0              # the camera looks slightly down
SS = 2                   # render at SS x the widget resolution
N_FRAMES = 18            # frames per turn
FRAME_MS = 1000 / 30     # 18 x 33.3ms = 0.6s per turn
YAW0 = 270.0 - 360.0 / N_FRAMES   # frame 1: seen from the right-hand side, rifle towards the
                                  # kill feed (generate.py fires across frames 0-2)
SPIN = 1                 # +1 / -1: which way round

FONTS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    "/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Regular.ttf",
]

# colours on the widget's dark background, three tones per material: shade, mid, lit
TONES = {
    # sandy desert kit: tan uniform, khaki webbing, suede boots
    s3.UNIFORM: ("#a2966c", "#cdc091", "#efe5bc"),
    s3.GEAR: ("#857b50", "#b0a570", "#d6cb93"),
    s3.HELMET: ("#91886a", "#bab18a", "#ddd4ab"),
    s3.MASK: ("#63605a", "#86827a", "#aaa69c"),
    s3.GLOVE: ("#6b6753", "#8f8a70", "#b2ad8f"),
    s3.SKIN: ("#b48866", "#dcad88", "#f5cfae"),
    s3.BOOT: ("#93795a", "#bfa27c", "#e2c8a1"),
    s3.GUN: ("#8f959d", "#bcc2ca", "#e8edf2"),
}
EDGE = "#e8edf2"
TEAR = "#8cb8ff"          # rows knocked sideways by a glitch pick up the HUD's blue


# ---------------------------------------------------------------- rendering
def _yaw(i: int) -> float:
    return (YAW0 + SPIN * i * 360.0 / N_FRAMES) % 360.0


def _render(i: int) -> dict:
    scene = s3.build_soldier()
    yaw = _yaw(i)
    buf = s3.render(scene, yaw, px_per_m=SCALE * SS, half_w=HALF_W, y_lo=Y_LO, y_hi=Y_HI, pitch=PITCH)
    cam = s3.Camera(yaw, PITCH)
    out = {k: buf[k].astype(np.float16) for k in ("depth", "nx", "ny", "nz", "ao", "shadow")}
    out["hit"], out["mat"], out["light"] = buf["hit"], buf["mat"], buf["light"]
    for name, pt in scene.anchors.items():
        out["a_" + name] = np.array(cam.project(pt), dtype=F)
    out["a_ground"] = np.array(cam.project((0, 0, 0)), dtype=F)
    out["yaw"] = np.float32(yaw)
    return out


def master(cache_dir: Path) -> list[dict]:
    """All frames' render buffers, cached on disk (keyed by model + shot)."""
    src = (Path(__file__).parent / "soldier3d.py").read_bytes()
    key = hashlib.sha1(src + repr((SCALE, HALF_W, Y_HI, Y_LO, PITCH, SS, N_FRAMES, YAW0, SPIN)).encode()).hexdigest()[:12]
    path = cache_dir / f"spin_{key}.npz"
    if path.exists():
        z = np.load(path)
        return [{k.split(":", 1)[1]: z[k] for k in z.files if k.startswith(f"{i}:")} for i in range(N_FRAMES)]
    with Pool(min(N_FRAMES, os.cpu_count() or 2)) as pool:
        frames = pool.map(_render, range(N_FRAMES))
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{f"{i}:{k}": a for i, fr in enumerate(frames) for k, a in fr.items()})
    return frames


def rgb(buf: dict, bg=None, gamma: float = 2.0) -> np.ndarray:
    f = {k: (a.astype(F) if a.dtype == np.float16 else a) for k, a in buf.items()}
    return s3.shade(f, bg=bg, gamma=gamma)


def light(buf: dict) -> np.ndarray:
    """Brightness for the character art: 0 (unlit) .. 1 (fully lit), 0 outside."""
    lum = s3.luminance(buf)
    lum = (lum / 1.25).clip(0, 1) ** 0.85
    return np.where(buf["hit"], lum, 0).astype(F)


def silhouette(buf: dict) -> np.ndarray:
    """The model's outline: covered pixels that touch an uncovered one."""
    hit = buf["hit"]
    edge = np.zeros_like(hit)
    for ax, sh in ((0, 1), (0, -1), (1, 1), (1, -1)):
        edge |= hit & ~np.roll(hit, sh, ax)
    return edge


def gauss(a: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur of a 2D float array (edges are padded with zeros)."""
    if not sigma:
        return a
    r = max(1, int(3 * sigma + 0.5))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2).astype(F)
    k /= k.sum()
    a = np.apply_along_axis(np.convolve, 1, a, k, mode="same")
    return np.apply_along_axis(np.convolve, 0, a, k, mode="same").astype(F)


# ---------------------------------------------------------------- character grid
class Grid:
    """A grid of monospace cells laid over the render."""

    def __init__(self, font_px: float, sw: int = 12, sh: int = 22):
        self.fs = font_px
        self.cw, self.lh = 0.6 * font_px, 1.1 * font_px
        self.base = self.lh / 2 + 0.30 * font_px          # baseline, from the top of the cell
        self.cols = int(2 * HALF_W * SCALE / self.cw)
        self.rows = int((Y_HI - Y_LO) * SCALE / self.lh)
        self.sw, self.sh = sw, sh
        self.x0 = HALF_W * SCALE - self.cols * self.cw / 2
        self.box = (self.x0 * SS, 0, (self.x0 + self.cols * self.cw) * SS, self.rows * self.lh * SS)

    def sample(self, a: np.ndarray, sw: int | None = None, sh: int | None = None) -> np.ndarray:
        sw, sh = sw or self.sw, sh or self.sh
        im = Image.fromarray(np.ascontiguousarray(a, dtype=F), mode="F")
        return np.asarray(im.resize((self.cols * sw, self.rows * sh), Image.BOX, box=self.box))

    def cells(self, a: np.ndarray) -> np.ndarray:
        """(rows*sh, cols*sw) -> (rows, cols, sh*sw)"""
        sh, sw = a.shape[0] // self.rows, a.shape[1] // self.cols
        return a.reshape(self.rows, sh, self.cols, sw).transpose(0, 2, 1, 3).reshape(self.rows, self.cols, sh * sw)

    def cell_of(self, x_m: float, y_m: float) -> tuple[float, float]:
        return ((x_m + HALF_W) * SCALE - self.x0) / self.cw, (Y_HI - y_m) * SCALE / self.lh

    def templates(self, chars: str, blur: float) -> np.ndarray:
        """What each character looks like in a cell, averaged over a few fonts: (len(chars), sh*sw)."""
        over = 4
        w, h = self.sw * over, self.sh * over
        em = w / 0.6
        out = np.zeros((len(chars), self.sh * self.sw), dtype=F)
        fonts = [ImageFont.truetype(p, int(round(em))) for p in FONTS if os.path.exists(p)]
        if not fonts:
            sys.exit("no monospace font found; edit FONTS in bake3d.py")
        for k, ch in enumerate(chars):
            acc = np.zeros((self.sh, self.sw), dtype=F)
            for font in fonts:
                im = Image.new("L", (w * 3, h * 3), 0)
                adv = font.getlength(ch)
                ImageDraw.Draw(im).text((w + (w - adv) / 2, h + self.base / self.lh * h), ch, fill=255, font=font, anchor="ls")
                im = gauss(np.asarray(im.resize((self.sw * 3, self.sh * 3), Image.BOX), dtype=F), blur)
                acc += im[self.sh:2 * self.sh, self.sw:2 * self.sw] / 255
            out[k] = (acc / len(fonts)).ravel()
        return out

    def blurred(self, a: np.ndarray, blur: float) -> np.ndarray:
        return gauss(a, blur)


def cell_stats(g: Grid, buf: dict, lum: np.ndarray):
    """Per cell: coverage, mean brightness of the covered part, dominant material."""
    cov = g.cells(g.sample(buf["hit"].astype(F), 1, 1))[..., 0]
    lsum = g.cells(g.sample(lum, 1, 1))[..., 0]
    mean = np.where(cov > 1e-3, lsum / np.maximum(cov, 1e-3), 0)
    mats = sorted(TONES)
    share = np.stack([g.cells(g.sample((buf["mat"] == m).astype(F), 1, 1))[..., 0] for m in mats], -1)
    return cov, mean, np.array(mats)[share.argmax(-1)]


def tone_of(mean: np.ndarray, cuts=(0.30, 0.62)) -> np.ndarray:
    return (mean > cuts[0]).astype(int) + (mean > cuts[1]).astype(int)


class Palette:
    def __init__(self):
        self.keys: dict[str, str] = {}

    def key(self, colour: str) -> str:
        if colour not in self.keys:
            self.keys[colour] = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"[len(self.keys)]
        return self.keys[colour]


# ---------------------------------------------------------------- styles
RAMP = ".:;+xo#8@"                                   # dark -> bright, even steps of ink
SHAPE = RAMP + "_-'\"^,`~/\\|()[]LJ7TYV<>"            # extra shapes for the silhouette
LINES = "|/\\_-'.,`()"                               # outline strokes
BARREL = "|/\\-_"                                    # thin parts of the rifle
FULL_INK = 0.30                                      # how much of its cell '@' covers


def match_tone(g: Grid, target: np.ndarray, tmpl: np.ndarray) -> np.ndarray:
    """For every cell, the character whose (blurred) picture is closest to the
    target under it. Returns indices into the template list, -1 = blank."""
    c = g.cells(target)
    # |c - t|^2 = |c|^2 - 2 c.t + |t|^2 ; blank wins when nothing beats |c|^2
    score = 2 * c @ tmpl.T - (tmpl * tmpl).sum(1)
    return np.where(score.max(-1) > 0, score.argmax(-1), -1)


def match_lines(g: Grid, target: np.ndarray, tmpl: np.ndarray, floor: float) -> np.ndarray:
    """For every cell with enough line in it, the character that best follows the line."""
    c = g.cells(target)
    energy = np.sqrt((c * c).sum(-1))
    tn = tmpl / np.linalg.norm(tmpl, axis=1, keepdims=True)
    cos = (c @ tn.T) / np.maximum(energy[..., None], 1e-6)
    return np.where(energy > floor, cos.argmax(-1), -1)


def ramp_pick(g: Grid, mean: np.ndarray, floor: float) -> np.ndarray:
    """Index into RAMP for a fully covered cell of the given brightness."""
    ink = g.templates(RAMP, 0).mean(1)
    want = FULL_INK * (floor + (1 - floor) * mean)
    return np.abs(want[..., None] - ink).argmin(-1)


def rifle_strokes(g: Grid, buf: dict, blur: float):
    """Where the rifle is thinner than a cell (barrel, scope), a stroke that
    follows it reads better than a blob: returns (share of each cell, stroke index)."""
    gun = ((buf["mat"] == s3.GUN) & buf["hit"]).astype(F)
    share = g.cells(g.sample(gun, 1, 1))[..., 0]
    return share, match_lines(g, g.blurred(g.sample(gun), blur), g.templates(BARREL, blur), 0.0)


GLITCH_CHARS = "/\\|-_=+<>!?%$*01"


def glitch_pass(chars, keys, kind, mean, t: int, amount: float, burst: bool, seed: int, tear_key: str) -> None:
    """Corrupt one frame in place without losing the figure.

    kind marks each cell: "f" fill, "o" outline, "g" rifle. The fill drops out
    in short horizontal streaks (dark cells first, a weak band rolls down the
    frame), a few characters are nudged or swapped, the outline loses the odd
    stroke, and sometimes a row or two tears sideways. `burst` frames get a
    heavier dose."""
    rows, cols = mean.shape
    rng = np.random.default_rng([seed, t])
    slow = np.random.default_rng([seed, 7919, t // 2])       # the streaks hold for two frames
    n = slow.random((rows, cols + 2))
    n = n[:, :-2] + n[:, 1:-1] + n[:, 2:]                    # runs along the row, not salt and pepper
    rank = n.ravel().argsort().argsort().reshape(rows, cols) / n.size
    p = amount * (1.05 - 0.6 * mean) + (1.15 * amount if burst else 0.0)
    roll = (t * 2) % (rows + 12) - 4
    p[max(0, roll - 1):max(0, roll + 2)] += 1.5 * amount
    for r in range(rows):
        for c in range(cols):
            k = kind[r][c]
            if k == "f":
                if rank[r, c] < p[r, c]:
                    chars[r][c], keys[r][c] = " ", " "
                elif rng.random() < 0.09 * amount:
                    chars[r][c] = GLITCH_CHARS[rng.integers(len(GLITCH_CHARS))]
                elif rng.random() < 0.5 * amount:
                    i = RAMP.index(chars[r][c]) + (1 if rng.random() < 0.5 else -1)
                    chars[r][c] = RAMP[min(max(i, 0), len(RAMP) - 1)]
            elif k == "o" and rng.random() < (0.16 if burst else 0.07) * amount:
                chars[r][c], keys[r][c] = " ", " "
    tears = int(rng.integers(2, 4)) if burst else int(rng.random() < 0.55 * amount)
    for _ in range(tears):
        h = 1 + int(rng.random() < 0.4) + int(burst and rng.random() < 0.5)
        r0 = int(rng.integers(1, rows - h))
        dx = int(rng.choice(([-3, -2, 2, 3] if amount >= 0.3 else [-2, 2]) if burst else [-1, 1]))
        for r in range(r0, r0 + h):
            for row, blank in ((chars[r], " "), (keys[r], " ")):
                row[:] = ([blank] * dx + row[:-dx]) if dx > 0 else (row[-dx:] + [blank] * -dx)
            keys[r][:] = [tear_key if k != " " else " " for k in keys[r]]


def style_shaded(g: Grid, frames: list[dict], pal: Palette, floor: float = 0.24, blur: float = 1.6,
                 outline: str | None = None, glitch: float = 0.0, turns: int = 1, seed: int = 1337):
    """Brightness ramp inside, shape-matched characters along the silhouette.

    With `outline` (a colour) the silhouette is instead traced with line
    characters in that colour. Returns `turns` x len(frames) frames; with
    `glitch` every turn is corrupted differently."""
    st = g.templates(SHAPE, blur)
    lt = g.templates(LINES, blur)
    clean = []
    for buf in frames:
        lum = light(buf)
        cov, mean, mat = cell_stats(g, buf, lum)
        tone = tone_of(mean)
        inside = ramp_pick(g, mean * (0.8 if outline else 1.0), floor)
        rim = match_tone(g, g.blurred(g.sample(buf["hit"].astype(F)), blur) * FULL_INK, st)
        gun_share, gun_pick = rifle_strokes(g, buf, blur)
        if outline:
            edge = np.asarray(Image.fromarray((silhouette(buf) * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(3)),
                              dtype=F) / 255
            trace = match_lines(g, g.blurred(g.sample(edge), blur), lt, floor=1.3)
        chars = [[" " for _ in range(g.cols)] for _ in range(g.rows)]
        keys = [[" " for _ in range(g.cols)] for _ in range(g.rows)]
        kind = [[" " for _ in range(g.cols)] for _ in range(g.rows)]
        for r in range(g.rows):
            for c in range(g.cols):
                m, t = int(mat[r, c]), int(tone[r, c])
                if 0.2 < gun_share[r, c] < 0.8:
                    ch, col, kd = BARREL[gun_pick[r, c]], outline or TONES[s3.GUN][max(t, 1)], "g"
                elif outline and trace[r, c] >= 0:
                    ch, col, kd = LINES[trace[r, c]], outline, "o"
                elif cov[r, c] >= (0.6 if outline else 0.93):
                    ch, col, kd = RAMP[inside[r, c]], TONES[m][t], "f"
                elif not outline and cov[r, c] > 0.04 and rim[r, c] >= 0:
                    k = rim[r, c]
                    # a nearly full edge cell still follows the shading
                    ch, col, kd = (RAMP[min(k, inside[r, c])] if k < len(RAMP) else SHAPE[k]), TONES[m][t], "o"
                else:
                    continue
                chars[r][c], keys[r][c], kind[r][c] = ch, pal.key(col), kd
        clean.append((chars, keys, kind, mean))

    total = turns * len(frames)
    # a few two-frame bursts per loop (fewer when the glitch is turned down), never on
    # the frames the shot is fired from
    count = max(1, round(total / 13 * min(1.0, glitch / 0.3)))
    starts = np.random.default_rng([seed, 99]).choice(total, size=count, replace=False)
    bursts = {int(b) + d for b in starts for d in (0, 1)} - {i for i in range(total) if i % len(frames) < 3}
    out = []
    for t in range(total):
        chars, keys, kind, mean = clean[t % len(frames)]
        chars, keys = [row[:] for row in chars], [row[:] for row in keys]
        if glitch:
            glitch_pass(chars, keys, kind, mean, t, glitch, t in bursts, seed, pal.key(TEAR))
        out.append((chars, keys))
    return out


BAYER4 = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], dtype=F) / 16 + 1 / 32
# dot numbering of a braille cell: bit for (row, col)
BRAILLE_BITS = [[0x01, 0x08], [0x02, 0x10], [0x04, 0x20], [0x40, 0x80]]


def style_braille(g: Grid, frames: list[dict], pal: Palette, floor: float = 0.14):
    out = []
    thr = np.tile(BAYER4, (g.rows, g.cols // 2 + 1))[:, :g.cols * 2]
    for buf in frames:
        lum = light(buf)
        cov2 = g.sample(buf["hit"].astype(F), 2, 4)
        l2 = g.sample(lum, 2, 4) / np.maximum(cov2, 1e-3)
        # lit dots dither towards full; the darkest parts keep a sparse texture
        on = (cov2 > 0.5) & ((floor + (1 - floor) * l2.clip(0, 1)) ** 0.8 > thr * 0.92)
        cov, mean, mat = cell_stats(g, buf, lum)
        tone = tone_of(mean, (0.26, 0.56))
        bits = np.zeros((g.rows, g.cols), dtype=int)
        for dr in range(4):
            for dc in range(2):
                bits |= on[dr::4, dc::2] * BRAILLE_BITS[dr][dc]
        chars = [[" " for _ in range(g.cols)] for _ in range(g.rows)]
        keys = [[" " for _ in range(g.cols)] for _ in range(g.rows)]
        for r in range(g.rows):
            used = np.nonzero(bits[r])[0]
            for c in (range(used[0], used[-1] + 1) if len(used) else ()):
                # blanks inside a row are braille blanks, so every glyph has the same width
                chars[r][c] = chr(0x2800 + bits[r, c])
                if bits[r, c]:
                    keys[r][c] = pal.key(TONES[int(mat[r, c])][tone[r, c]])
        out.append((chars, keys))
    return out


def frame_image(buf: dict, px: float = 2.0, quality: int = 82) -> tuple[str, bytes]:
    """The shaded render with a transparent background, as (mime type, bytes).
    `px` is image pixels per widget pixel; 2 keeps it sharp on high-density screens."""
    col = rgb(buf)
    a = buf["hit"].astype(F)
    h, w = a.shape
    size = (int(round(w / SS * px)), int(round(h / SS * px)))
    chans = [Image.fromarray((col[..., i] * a * 255).astype(np.uint8)).resize(size, Image.BOX) for i in range(3)]
    alpha = Image.fromarray((a * 255).astype(np.uint8)).resize(size, Image.BOX)
    an = np.maximum(np.asarray(alpha, dtype=F) / 255, 1e-3)
    un = [Image.fromarray((np.asarray(c, dtype=F) / an).clip(0, 255).astype(np.uint8)) for c in chans]
    im = Image.merge("RGBA", un + [alpha])
    bio = io.BytesIO()
    im.save(bio, "WEBP", quality=quality, method=6)
    return "image/webp", bio.getvalue()


# ---------------------------------------------------------------- output
def write_frames(path: Path, style: str, g: Grid, frames: list[dict], art, pal: Palette, images=None) -> None:
    n = len(images if images is not None else art)        # a whole number of turns
    lines = [f"# spinbot frames v2: {n} frames of the 3D model, style '{style}', baked by scripts/bake3d.py"]
    ground = g.cell_of(*frames[0]["a_ground"][:2])
    lines.append(f"@meta cols={g.cols} rows={g.rows} font={g.fs:g} lh={g.lh:.3f} base={g.base:.3f} ms={FRAME_MS:.4f} "
                 f"ground={ground[1]:.2f} cw={g.cw:.3f} turn={len(frames)}")
    if pal.keys:
        lines.append("@palette " + " ".join(f"{k}={c}" for c, k in pal.keys.items()))
    for i in range(n):
        buf = frames[i % len(frames)]
        mz = g.cell_of(*buf["a_muzzle"][:2])
        hd = g.cell_of(*buf["a_head"][:2])
        lines.append(f"@frame yaw={float(buf['yaw']):.0f} muzzle={mz[0]:.2f},{mz[1]:.2f} head={hd[0]:.2f},{hd[1]:.2f}")
        if images is not None:
            lines.append(f"I|data:{images[i][0]};base64," + base64.b64encode(images[i][1]).decode())
            continue
        chars, keys = art[i]
        for crow, krow in zip(chars, keys):
            lines.append("C|" + "".join(crow).rstrip())
            lines.append("K|" + "".join(krow).rstrip())
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {path} ({path.stat().st_size / 1024:.0f} KB): {n} frames, {g.cols}x{g.rows}")


def write_gif(path: Path, frames: list[dict], px: float = 1.0) -> None:
    ims = []
    for buf in frames:
        col = rgb(buf, bg=(0.043, 0.059, 0.078))
        h, w = col.shape[:2]
        im = Image.fromarray((col * 255).astype(np.uint8)).resize((int(w / SS * px), int(h / SS * px)), Image.LANCZOS)
        ims.append(im)
    # one palette for the whole loop keeps the colours steady from frame to frame
    strip = Image.new("RGB", (ims[0].width * len(ims), ims[0].height))
    for i, im in enumerate(ims):
        strip.paste(im, (i * im.width, 0))
    pal = strip.quantize(255, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    q = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in ims]
    q[0].save(path, save_all=True, append_images=q[1:], duration=round(FRAME_MS / 10) * 10, loop=0, optimize=False)
    print(f"wrote {path} ({path.stat().st_size / 1024:.0f} KB)")


STYLES = {
    "shaded": (style_shaded, 9.0),
    "outline": (lambda g, fr, pal, **kw: style_shaded(g, fr, pal, outline=EDGE, **kw), 9.0),
    "braille": (lambda g, fr, pal, **kw: style_braille(g, fr, pal), 9.0),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--style", choices=list(STYLES) + ["pixels"])
    ap.add_argument("-o", "--out", type=Path)
    ap.add_argument("--font", type=float, help="font size of the art, in widget pixels")
    ap.add_argument("--glitch", type=float, default=0.0, help="0 = clean .. 1 = badly corrupted (shaded/outline)")
    ap.add_argument("--turns", type=int, help="turns per loop, each glitched differently (default 3 with --glitch)")
    ap.add_argument("--seed", type=int, default=1337, help="which glitches you get")
    ap.add_argument("--gif", type=Path, help="also write the plain render as a GIF")
    ap.add_argument("--cache", type=Path, default=ROOT / ".cache", help="where the rendered frames are kept")
    args = ap.parse_args()

    frames = master(args.cache)
    if args.gif:
        write_gif(args.gif, frames)
    if not args.style:
        return
    if not args.out:
        ap.error("--style needs -o")
    pal = Palette()
    if args.style == "pixels":
        g = Grid(args.font or 9.0)
        g.cols, g.x0 = int(2 * HALF_W * SCALE / g.cw), 0.0
        write_frames(args.out, args.style, g, frames, None, pal, images=[frame_image(b) for b in frames])
        return
    fn, font = STYLES[args.style]
    g = Grid(args.font or font)
    turns = args.turns or (3 if args.glitch else 1)
    write_frames(args.out, args.style, g, frames, fn(g, frames, pal, glitch=args.glitch, turns=turns, seed=args.seed), pal)


if __name__ == "__main__":
    main()
