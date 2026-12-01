#!/usr/bin/env python3
"""The spinbot's 3D model and a small renderer for it.

The soldier is a signed distance field built from simple solids (capsules,
boxes, ellipsoids). `render()` ray-marches it with an orthographic camera
orbiting the vertical axis and returns per-pixel buffers (depth, normal,
material, ambient occlusion, shadow) that the ASCII / GIF bakers work from.

Only needed when re-baking the frames (`scripts/bake3d.py`); needs numpy.
"""
from __future__ import annotations

import math

import numpy as np

F = np.float32

# materials
BG, UNIFORM, GEAR, HELMET, MASK, SKIN, BOOT, GUN, GLOVE = range(9)
MATERIAL_NAMES = ["bg", "uniform", "gear", "helmet", "mask", "skin", "boot", "gun", "glove"]


def v(*a) -> np.ndarray:
    return np.array(a, dtype=F)


def unit(a) -> np.ndarray:
    a = np.asarray(a, dtype=F)
    return a / np.linalg.norm(a)


def rot_x(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=F)


def rot_y(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=F)


def rot_z(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=F)


# ---------------------------------------------------------------- primitives
def length(q: np.ndarray) -> np.ndarray:
    return np.sqrt(np.einsum("ij,ij->i", q, q))


def sd_sphere(p, c, r):
    return length(p - c) - r


def sd_rcone(p, a, b, r1, r2):
    """Capsule from a to b whose radius goes from r1 to r2."""
    pa, ba = p - a, b - a
    h = np.clip(pa @ ba / F(ba @ ba), 0, 1)
    return length(pa - h[:, None] * ba) - (r1 + (r2 - r1) * h)


def sd_box(p, c, half, R=None, r=0.0):
    """Box with rounded edges. Columns of R are the box axes in world space."""
    q = p - c
    if R is not None:
        q = q @ R
    d = np.abs(q) - (np.asarray(half, dtype=F) - F(r))
    return length(np.maximum(d, 0)) + np.minimum(d.max(1), 0) - F(r)


def sd_ell(p, c, rad, R=None):
    q = p - c
    if R is not None:
        q = q @ R
    rad = np.asarray(rad, dtype=F)
    k0 = length(q / rad)
    k1 = length(q / (rad * rad))
    return k0 * (k0 - 1) / np.maximum(k1, 1e-6)


def sd_cyl(p, a, b, r):
    ba = b - a
    ln = F(np.linalg.norm(ba))
    n = ba / ln
    pa = p - a
    y = pa @ n
    radial = length(pa - y[:, None] * n) - F(r)
    ax = np.abs(y - ln / 2) - ln / 2
    outside = np.sqrt(np.maximum(radial, 0) ** 2 + np.maximum(ax, 0) ** 2)
    return np.minimum(np.maximum(radial, ax), 0) + outside


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def smin_all(ds, k):
    out = ds[0]
    for d in ds[1:]:
        out = smin(out, d, k)
    return out


# ---------------------------------------------------------------- scene
class Scene:
    """A union of parts. Every part has a bounding sphere, so points that are
    far from a part skip its real distance function."""

    def __init__(self):
        self.parts = []
        self.anchors = {}

    def add(self, mat, fn, bc, br):
        self.parts.append((mat, fn, np.asarray(bc, dtype=F), F(br)))

    def dist(self, p, near: float = 0.12, want_mat: bool = False):
        d = np.full(len(p), 1e9, dtype=F)
        mat = np.zeros(len(p), dtype=np.int8) if want_mat else None
        for m, fn, bc, br in self.parts:
            db = length(p - bc) - br
            close = db < near
            far = ~close
            # far away: the bounding sphere is a safe underestimate
            d[far] = np.minimum(d[far], db[far])
            idx = np.nonzero(close & (db < d))[0]
            if len(idx):
                dp = fn(p[idx])
                if want_mat:
                    if callable(m):
                        better = dp < d[idx]
                        mm = m(p[idx])
                        mat[idx[better]] = mm[better]
                    else:
                        mat[idx[dp < d[idx]]] = m
                d[idx] = np.minimum(d[idx], dp)
        return (d, mat) if want_mat else d


def build_soldier() -> Scene:
    """The spinbot in its anti-aim pose: pitched all the way down ("fake down").
    Hunched over at the waist, head to the floor, the scout pointing at the
    ground in front of the feet."""
    sc = Scene()
    mid = lambda a, b: (a + b) / 2  # noqa: E731

    # ---- legs: left foot forward, right leg back and out -----------------
    pelvis = v(0, 0.95, -0.04)
    hipL, kneeL, ankL = v(0.10, 0.93, -0.03), v(0.155, 0.52, 0.19), v(0.175, 0.11, 0.15)
    hipR, kneeR, ankR = v(-0.10, 0.93, -0.04), v(-0.18, 0.52, -0.10), v(-0.25, 0.11, -0.31)
    toeL, toeR = unit(v(0.12, 0, 1)), unit(v(-0.55, 0, 0.83))

    def shin_end(knee, ank):
        return knee + (ank - knee) * F(0.62)

    # ---- spine in two pieces: hips lean a little, the chest folds right over
    TR1 = rot_y(-12) @ rot_x(22)

    def T1(x, y, z):
        return pelvis + TR1 @ v(x, y, z)

    waist = T1(0, 0.20, 0.0)
    TR = rot_y(-20) @ rot_x(52)

    def T(x, y, z):
        return waist + TR @ v(x, y, z)

    shL, shR = T(0.20, 0.275, 0.0), T(-0.20, 0.275, 0.0)
    neck = T(0, 0.335, 0.0)

    # ---- head: staring at the floor ---------------------------------------
    head = T(0.0, 0.455, 0.07)
    HR = rot_y(-20) @ rot_x(76) @ rot_z(-4)

    def Hd(x, y, z):
        return head + HR @ v(x, y, z)

    # ---- rifle: butt in the right shoulder, muzzle down by the feet -------
    gun_o = shR + v(0.065, -0.035, 0.045)   # butt plate, on the bore line
    GR = rot_y(24) @ rot_x(79)              # columns: side, up, along the barrel

    def G(side, up, along):
        return gun_o + GR @ v(side, up, along)

    handR = G(0.0, -0.065, 0.30)
    handL = G(0.0, -0.045, 0.47)
    elbR = mid(shR, handR) + v(-0.125, 0.0, -0.10)
    elbL = mid(shL, handL) + v(0.07, 0.01, 0.075)

    # ---- body (uniform): one smooth skin over torso, arms and legs -------
    def body(p):
        ds = [
            sd_ell(p, T1(0, 0.02, -0.005), v(0.175, 0.125, 0.132), TR1),   # hips
            sd_ell(p, T1(0, 0.17, 0.005), v(0.162, 0.17, 0.12), TR1),      # belly
            sd_ell(p, T(0, 0.17, 0.005), v(0.20, 0.165, 0.132), TR),       # chest
            sd_sphere(p, shL, 0.08), sd_sphere(p, shR, 0.08),
            sd_rcone(p, shL, elbL, 0.074, 0.062), sd_rcone(p, elbL, handL, 0.062, 0.047),
            sd_rcone(p, shR, elbR, 0.074, 0.062), sd_rcone(p, elbR, handR, 0.062, 0.047),
            sd_rcone(p, hipL, kneeL, 0.106, 0.08), sd_rcone(p, kneeL, shin_end(kneeL, ankL), 0.078, 0.07),
            sd_rcone(p, hipR, kneeR, 0.106, 0.08), sd_rcone(p, kneeR, shin_end(kneeR, ankR), 0.078, 0.07),
            sd_sphere(p, shin_end(kneeL, ankL), 0.076), sd_sphere(p, shin_end(kneeR, ankR), 0.076),  # bloused cuffs
            # cargo pockets
            sd_ell(p, mid(hipL, kneeL) + v(0.085, -0.03, 0.0), v(0.032, 0.09, 0.065)),
            sd_ell(p, mid(hipR, kneeR) + v(-0.075, -0.06, -0.03), v(0.032, 0.09, 0.065)),
        ]
        return smin_all(ds, F(0.035))

    sc.add(UNIFORM, body, v(-0.03, 0.78, 0.06), 0.95)

    # ---- boots ----------------------------------------------------------
    def boot(ank, toe):
        heel = v(ank[0], 0.055, ank[2]) - toe * F(0.05)
        tip = v(ank[0], 0.046, ank[2]) + toe * F(0.175)
        top = ank + (v(0, 1, 0)) * F(0.15)

        def fn(p):
            foot = sd_rcone(p, heel, tip, 0.058, 0.05)
            shaft = sd_rcone(p, v(ank[0], 0.07, ank[2]), top, 0.056, 0.06)
            return np.maximum(smin(foot, shaft, F(0.035)), -p[:, 1])
        sc.add(BOOT, fn, ank + toe * F(0.05), 0.26)

    boot(ankL, toeL)
    boot(ankR, toeR)

    # ---- knee pads, holster, belt ---------------------------------------
    sc.add(GEAR, lambda p: sd_ell(p, kneeL + v(0.0, -0.005, 0.05), v(0.07, 0.088, 0.052), rot_x(-12)),
           kneeL, 0.13)
    sc.add(GEAR, lambda p: sd_ell(p, kneeR + v(-0.01, -0.005, 0.05), v(0.07, 0.088, 0.052), rot_x(18)),
           kneeR, 0.13)
    hol = mid(hipR, kneeR) + v(-0.098, 0.03, 0.02)
    sc.add(GEAR, lambda p: sd_box(p, hol, v(0.028, 0.085, 0.05), rot_x(-10), 0.018), hol, 0.13)

    def belt(p):
        q = (p - T1(0, 0.045, 0.0)) @ TR1
        ring = (np.sqrt((q[:, 0] / 0.186) ** 2 + (q[:, 2] / 0.142) ** 2) - 1) * 0.142
        return np.maximum(ring, np.abs(q[:, 1]) - 0.032) - 0.004
    sc.add(GEAR, belt, T1(0, 0.045, 0), 0.22)

    # ---- vest + pouches --------------------------------------------------
    def vest(p):
        ds = [sd_box(p, T(0, 0.10, 0.012), v(0.192, 0.15, 0.142), TR, 0.075)]
        for x, ry, z in ((-0.132, -24, 0.132), (-0.045, -6, 0.156), (0.045, 6, 0.156), (0.132, 24, 0.132)):
            ds.append(sd_box(p, T(x, 0.01, z), v(0.036, 0.062, 0.028), TR @ rot_y(ry), 0.012))
        for x in (-0.075, 0.075):
            ds.append(sd_box(p, T(x, 0.15, 0.148), v(0.05, 0.04, 0.022), TR, 0.012))
        ds.append(sd_box(p, T(0.21, -0.02, 0.0), v(0.03, 0.065, 0.055), TR, 0.02))    # side pouches
        ds.append(sd_box(p, T(-0.21, -0.03, -0.02), v(0.028, 0.055, 0.05), TR, 0.02))
        out = ds[0]
        for d in ds[1:]:
            out = smin(out, d, F(0.008))
        return out
    sc.add(GEAR, vest, T(0, 0.08, 0.02), 0.36)

    # ---- backpack: with the chest folded over, it ends up on top ----------
    def pack(p):
        ds = [sd_box(p, T(0, 0.115, -0.235), v(0.158, 0.215, 0.10), TR @ rot_x(-4), 0.055),
              sd_ell(p, T(0, 0.345, -0.215), v(0.155, 0.07, 0.10), TR),               # lid
              sd_ell(p, T(0.168, 0.04, -0.235), v(0.045, 0.11, 0.072), TR),
              sd_ell(p, T(-0.168, 0.04, -0.235), v(0.045, 0.11, 0.072), TR),
              sd_box(p, T(0, 0.06, -0.345), v(0.095, 0.085, 0.03), TR, 0.025)]        # back pocket
        out = ds[0]
        for d in ds[1:]:
            out = smin(out, d, F(0.015))
        return out
    sc.add(GEAR, pack, T(0, 0.13, -0.24), 0.38)

    def straps(p):
        ds = []
        for s in (-1, 1):
            a, b, c = T(s * 0.11, 0.30, -0.15), T(s * 0.125, 0.36, 0.0), T(s * 0.112, 0.22, 0.135)
            ds += [sd_rcone(p, a, b, 0.02, 0.02), sd_rcone(p, b, c, 0.02, 0.02)]
        return np.minimum.reduce(ds)
    sc.add(GEAR, straps, T(0, 0.30, 0.0), 0.27)

    # ---- head: balaclava with the eyes showing, helmet on top ----------
    def head_fn(p):
        skull = sd_ell(p, head, v(0.094, 0.112, 0.104), HR)
        jaw = sd_ell(p, Hd(0, -0.055, 0.02), v(0.075, 0.07, 0.085), HR)
        nk = sd_rcone(p, neck, head, 0.062, 0.056)
        return smin_all([skull, jaw, nk], F(0.02))

    def head_mat(p):
        q = (p - head) @ HR
        eyes = (np.abs(q[:, 0]) < 0.072) & (q[:, 1] > -0.022) & (q[:, 1] < 0.03) & (q[:, 2] > 0.045)
        return np.where(eyes, SKIN, MASK).astype(np.int8)
    sc.add(head_mat, head_fn, mid(head, neck), 0.24)

    hc = Hd(0, 0.03, -0.012)

    def helmet(p):
        q = (p - hc) @ HR
        shell = sd_ell(p, hc, v(0.132, 0.116, 0.148), HR)
        rim = 0.005 + 0.33 * (q[:, 2] - 0.10)          # brow at the front, lower at the nape
        cut = (rim - q[:, 1]) * 0.9
        inner = -sd_ell(p, hc, v(0.112, 0.098, 0.128), HR)
        return np.maximum(np.maximum(shell, cut), inner)
    sc.add(HELMET, helmet, hc, 0.17)

    # ---- gloves ----------------------------------------------------------
    sc.add(GLOVE, lambda p: sd_ell(p, handR, v(0.045, 0.05, 0.048)), handR, 0.07)
    sc.add(GLOVE, lambda p: sd_ell(p, handL, v(0.045, 0.05, 0.048)), handL, 0.07)

    # ---- scout: stock, action, long barrel, scope ------------------------
    def gun(p):
        ds = [
            sd_box(p, G(0, -0.028, 0.125), v(0.017, 0.05, 0.125), GR, 0.012),          # stock
            sd_box(p, G(0, 0.022, 0.20), v(0.016, 0.014, 0.07), GR, 0.01),             # cheek rest
            sd_box(p, G(0, -0.006, 0.44), v(0.021, 0.03, 0.21), GR, 0.012),            # action + fore-end
            sd_box(p, G(0, -0.075, 0.305), v(0.015, 0.045, 0.02), GR @ rot_x(-18), 0.008),  # grip
            sd_box(p, G(0, -0.062, 0.40), v(0.014, 0.036, 0.032), GR, 0.006),          # magazine
            sd_cyl(p, G(0, 0, 0.60), G(0, 0, 1.02), 0.0115),                           # barrel
            sd_cyl(p, G(0, 0, 0.985), G(0, 0, 1.055), 0.018),                          # muzzle brake
            sd_cyl(p, G(0, 0.07, 0.30), G(0, 0.07, 0.62), 0.019),                      # scope tube
            sd_cyl(p, G(0, 0.07, 0.535), G(0, 0.07, 0.65), 0.028),                     # objective
            sd_cyl(p, G(0, 0.07, 0.275), G(0, 0.07, 0.345), 0.025),                    # eyepiece
            sd_cyl(p, G(0, 0.07, 0.445), G(0, 0.105, 0.445), 0.012),                   # turret
            sd_box(p, G(0, 0.038, 0.40), v(0.01, 0.016, 0.012), GR),                   # mounts
            sd_box(p, G(0, 0.038, 0.51), v(0.01, 0.016, 0.012), GR),
            sd_rcone(p, G(-0.02, 0.0, 0.34), G(-0.055, -0.02, 0.33), 0.007, 0.011),    # bolt handle
        ]
        return np.minimum.reduce(ds)
    sc.add(GUN, gun, G(0, 0.01, 0.53), 0.57)

    sc.anchors = {"muzzle": G(0, 0, 1.055), "head": head, "top": T(0, 0.345, -0.215) + v(0, 0.08, 0)}
    sc.debug = {"shL": shL, "shR": shR, "elbL": elbL, "elbR": elbR, "handL": handL, "handR": handR,
                "head": head, "neck": neck, "waist": waist}
    return sc


# ---------------------------------------------------------------- renderer
class Camera:
    """Orthographic camera orbiting the vertical axis through the origin."""

    def __init__(self, yaw_deg: float, pitch_deg: float = 9.0, target=(0.0, 0.92, 0.0)):
        t, ph = math.radians(yaw_deg), math.radians(pitch_deg)
        self.back = v(math.sin(t) * math.cos(ph), math.sin(ph), math.cos(t) * math.cos(ph))
        self.right = unit(np.cross(v(0, 1, 0), self.back))
        self.up = np.cross(self.back, self.right).astype(F)
        self.target = v(*target)

    def project(self, pt) -> tuple[float, float, float]:
        """World point -> (x right, y up, depth toward the camera), in metres."""
        q = np.asarray(pt, dtype=F) - self.target
        return float(q @ self.right), float(q @ self.up), float(q @ self.back)


def render(scene: Scene, yaw: float, px_per_m: float = 160.0, half_w: float = 1.12,
           y_lo: float = -1.02, y_hi: float = 0.98, pitch: float = 9.0,
           light=(-0.55, 0.62, 0.56), shadows: bool = True) -> dict:
    """Ray-march one view. `yaw` is the camera's angle around the model.

    Returns float/int arrays of shape (H, W): hit, depth (towards camera, m),
    normal in camera space (nx right, ny up, nz towards camera), material,
    ao (0..1) and shadow (0 = in shadow .. 1 = lit).
    """
    cam = Camera(yaw, pitch)
    W = int(round(2 * half_w * px_per_m))
    H = int(round((y_hi - y_lo) * px_per_m))
    xs = (np.arange(W, dtype=F) + 0.5) / px_per_m - half_w
    ys = y_hi - (np.arange(H, dtype=F) + 0.5) / px_per_m
    gx, gy = np.meshgrid(xs, ys)
    D = F(1.7)
    o = (cam.target + D * cam.back)[None, :] + gx.reshape(-1, 1) * cam.right + gy.reshape(-1, 1) * cam.up
    dirv = -cam.back
    n = len(o)

    t = np.zeros(n, dtype=F)
    hit = np.zeros(n, dtype=bool)
    alive = np.arange(n)
    eps = F(0.6 / px_per_m * 0.5)
    for _ in range(140):
        if not len(alive):
            break
        p = o[alive] + t[alive, None] * dirv
        d = scene.dist(p)
        h = d < eps
        hit[alive[h]] = True
        t[alive] += np.maximum(d, eps * 0.5) * F(0.9)
        keep = ~h & (t[alive] < 2 * D)
        alive = alive[keep]

    idx = np.nonzero(hit)[0]
    P = o[idx] + t[idx, None] * dirv
    e = F(0.0025)
    k = np.array([[1, -1, -1], [-1, -1, 1], [-1, 1, -1], [1, 1, 1]], dtype=F)
    nw = np.zeros((len(idx), 3), dtype=F)
    for kk in k:
        nw += kk[None, :] * scene.dist(P + e * kk, near=1.0)[:, None]
    nw /= np.maximum(length(nw), 1e-9)[:, None]
    _, mat = scene.dist(P, near=1.0, want_mat=True)

    # ambient occlusion: how much room is there along the normal?
    ao = np.ones(len(idx), dtype=F)
    occ = np.zeros(len(idx), dtype=F)
    for i, h_ in enumerate((0.012, 0.03, 0.06, 0.11)):
        dd = scene.dist(P + nw * F(h_), near=1.0)
        occ += (F(h_) - dd).clip(0) * F(1.0 / (1.6 ** i)) / F(h_)
    ao = (1 - 0.55 * occ).clip(0, 1)

    L = unit(light[0] * cam.right + light[1] * cam.up + light[2] * cam.back)
    sh = np.ones(len(idx), dtype=F)
    if shadows:
        ts = np.full(len(idx), 0.012, dtype=F)
        ph = np.full(len(idx), 1e9, dtype=F)
        live = np.arange(len(idx))
        o2 = P + nw * F(0.006)
        for _ in range(90):
            if not len(live):
                break
            dd = scene.dist(o2[live] + ts[live, None] * L)
            y = dd * dd / (2 * ph[live])
            pen = np.sqrt(np.maximum(dd * dd - y * y, 0)) / np.maximum(ts[live] - y, 1e-4)
            sh[live] = np.minimum(sh[live], (14 * pen).clip(0, 1))
            ph[live] = dd
            ts[live] += dd.clip(0.003, 0.05)
            live = live[(sh[live] > 0.01) & (ts[live] < 1.6)]
        sh = sh * sh * (3 - 2 * sh)

    def full(vals, fill=0, dtype=F):
        a = np.full(n, fill, dtype=dtype)
        a[idx] = vals
        return a.reshape(H, W)

    ncam = np.stack([nw @ cam.right, nw @ cam.up, nw @ cam.back], 1)
    return {
        "hit": hit.reshape(H, W),
        "depth": full(D - t[idx], -9.0),
        "nx": full(ncam[:, 0]), "ny": full(ncam[:, 1]), "nz": full(ncam[:, 2]),
        "mat": full(mat, 0, np.int8),
        "ao": full(ao, 1.0), "shadow": full(sh, 1.0),
        "light": np.array(light, dtype=F) / np.linalg.norm(light),
        "px_per_m": px_per_m, "half_w": half_w, "y_lo": y_lo, "y_hi": y_hi, "yaw": yaw, "pitch": pitch,
    }


# flat colours for previews and the GIF (RGB 0..1)
ALBEDO = {
    UNIFORM: (0.44, 0.47, 0.27), GEAR: (0.25, 0.29, 0.16), HELMET: (0.29, 0.33, 0.20),
    MASK: (0.07, 0.075, 0.085), SKIN: (0.78, 0.56, 0.43), BOOT: (0.22, 0.15, 0.10),
    GUN: (0.10, 0.11, 0.13), GLOVE: (0.09, 0.095, 0.10),
}


def luminance(buf: dict, ambient: float = 0.20, rim: float = 0.30) -> np.ndarray:
    """Light arriving at every pixel, before the material colour (about 0..1.5)."""
    L = buf["light"]
    nx, ny, nz = (buf[k].astype(F) for k in ("nx", "ny", "nz"))
    ao, sh = buf["ao"].astype(F), buf["shadow"].astype(F)
    diff = (nx * L[0] + ny * L[1] + nz * L[2]).clip(0, 1) * sh
    fres = (1 - nz.clip(0, 1)) ** 3
    # a soft fill from the right, so the dark side keeps some shape
    fill = (nx * 0.75 + ny * 0.1 + nz * 0.35).clip(0, 1) * 0.20
    return (ambient + fill) * ao + 1.05 * diff + rim * fres * ao


def shade(buf: dict, albedo: dict = ALBEDO, bg=(0.043, 0.059, 0.078), gamma: float = 2.0) -> np.ndarray:
    """Buffers -> RGB image (H, W, 3) in 0..1."""
    L = buf["light"]
    lum = luminance(buf)
    nx, ny, nz = (buf[k].astype(F) for k in ("nx", "ny", "nz"))
    half = np.array([L[0], L[1], L[2] + 1.0]) / np.linalg.norm([L[0], L[1], L[2] + 1.0])
    spec = (nx * half[0] + ny * half[1] + nz * half[2]).clip(0, 1) ** 24 * buf["shadow"].astype(F)
    img = np.zeros(buf["hit"].shape + (3,), dtype=F)
    for m, col in albedo.items():
        sel = buf["mat"] == m
        gloss = 0.35 if m in (GUN, BOOT, HELMET) else 0.08
        for c in range(3):
            img[..., c][sel] = col[c] * lum[sel] + gloss * spec[sel]
    img = img.clip(0, 1) ** (1 / gamma)
    if bg is not None:
        img[~buf["hit"]] = bg
    return img


if __name__ == "__main__":
    import sys
    import time
    from PIL import Image

    out = sys.argv[1] if len(sys.argv) > 1 else "soldier_preview.png"
    yaws = [float(a) for a in sys.argv[2:]] or [0, 45, 90, 135, 180, 225, 270, 315]
    scene = build_soldier()
    tiles = []
    for yaw in yaws:
        t0 = time.time()
        buf = render(scene, yaw, px_per_m=200)
        tiles.append((shade(buf) * 255).astype(np.uint8))
        print(f"yaw {yaw:5.1f}: {time.time() - t0:.1f}s, {buf['hit'].sum()} px hit", file=sys.stderr)
    cols = min(4, len(tiles))
    rows = math.ceil(len(tiles) / cols)
    h, w = tiles[0].shape[:2]
    sheet = Image.new("RGB", (cols * w, rows * h))
    for i, tl in enumerate(tiles):
        sheet.paste(Image.fromarray(tl), ((i % cols) * w, (i // cols) * h))
    sheet.save(out)
