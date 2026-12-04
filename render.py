"""render.py - turns the 3D point cloud into a glowing, coloured ASCII frame.

Pipeline for one frame at time t:
  1. rotate the points (turntable spin + a slight look-down tilt)
  2. project onto a grid of character cells, keep the nearest point per cell
  3. shade it (diffuse + rim + specular + twinkle) -> glyph from RAMP + colour
  4. add background stars, falling snow, the star flare and the HUD text
  5. stamp glyph bitmaps into pixels and add a soft bloom

Everything is a pure function of t and repeats every `loop` seconds, so GIF /
MP4 exports loop seamlessly.
"""
import datetime
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from crowd import Crowd
from scene import GIFTS, TAU, build_scene, make_plaza

# sparse -> dense (the classic ASCII-art brightness ramp)
RAMP = ".'`^\",:;Il!i><~+_-?][}{1)(|\\/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$"
BG = np.array([4, 6, 12], np.int16)

HERE = os.path.dirname(os.path.abspath(__file__))
FONT_CANDIDATES = [
    os.path.join(HERE, "fonts", "DejaVuSansMono-Bold.ttf"),   # bundled: same look everywhere
    "C:/Windows/Fonts/consolab.ttf",
    "/System/Library/Fonts/Menlo.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
]


def load_font(path, size):
    for p in ([path] if path else []) + FONT_CANDIDATES:
        if p and os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                pass
    return ImageFont.load_default()


def blur(a, sigma):
    """Separable gaussian blur of an (rows, cols, 3) float array."""
    r = int(3 * sigma) + 1
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    for axis in (0, 1):
        pad = [(0, 0)] * a.ndim
        pad[axis] = (r, r)
        p = np.pad(a, pad)
        out = np.zeros_like(a)
        for i, w in enumerate(k):
            sl = [slice(None)] * a.ndim
            sl[axis] = slice(i, i + a.shape[axis])
            out += w * p[tuple(sl)]
        a = out
    return a


def days_to_christmas():
    today = datetime.date.today()
    xmas = datetime.date(today.year, 12, 25)
    if today > xmas:
        xmas = datetime.date(today.year + 1, 12, 25)
    return (xmas - today).days


# ------------------------------------------------------------------- sky
class Sky:
    """Twinkling stars + falling snow, all analytic in t (so they loop)."""

    def __init__(self, rows, cols, loop, rng):
        self.rows, self.cols, self.loop = rows, cols, loop
        n = int(rows * cols * 0.012)
        self.s_r = rng.integers(0, rows, n)
        self.s_c = rng.integers(0, cols, n)
        self.s_m = rng.integers(2, 8, n)
        self.s_ph = rng.uniform(0, TAU, n)
        self.s_kind = rng.choice(3, n, p=[0.6, 0.25, 0.15])        # '.', '+', '*'

        # a few big sparkles (cross-shaped), kept away from the middle of the screen
        sp = []
        while len(sp) < 7:
            r, c = rng.integers(2, rows - 2), rng.integers(4, cols - 4)
            in_hud = r < 10 and (c < 62 or c > cols - 24)                # keep the text corners clear
            if not in_hud and (abs(c - cols / 2) > cols * 0.24 or r < rows * 0.12):
                sp.append((r, c, int(rng.integers(2, 6)), rng.uniform(0, TAU)))
        self.sparkles = sp

        self.n_snow = int(rows * cols * 0.014)
        n = self.n_snow
        self.layer = rng.choice(3, n, p=[0.45, 0.35, 0.20])         # far / mid / near
        self.f_y0 = rng.uniform(0, rows, n)
        self.f_x0 = rng.uniform(0, cols, n)
        self.f_k = np.array([2, 3, 5])[self.layer]                  # screens fallen per loop
        self.f_j = rng.integers(2, 6, n)                            # sway cycles per loop
        self.f_amp = rng.uniform(1.0, 4.0, n)
        self.f_ph = rng.uniform(0, TAU, n)

    def stars(self, t, put):
        glyphs = ".+*"
        b = 0.25 + 0.75 * (0.5 + 0.5 * np.sin(TAU * self.s_m * t / self.loop + self.s_ph))
        for kind in range(3):
            m = self.s_kind == kind
            base = np.array([(120, 135, 175), (150, 165, 210), (215, 215, 235)][kind], np.float32)
            put(self.s_r[m], self.s_c[m], glyphs[kind], base * b[m, None])
        for r, c, m, ph in self.sparkles:                         # '-' '|' '/' '\' crosses
            b = 0.5 + 0.5 * np.sin(TAU * m * t / self.loop + ph)
            L = 1 + int(round(2 * b))
            col = np.array([200, 215, 255], np.float32)
            put([r], [c], "+", col * (0.4 + 0.6 * b))
            for k in range(1, L + 1):
                f = (1 - (k - 1) / (L + 1)) * (0.3 + 0.7 * b)
                put([r - k, r + k], [c, c], "|", col * f)
                put([r, r], [c - 2 * k, c + 2 * k], "-", col * f)

    def snow(self, t, layer, put):
        m = self.layer == layer
        y = (self.f_y0[m] + self.f_k[m] * self.rows * t / self.loop) % self.rows
        x = self.f_x0[m] + self.f_amp[m] * np.sin(TAU * self.f_j[m] * t / self.loop + self.f_ph[m])
        col = np.array([(105, 120, 160), (170, 185, 220), (235, 240, 255)][layer], np.float32)
        put(y.astype(int), np.round(x).astype(int) % self.cols, ".+*"[layer], col)


# --------------------------------------------------------------- renderer
class Renderer:
    def __init__(self, width, height, font_size=None, font_path=None, seed=7,
                 caption="@jvzxy.ascii", loop=24.0, shift=0.0, hud=True, tilt=0.22, people=True):
        self.W, self.H, self.loop, self.tilt = int(width), int(height), float(loop), tilt
        self.caption, self.hud_on = caption, hud

        # ---- font + glyph atlas
        fs = font_size or max(9, round(self.H / 72))
        font = load_font(font_path, fs)
        self.cw = max(4, int(round(font.getlength("M"))))
        asc, desc = font.getmetrics()
        self.ch = asc + desc
        self.cols, self.rows = self.W // self.cw, self.H // self.ch
        self.ox = (self.W - self.cols * self.cw) // 2
        self.oy = (self.H - self.rows * self.ch) // 2

        chars = [chr(i) for i in range(32, 127)]
        self.cmap = {c: i for i, c in enumerate(chars)}               # 0 = blank
        self.atlas = np.zeros((len(chars), self.ch, self.cw), np.float32)
        for i, c in enumerate(chars[1:], 1):
            img = Image.new("L", (self.cw, self.ch), 0)
            ImageDraw.Draw(img).text((0, 0), c, font=font, fill=255)
            self.atlas[i] = np.asarray(img) / 255.0
        self.ink = np.clip(self.atlas.mean(axis=(1, 2)) * 3.0, 0, 1)
        self.ramp = np.array([self.cmap[c] for c in RAMP])
        self.ramp_people = np.array([self.cmap[c] for c in ":;+=ox*#%&8B@"])   # solid, clean glyphs for people

        # ---- camera: auto-fit the whole scene (tree + ground + gifts + the people's lanes)
        self.cam = 16.0
        self.Mt = self._matrix(0.0)                                   # tilt only (no turntable spin)
        probe = build_scene(ppu=25.0, seed=seed)["pos"]
        ys, xs = [], []
        for a in (0.0, 0.8, 1.6, 2.4):
            p = probe @ self._matrix(a * self.loop / TAU).T
            f = self.cam / (self.cam - p[:, 2])
            ys += [(p[:, 1] * f).min(), (p[:, 1] * f).max()]
            xs.append(np.abs(p[:, 0] * f).max())
        if people:                                                    # reserve room for the visitors
            lanes = np.array([(x, y, z) for x in (-4.7, 4.7) for y in (-1.9, -0.4) for z in (-2.7, 1.9)],
                             np.float32) @ self.Mt.T
            f = self.cam / (self.cam - lanes[:, 2])
            ys += [(lanes[:, 1] * f).min(), (lanes[:, 1] * f).max()]
            xs.append(np.abs(lanes[:, 0] * f).max() + 0.3)
        lo, hi, half_w = min(ys), max(ys), max(xs)
        k = self.ch / self.cw                                         # cells are taller than wide
        self.scale_r = min(0.80 * self.rows / (hi - lo), 0.46 * self.cols / (half_w * k))
        self.scale_c = self.scale_r * k
        self.cx = self.cols * (0.5 + shift)
        self.cy = self.rows * 0.5 + 0.5 * (hi + lo) * self.scale_r

        # ---- scene, plaza, people, sky
        cells_per_unit2 = self.scale_r * self.scale_c
        half_world = 0.5 * self.cols / self.scale_c
        self.scene = build_scene(ppu=5.0 * cells_per_unit2, seed=seed)
        plaza = make_plaza(np.random.default_rng(seed + 5), 5.0 * cells_per_unit2, half_world * 1.3)
        if not people:
            plaza = {k: v[:0] for k, v in plaza.items()}
        self.floor = plaza
        self.floor_pos, self.floor_nrm = plaza["pos"] @ self.Mt.T, plaza["nrm"] @ self.Mt.T
        self.crowd = Crowd(4.0 * cells_per_unit2, self.loop, half_world, seed) if people else None
        self.sky = Sky(self.rows, self.cols, self.loop, np.random.default_rng(seed + 1))
        self.dither = np.random.default_rng(seed + 2).random((self.rows, self.cols, 3)).astype(np.float32)
        l1 = np.array([-0.65, 0.50, 0.55], np.float32)
        l2 = np.array([0.70, 0.20, -0.68], np.float32)
        self.l1, self.l2 = l1 / np.linalg.norm(l1), l2 / np.linalg.norm(l2)
        half = l1 / np.linalg.norm(l1) + np.array([0, 0, 1], np.float32)
        self.half = half / np.linalg.norm(half)

    # ------------------------------------------------------------ helpers
    def _matrix(self, t):
        a, b = TAU * t / self.loop, self.tilt
        ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]], np.float32)
        rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]], np.float32)
        return rx @ ry

    def _project(self, p):
        f = self.cam / (self.cam - p[:, 2])
        col = np.round(self.cx + p[:, 0] * f * self.scale_c).astype(int)
        row = np.round(self.cy - p[:, 1] * f * self.scale_r).astype(int)
        return row, col

    def _put_factory(self, ci, cc):
        def put(rr, c_, glyph, color):
            rr, c_ = np.asarray(rr, int), np.asarray(c_, int)
            ok = (rr >= 0) & (rr < self.rows) & (c_ >= 0) & (c_ < self.cols)
            ci[rr[ok], c_[ok]] = self.cmap[glyph]
            col = np.asarray(color, np.float32)
            cc[rr[ok], c_[ok]] = col[ok] if col.ndim == 2 else col
        return put

    def _text(self, ci, cc, r, c, text, color):
        for k, ch in enumerate(text):
            if ch != " " and 0 <= r < self.rows and 0 <= c + k < self.cols:
                ci[r, c + k] = self.cmap.get(ch, self.cmap["?"])
                cc[r, c + k] = color

    # --------------------------------------------------------------- frame
    def cells(self, t):
        """Return (glyph index grid, colour grid) for time t."""
        S = self.scene
        ci = np.zeros((self.rows, self.cols), np.int32)
        cc = np.zeros((self.rows, self.cols, 3), np.float32)
        put = self._put_factory(ci, cc)

        # background
        self.sky.stars(t, put)
        self.sky.snow(t, 0, put)
        self.sky.snow(t, 1, put)

        # --- 3D: the turntable scene (spins), the plaza and the people (fixed to the room)
        M = self._matrix(t)
        n_s = S["nrm"] @ M.T
        p_s = S["pos"] @ M.T
        if self.crowd is not None:
            cl = self.crowd.cloud(t)
            p_c, n_c = cl["pos"] @ self.Mt.T, cl["nrm"] @ self.Mt.T
        else:
            p_c = n_c = np.zeros((0, 3), np.float32)
        Ns, Nf = len(p_s), len(self.floor_pos)
        pos = np.concatenate([p_s, self.floor_pos, p_c])
        facing = np.concatenate([n_s[:, 2] > -0.3, np.ones(Nf, bool), n_c[:, 2] > -0.3])  # drop back faces

        row, col = self._project(pos)
        ok = facing & (row >= 0) & (row < self.rows) & (col >= 0) & (col < self.cols)
        ids = np.nonzero(ok)[0]
        cell = row[ids] * self.cols + col[ids]
        z = pos[ids, 2].astype(np.float64)
        order = np.argsort(cell + (z.max() - z) / (z.max() - z.min() + 1e-6) * 0.999)   # nearest first
        cs = cell[order]
        first = np.ones(len(cs), bool)
        first[1:] = cs[1:] != cs[:-1]
        sel = ids[order[first]]                                       # one point per cell

        # --- shade the surviving points (tree / plaza / people share one routine)
        tw = lambda cyc, ph: 0.5 + 0.5 * np.sin(TAU * cyc * t / self.loop + ph)
        i = sel[sel < Ns]
        self._paint(ci, cc, row[i], col[i], n_s[i], S["spec"][i], S["amp"][i] * tw(S["cyc"][i], S["ph"][i]),
                    S["col"][i], pos[i, 2])
        i = sel[(sel >= Ns) & (sel < Ns + Nf)]
        j = i - Ns
        F = self.floor
        self._paint(ci, cc, row[i], col[i], self.floor_nrm[j], F["spec"][j], F["amp"][j] * tw(F["cyc"][j], F["ph"][j]),
                    F["col"][j], pos[i, 2], lum_k=0.12)
        if self.crowd is not None:
            i = sel[sel >= Ns + Nf]
            j = i - Ns - Nf
            if len(i):
                self._paint(ci, cc, row[i], col[i], n_c[j], cl["spec"][j], cl["emis"][j], cl["col"][j], pos[i, 2],
                            ramp=self.ramp_people, amb=0.34)

        # --- star flare on top of the tree
        sp = S["star"] @ M.T
        sr, sc = self._project(sp[None, :])
        self._flare(ci, put, int(sr[0]), int(sc[0]), t)

        # --- camera flashes
        if self.crowd is not None:
            for wp, f in self.crowd.flashes:
                fr, fc = self._project((wp @ self.Mt.T)[None, :])
                self._cross(ci, put, int(fr[0]), int(fc[0]), f)

        # foreground snow + text
        self.sky.snow(t, 2, put)
        if self.hud_on:
            self._hud(ci, cc, t)
        return ci, cc

    def _paint(self, ci, cc, r, c, n, spec, e, base, z, lum_k=1.0, ramp=None, amb=0.06):
        """Shade points (diffuse + rim + specular + emission) and write glyph + colour per cell."""
        if len(r) == 0:
            return
        diff = np.clip(n @ self.l1, 0, 1)
        rim = np.clip(n @ self.l2, 0, 1)
        sp = np.clip(n @ self.half, 0, 1) ** 24 * spec
        lum = np.clip(amb + 0.80 * diff + 0.28 * rim + sp + 0.7 * e, 0, 1) * lum_k
        fog = np.clip(0.8 + 0.25 * z / 2.0, 0.55, 1.0)[:, None]
        color = base * (0.35 + 1.00 * lum[:, None]) * fog
        color += e[:, None] * (0.50 * base + 0.10)                   # emission pushes towards white
        ramp = self.ramp if ramp is None else ramp
        ci[r, c] = ramp[(lum * (len(ramp) - 1)).astype(int)]
        cc[r, c] = np.clip(color, 0, 1) * 255

    def _cross(self, ci, put, r0, c0, f):
        """Little white starburst for a camera flash."""
        if f < 0.12:
            return
        col = np.array([255, 255, 255], np.float32)
        put([r0], [c0], "*", col)
        L = 1 + int(round(2 * f))
        for k in range(1, L + 1):
            b = f * (1 - (k - 1) / (L + 1))
            for (rr, cc_, g) in ((r0 - k, c0, "|"), (r0 + k, c0, "|"),
                                 (r0, c0 - 2 * k, "-"), (r0, c0 + 2 * k, "-")):
                if 0 <= rr < self.rows and 0 <= cc_ < self.cols and ci[rr, cc_] == 0:
                    put([rr], [cc_], g, col * b)

    def _flare(self, ci, put, r0, c0, t):
        b = 0.5 + 0.5 * np.sin(TAU * 6 * t / self.loop)
        L = 2 + int(round(5 * b))
        col = np.array([255, 235, 170], np.float32)
        for k in range(1, L + 1):
            f = (1 - (k - 1) / (L + 1)) * (0.35 + 0.65 * b)
            for (rr, cc_, g) in ((r0 - k, c0, "|"), (r0 + k, c0, "|"),
                                 (r0, c0 - 2 * k, "-"), (r0, c0 + 2 * k, "-")):
                if 0 <= rr < self.rows and 0 <= cc_ < self.cols and ci[rr, cc_] == 0:
                    put([rr], [cc_], g, col * f)
            if k <= L // 2 + 1:
                for (rr, cc_, g) in ((r0 - k, c0 + 2 * k, "/"), (r0 - k, c0 - 2 * k, "\\"),
                                     (r0 + k, c0 + 2 * k, "\\"), (r0 + k, c0 - 2 * k, "/")):
                    if 0 <= rr < self.rows and 0 <= cc_ < self.cols and ci[rr, cc_] == 0:
                        put([rr], [cc_], g, col * f * 0.7)

    def _hud(self, ci, cc, t):
        S, dim = self.scene, (95, 105, 125)
        on = int(((0.5 + 0.5 * np.sin(TAU * S["orn_cyc"] * t / self.loop + S["orn_ph"])) > 0.55).sum())
        d = days_to_christmas()
        left, r0 = 4, 3
        self._text(ci, cc, r0, left, self.caption, (150, 162, 190))
        self._text(ci, cc, r0 + 2, left, f"lights on {on:2d}/{len(S['orn_cyc'])}    "
                                         f"snowflakes {self.sky.n_snow}", dim)
        extra = ""
        if self.crowd is not None:
            extra = f"    people {self.crowd.n_people}    photos taken {self.crowd.photos(t)}"
        self._text(ci, cc, r0 + 3, left, f"gifts {len(GIFTS)}{extra}", dim)
        self._text(ci, cc, r0 + 4, left, "merry christmas!" if d == 0 else f"{d} days to christmas", dim)
        timer = f"t {t % self.loop:05.2f}s"
        c = self.cols - len(timer) - 4
        self._text(ci, cc, 3, c, timer, (150, 162, 190))
        self._text(ci, cc, 3, c - 2, "*", (235, 70, 70) if int(t * 2) % 2 == 0 else (110, 40, 40))

    # -------------------------------------------------------------- pixels
    def render_image(self, t):
        """Full frame as a PIL RGB image."""
        ci, cc = self.cells(t)
        rows, cols, ch, cw = self.rows, self.cols, self.ch, self.cw
        size = (cols * cw, rows * ch)

        # 1) soft bloom + background: blurred at cell resolution (+ a fixed dither so the
        #    8-bit steps don't show), then smoothly upscaled to full size
        src = cc * self.ink[ci][..., None]
        small = blur(src, 1.1) * 0.30 + blur(src, 5.0) * 0.80 + BG + self.dither
        glow = Image.fromarray(np.clip(small, 0, 255).astype(np.uint8)).resize(size, Image.BILINEAR)
        frame = np.array(glow)                                       # writable copy
        view = frame.reshape(rows, ch, cols, cw, 3)                  # same memory, cell-addressable

        # 2) stamp the glyphs, only into the cells that have one
        ys, xs = np.nonzero(ci)
        tiles = self.atlas[ci[ys, xs]][..., None] * np.clip(cc[ys, xs], 0, 255)[:, None, None, :]
        view[ys, :, xs] = np.minimum(view[ys, :, xs] + tiles, 255).astype(np.uint8)

        out = Image.fromarray(frame)
        if size != (self.W, self.H):
            canvas = Image.new("RGB", (self.W, self.H), tuple(int(v) for v in BG))
            canvas.paste(out, (self.ox, self.oy))
            out = canvas
        return out

    def render(self, t):
        """Same frame as an (H, W, 3) uint8 numpy array."""
        return np.asarray(self.render_image(t))
