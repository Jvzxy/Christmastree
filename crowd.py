"""crowd.py - little ASCII people who stroll in from both sides of the screen, stop beside
the tree to take photos (with camera flashes), then turn around and wander off again.

Each person is a small articulated figure (head, torso, two legs with knees, two arms with
elbows) built from the same kind of shaded point cloud as the tree. Their pose is a pure
function of the time t, so everything loops seamlessly with the rest of the scene.

World frame: +x is screen-right, +y is up, +z is towards the viewer. Person-local frame
(before yaw): facing +x, +y up, +z is the person's right-hand side. Height is normalised to 1.
"""
import math

import numpy as np

from scene import GROUND_Y, TAU, rot_y

# ------------------------------------------------------------------ constants
SKIN, COAT, PANTS, HAIR, SHOE, HAT, SCARF, WHITE, PHONE = range(9)          # materials
BODY, THIGH_L, CALF_L, THIGH_R, CALF_R, UARM_L, FARM_L, UARM_R, FARM_R = range(9)  # rigid parts

HIP_Y, HIP_Z = 0.50, 0.05            # skeleton, person height = 1
THIGH, CALF = 0.245, 0.235
SHOULDER_Y, SHOULDER_Z = 0.82, 0.14
UARM, FARM = 0.17, 0.15
STRIDE = 0.82                         # one full gait cycle, in body heights
HSCALE = 1.5                          # world height of a 1.0 'adult' (tree is ~4.2 tall)
FLASH_WIDTH = 0.09                    # seconds

COATS = [(0.85, 0.12, 0.15), (0.15, 0.30, 0.78), (0.95, 0.75, 0.15), (0.12, 0.62, 0.55),
         (0.92, 0.92, 0.95), (0.90, 0.35, 0.62), (0.20, 0.58, 0.28), (0.50, 0.25, 0.75),
         (0.95, 0.50, 0.12), (0.30, 0.32, 0.38)]
PANTS_C = [(0.24, 0.32, 0.60), (0.34, 0.34, 0.42), (0.66, 0.54, 0.38), (0.32, 0.46, 0.74)]
SKINS = [(0.95, 0.76, 0.62), (0.80, 0.58, 0.42), (0.65, 0.44, 0.31), (0.50, 0.33, 0.24),
         (0.88, 0.66, 0.50)]
HAIRS = [(0.07, 0.06, 0.06), (0.28, 0.17, 0.10), (0.85, 0.70, 0.35), (0.72, 0.72, 0.75),
         (0.45, 0.20, 0.10)]
SPEC = {SKIN: 0.15, COAT: 0.12, PANTS: 0.08, HAIR: 0.25, SHOE: 0.2, HAT: 0.1,
        SCARF: 0.1, WHITE: 0.1, PHONE: 0.9}


def person(h, off, role, coat, pants=1, skin=1, hair=0, hat=None, long_hair=False, scarf=4):
    """Member of a group. off = (forward, sideways) in the group's frame.
    role: 'photo' (raises a phone and flashes), 'point', 'wave' or 'idle'."""
    return dict(h=h, off=off, role=role, coat=coat, pants=pants, skin=skin, hair=hair,
                hat=hat, long=long_hair, scarf=scarf)


# side: -1 walks in from the left, +1 from the right.  z = lane depth (+ is nearer the viewer),
# stop = distance of the stopping spot from the tree, t0 = start (fraction of the loop),
# dur = fractions of the loop spent walking in / standing / turning / walking out.
GROUPS = [
    dict(side=-1, z=1.9, stop=3.4, t0=0.00, dur=(0.14, 0.23, 0.04, 0.14), members=[      # young couple
        person(1.00, (0.0, 0.22), "photo", coat=0, pants=0, skin=1, hair=0, hat="santa"),
        person(0.93, (0.05, -0.22), "point", coat=3, pants=3, skin=2, hair=0, long_hair=True, scarf=0)]),
    dict(side=-1, z=-0.7, stop=4.5, t0=0.34, dur=(0.15, 0.24, 0.04, 0.15), members=[     # family of four
        person(1.04, (-0.10, 0.35), "photo", coat=1, pants=1, skin=1, hair=0),
        person(0.95, (-0.05, -0.20), "wave", coat=5, pants=0, skin=2, hair=1, long_hair=True, scarf=4),
        person(0.62, (0.45, 0.15), "point", coat=2, pants=3, skin=1, hair=0, hat="beanie"),
        person(0.55, (0.50, -0.25), "wave", coat=6, pants=0, skin=2, hair=0, hat="santa")]),
    dict(side=-1, z=-2.4, stop=3.9, t0=0.67, dur=(0.14, 0.24, 0.04, 0.14), members=[     # solo photographer
        person(0.98, (0.0, 0.0), "photo", coat=2, pants=1, skin=3, hair=0, hat="beanie", scarf=0)]),
    dict(side=1, z=1.3, stop=3.7, t0=0.17, dur=(0.14, 0.23, 0.04, 0.14), members=[       # friends
        person(1.02, (0.0, 0.45), "photo", coat=7, pants=3, skin=1, hair=0),
        person(0.97, (0.15, 0.0), "photo", coat=8, pants=1, skin=2, hair=1, long_hair=True),
        person(0.93, (-0.05, -0.45), "wave", coat=6, pants=0, skin=0, hair=4, hat="santa")]),
    dict(side=1, z=-1.2, stop=4.5, t0=0.50, dur=(0.15, 0.24, 0.04, 0.15), members=[      # older couple
        person(0.97, (0.0, 0.22), "photo", coat=4, pants=1, skin=0, hair=3, hat="santa"),
        person(0.91, (0.03, -0.22), "point", coat=9, pants=2, skin=4, hair=3, hat="santa", scarf=0)]),
    dict(side=1, z=-2.7, stop=3.5, t0=0.83, dur=(0.14, 0.24, 0.04, 0.14), members=[      # mum + 2 kids
        person(0.96, (-0.10, 0.0), "photo", coat=5, pants=1, skin=2, hair=0, long_hair=True),
        person(0.60, (0.40, 0.25), "point", coat=1, pants=3, skin=2, hair=0, hat="beanie"),
        person(0.52, (0.45, -0.25), "wave", coat=0, pants=0, skin=1, hair=0)]),
]


# ------------------------------------------------------------------- helpers
def rz(a):
    """Rotation about the lateral axis: a > 0 swings a hanging limb forward (+x)."""
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], np.float32)


def smooth(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


class _Geo:
    """Accumulates the surface points of one person."""

    def __init__(self, rng, ppu):
        self.rng, self.ppu = rng, ppu
        self.pts, self.nrm, self.mat, self.part = [], [], [], []

    def _add(self, pts, nrm, mat, part):
        n = len(pts)
        nrm = np.asarray(nrm, np.float32)
        nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-6)
        self.pts.append(np.asarray(pts, np.float32))
        self.nrm.append(nrm)
        self.mat.append(np.broadcast_to(np.asarray(mat), (n,)).astype(np.int8))
        self.part.append(np.full(n, part, np.int8))

    def ellipsoid(self, centre, radii, mat, part, keep=None):
        a, b, c = radii
        p = 1.6
        area = 4 * math.pi * (((a * b) ** p + (a * c) ** p + (b * c) ** p) / 3) ** (1 / p)
        n = max(10, int(area * self.ppu))
        u = self.rng.normal(size=(n, 3)).astype(np.float32)
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        pts = np.asarray(centre, np.float32) + u * np.asarray(radii, np.float32)
        nrm = u / np.asarray(radii, np.float32)
        if keep is not None:
            k = keep(pts)
            pts, nrm = pts[k], nrm[k]
        self._add(pts, nrm, mat(pts) if callable(mat) else mat, part)

    def tube(self, r0, r1, length, mat, part):
        """Limb segment hanging down from the origin (y: 0 -> -length)."""
        n = max(10, int(math.pi * (r0 + r1) * length * self.ppu))
        t = self.rng.random(n).astype(np.float32)
        a = self.rng.uniform(0, TAU, n).astype(np.float32)
        r = r0 + (r1 - r0) * t
        pts = np.stack([r * np.cos(a), -length * t, r * np.sin(a)], -1)
        nrm = np.stack([np.cos(a), np.full(n, (r0 - r1) / length, np.float32), np.sin(a)], -1)
        self._add(pts, nrm, mat, part)

    def cone(self, base, apex, radius, mat_fn, part):
        """Pointed hat."""
        base, apex = np.asarray(base, np.float32), np.asarray(apex, np.float32)
        axis = apex - base
        La = float(np.linalg.norm(axis))
        ua = axis / La
        v = np.array([ua[1], -ua[0], 0.0], np.float32)
        n = max(10, int(math.pi * radius * math.hypot(radius, La) * self.ppu))
        t = 1 - np.sqrt(self.rng.random(n)).astype(np.float32)
        phi = self.rng.uniform(0, TAU, n).astype(np.float32)
        r = radius * (1 - t)
        radial = np.cos(phi)[:, None] * v + np.sin(phi)[:, None] * np.array([0, 0, 1], np.float32)
        pts = base + t[:, None] * axis + r[:, None] * radial
        self._add(pts, radial + (radius / La) * ua, mat_fn(t), part)


class Person:
    def __init__(self, rng, ppu, spec, stop_seconds):
        self.s = spec["h"] * HSCALE
        self.off, self.role = spec["off"], spec["role"]
        self.ph0 = rng.uniform(0, TAU)
        self.yaw_off = rng.uniform(-0.12, 0.12)
        kid = spec["h"] < 0.75
        hat = spec["hat"]

        pal = np.zeros((9, 3), np.float32)
        pal[SKIN], pal[COAT], pal[PANTS] = SKINS[spec["skin"]], COATS[spec["coat"]], PANTS_C[spec["pants"]]
        pal[HAIR], pal[SHOE], pal[SCARF] = HAIRS[spec["hair"]], (0.08, 0.08, 0.10), COATS[spec["scarf"]]
        pal[HAT] = (0.85, 0.12, 0.15) if hat == "santa" else COATS[(spec["coat"] + 3) % len(COATS)]
        pal[WHITE], pal[PHONE] = (0.95, 0.95, 0.98), (0.75, 0.88, 1.0)

        g = _Geo(rng, ppu * self.s * self.s)
        for th, ca in ((THIGH_L, CALF_L), (THIGH_R, CALF_R)):               # legs + shoes
            g.tube(0.072, 0.058, THIGH, PANTS, th)
            g.tube(0.054, 0.042, CALF, PANTS, ca)
            g.ellipsoid((0.04, -CALF - 0.005, 0), (0.08, 0.036, 0.05), SHOE, ca)
        for ua, fa in ((UARM_L, FARM_L), (UARM_R, FARM_R)):                 # arms + hands
            g.tube(0.047, 0.040, UARM, COAT, ua)
            g.tube(0.040, 0.032, FARM, COAT, fa)
            g.ellipsoid((0, -FARM - 0.015, 0), (0.036, 0.042, 0.034), SKIN, fa)
        if self.role == "photo":                                            # the phone
            g.ellipsoid((0.04, -FARM - 0.02, 0), (0.016, 0.042, 0.03), PHONE, FARM_R)
        g.ellipsoid((0, 0.67, 0), (0.098, 0.20, 0.14), COAT, BODY)          # torso / coat
        g.ellipsoid((0.0, 0.86, 0), (0.07, 0.034, 0.09), SCARF, BODY)     # scarf
        g.ellipsoid((0.0, 0.89, 0), (0.03, 0.04, 0.03), SKIN, BODY)         # neck

        hs = 1.3 if kid else 1.0                                            # kids: bigger heads
        hc = np.array([0.005, 0.935 + (0.02 if kid else 0.0), 0.0], np.float32)
        hr = np.array([0.062, 0.07, 0.058], np.float32) * hs
        g.ellipsoid(hc, hr, lambda p: np.where((p[:, 1] - hc[1] > 0.012 * hs) |
                                               (p[:, 0] - hc[0] < -0.012 * hs), HAIR, SKIN), BODY)
        if spec["long"]:
            g.ellipsoid(hc + np.array([-0.045, -0.08, 0]) * hs, np.array([0.04, 0.11, 0.062]) * hs, HAIR, BODY)
        if hat == "santa":
            base = hc + np.array([0.0, 0.052, 0.0]) * hs
            apex = base + np.array([-0.075, 0.095, 0.0]) * hs
            g.cone(base, apex, 0.072 * hs, lambda t: np.where(t < 0.14, WHITE, HAT), BODY)
            g.ellipsoid(apex, (0.022 * hs,) * 3, WHITE, BODY)
        elif hat == "beanie":
            cc = hc + np.array([0.0, 0.018, 0.0]) * hs
            g.ellipsoid(cc, np.array([0.068, 0.062, 0.064]) * hs, HAT, BODY,
                        keep=lambda p: p[:, 1] - cc[1] > 0.01 * hs)
            g.ellipsoid(cc + np.array([0, 0.062, 0]) * hs, (0.02 * hs,) * 3, WHITE, BODY)

        self.pts, self.nrm = np.concatenate(g.pts), np.concatenate(g.nrm)
        self.mat, self.part = np.concatenate(g.mat).astype(int), np.concatenate(g.part).astype(int)
        jitter = (0.85 + 0.3 * rng.random(len(self.pts)))[:, None].astype(np.float32)
        self.col = pal[self.mat] * jitter
        self.spec = np.array([SPEC[m] for m in range(9)], np.float32)[self.mat]
        self.phone = self.mat == PHONE
        self.flash_t = ([stop_seconds * (0.16 + 0.27 * k) + rng.uniform(-0.04, 0.04) * stop_seconds
                         for k in range(3)] if self.role == "photo" else [])

    # ------------------------------------------------------------ one frame
    def world(self, g, st, t):
        s, m, ts = self.s, st["m"], st["ts"]
        f_tremor = max(1, round(1.5 * g.loop)) / g.loop             # whole cycles per loop
        f_wave = max(1, round(2.5 * g.loop)) / g.loop
        base = np.array([st["x"], GROUND_Y, g.z], np.float32) + \
            rot_y(st["psi"]) @ np.array([self.off[0], 0.0, self.off[1]], np.float32)
        Ry = rot_y(st["psi"] + self.yaw_off)
        p = TAU * st["dist"] / (STRIDE * s) + self.ph0

        # --- legs: swing opposite to each other, knees bend while the leg swings forward
        A = 0.55 * m
        thL, thR = A * math.sin(p), -A * math.sin(p)
        knL = -(0.9 * m * (0.5 + 0.5 * math.cos(p + 0.3)) ** 1.8 + 0.03)
        knR = -(0.9 * m * (0.5 + 0.5 * math.cos(p + math.pi + 0.3)) ** 1.8 + 0.03)

        # --- arms: swing with the walk, or hold the pose for this person's role
        sw = 0.44 * m * math.sin(p)
        aL, aR = -sw + 0.04, sw + 0.04
        fL = fR = 0.15 + 0.30 * m
        w = 0.0
        if ts >= 0:
            a0, a1 = {"photo": (0.10, 0.90), "point": (0.28, 0.70),
                      "wave": (0.35, 0.85), "idle": (9, 9)}[self.role]
            d = g.d[1]
            w = smooth((ts - a0 * d) / 0.45) * (1 - smooth((ts - a1 * d) / 0.45))
        if w > 0:
            if self.role == "photo":
                tr = 0.02 * math.sin(TAU * f_tremor * t + self.ph0)
                aL, fL = aL + (1.35 + tr - aL) * w, fL + (1.20 - fL) * w
                aR, fR = aR + (1.30 - tr - aR) * w, fR + (1.25 - fR) * w
            elif self.role == "point":
                aR, fR = aR + (2.35 - aR) * w, fR + (0.05 - fR) * w
            elif self.role == "wave":
                osc = math.sin(TAU * f_wave * t + self.ph0)
                aR, fR = aR + (2.50 + 0.15 * osc - aR) * w, fR + (0.5 + 0.6 * osc - fR) * w
        lean = -0.05 * m

        # --- chain the joints (person-local, height-1 coordinates)
        Rb = rz(-lean)
        piv = np.array([0, HIP_Y, 0], np.float32)
        tb = piv - Rb @ piv
        hipL, hipR = np.array([0, HIP_Y, -HIP_Z], np.float32), np.array([0, HIP_Y, HIP_Z], np.float32)
        shL = Rb @ np.array([0, SHOULDER_Y, -SHOULDER_Z], np.float32) + tb
        shR = Rb @ np.array([0, SHOULDER_Y, SHOULDER_Z], np.float32) + tb
        down = lambda L: np.array([0, -L, 0], np.float32)
        R = [Rb, rz(thL), rz(thL + knL), rz(thR), rz(thR + knR),
             rz(aL), rz(aL + fL), rz(aR), rz(aR + fR)]
        T = [tb, hipL, hipL + rz(thL) @ down(THIGH), hipR, hipR + rz(thR) @ down(THIGH),
             shL, shL + rz(aL) @ down(UARM), shR, shR + rz(aR) @ down(UARM)]
        Ra, Ta = np.stack(R), np.stack(T)

        Mn = np.einsum("ij,kjl->kil", Ry, Ra)                      # rotation only (for normals)
        Tw = s * (Ta @ Ry.T) + base
        pos = np.einsum("nij,nj->ni", (s * Mn)[self.part], self.pts) + Tw[self.part]
        nrm = np.einsum("nij,nj->ni", Mn[self.part], self.nrm)

        f = 0.0
        if self.flash_t and ts >= 0:
            f = min(1.0, sum(math.exp(-((ts - ft) / FLASH_WIDTH) ** 2) for ft in self.flash_t))
        emis = self.phone * (0.10 + 0.25 * w + 0.90 * f)
        phone = pos[self.phone].mean(axis=0) if f > 0.05 else None
        return pos, nrm, emis.astype(np.float32), phone, f


class Group:
    def __init__(self, rng, ppu, loop, half_world, spec, cam=16.0):
        self.z = spec["z"]
        side = spec["side"]
        f = cam / (cam - self.z)                                    # perspective scale of this lane
        self.xo = side * (half_world / f + 1.0)                     # just beyond the screen edge
        self.xs = side * min(spec["stop"], 0.8 * half_world)
        self.d = [f * loop for f in spec["dur"]]                    # seconds: in, stand, turn, out
        self.t0 = spec["t0"] * loop
        self.loop = loop
        self.psi_in = 0.0 if side < 0 else math.pi
        self.psi_out = math.pi - self.psi_in
        self.people = [Person(rng, ppu, m, self.d[1]) for m in spec["members"]]
        self.col = np.concatenate([p.col for p in self.people])
        self.spec = np.concatenate([p.spec for p in self.people])

    def state(self, t):
        tau = (t - self.t0) % self.loop
        din, dst, dtu, dou = self.d
        xo, xs = self.xo, self.xs
        D = abs(xs - xo)
        if tau < din:
            u = tau / din
            x = xo + (xs - xo) * smooth(u)
            return dict(mode="in", x=x, psi=self.psi_in, dist=abs(x - xo), ts=-1.0,
                        m=min(1.0, D * 6 * u * (1 - u) / din / 0.25))
        tau -= din
        if tau < dst:
            return dict(mode="stand", x=xs, psi=self.psi_in, dist=D, ts=tau, m=0.0)
        tau -= dst
        if tau < dtu:
            psi = self.psi_in + (self.psi_out - self.psi_in) * smooth(tau / dtu)
            return dict(mode="turn", x=xs, psi=psi, dist=D, ts=-1.0, m=0.0)
        tau -= dtu
        if tau < dou:
            u = tau / dou
            x = xs + (xo - xs) * smooth(u)
            return dict(mode="out", x=x, psi=self.psi_out, dist=D + abs(x - xs), ts=-1.0,
                        m=min(1.0, D * 6 * u * (1 - u) / dou / 0.25))
        return dict(mode="gone")


class Crowd:
    def __init__(self, ppu, loop, half_world, seed=7):
        rng = np.random.default_rng(seed + 11)
        self.loop = loop
        self.groups = [Group(rng, ppu, loop, half_world, g) for g in GROUPS]
        self.n_people = sum(len(g.people) for g in self.groups)
        self.flash_abs = sorted((g.t0 + g.d[0] + ft) % loop
                                for g in self.groups for p in g.people for ft in p.flash_t)
        self.flashes = []                                          # [(world position, intensity)]

    def cloud(self, t):
        """All visible people at time t as a point cloud (world coordinates)."""
        pos, nrm, emis, col, spec = [], [], [], [], []
        self.flashes = []
        for g in self.groups:
            st = g.state(t)
            if st["mode"] == "gone":
                continue
            for p in g.people:
                P, N, E, phone, f = p.world(g, st, t)
                pos.append(P)
                nrm.append(N)
                emis.append(E)
                if phone is not None:
                    self.flashes.append((phone, f))
            col.append(g.col)
            spec.append(g.spec)
        if not pos:
            z = np.zeros((0, 3), np.float32)
            return dict(pos=z, nrm=z, emis=np.zeros(0, np.float32), col=z, spec=np.zeros(0, np.float32))
        return dict(pos=np.concatenate(pos), nrm=np.concatenate(nrm), emis=np.concatenate(emis),
                    col=np.concatenate(col), spec=np.concatenate(spec))

    def photos(self, t):
        """Pictures taken since the loop started (resets together with the on-screen timer)."""
        tl = t % self.loop
        return sum(1 for a in self.flash_abs if a <= tl)
