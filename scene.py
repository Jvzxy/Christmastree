"""scene.py - the Christmas scene, built as a cloud of 3D points.

Every point has a position, a surface normal (for shading), a base colour and
an optional "twinkle" (amplitude / cycles-per-loop / phase).  The renderer
projects the points onto a character grid, exactly like the rose bouquet:
no meshes, just points + normals.

World units: the tree is ~4.2 units tall, y is up, the camera looks down -z.
"""
import math
import numpy as np

TAU = 2 * math.pi
GROUND_Y = -1.9
GROUND_R = 2.7

# (y_base, height, radius) of each tier of branches, bottom -> top
TIERS = [(-1.30, 1.50, 1.50), (-0.62, 1.40, 1.15), (0.00, 1.30, 0.88),
         (0.52, 1.20, 0.62), (0.98, 0.95, 0.38)]
LOBES = 8  # scalloped "branches" around each tier


# --------------------------------------------------------------- helpers
def cloud(pos, nrm, col, spec=0.0, amp=0.0, cyc=1, ph=0.0):
    """Pack arrays into a point-cloud dict (scalars are broadcast)."""
    pos = np.asarray(pos, np.float32)
    n = len(pos)
    nrm = np.asarray(nrm, np.float32)
    nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-6)

    def per_point(x):
        return np.broadcast_to(np.asarray(x, np.float32), (n,)).copy()

    return dict(
        pos=pos, nrm=nrm,
        col=np.broadcast_to(np.asarray(col, np.float32), (n, 3)).copy(),
        spec=per_point(spec), amp=per_point(amp),
        cyc=per_point(cyc), ph=per_point(ph),
    )


def merge(clouds):
    return {k: np.concatenate([c[k] for c in clouds]) for k in clouds[0]}


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], np.float32)


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], np.float32)


def unit_sphere(rng, n):
    u = rng.normal(size=(n, 3)).astype(np.float32)
    return u / np.linalg.norm(u, axis=1, keepdims=True)


# ------------------------------------------------------------------ tree
def tier_point(i, s, phi):
    """Point on tier i. s = 0 at the tip, 1 at the lower rim. Returns pos, normal."""
    yb, h, R = TIERS[i]
    lobe = 0.5 + 0.5 * np.cos(LOBES * phi + 1.7 * i)   # branch scallops
    r = R * s * (1 + 0.10 * lobe * s)
    y = yb + h * (1 - s) - 0.16 * lobe * s ** 2         # tips droop
    pos = np.stack([r * np.cos(phi), y, r * np.sin(phi)], -1)
    nrm = np.stack([h * np.cos(phi), np.full_like(phi, R), h * np.sin(phi)], -1)
    return pos, nrm


def envelope(y):
    """Outer radius of the tree at height y (used to wrap the garland)."""
    r = np.zeros_like(y)
    for yb, h, R in TIERS:
        s = np.clip((yb + h - y) / h, 0, 1)
        r = np.where((y >= yb - 0.15) & (y <= yb + h), np.maximum(r, R * s), r)
    return r


def make_tree(rng, ppu):
    parts = []
    for i, (yb, h, R) in enumerate(TIERS):
        area = math.pi * R * math.hypot(R, h)
        n = int(area * ppu)
        s = np.sqrt(rng.random(n)).astype(np.float32)
        phi = rng.uniform(0, TAU, n).astype(np.float32)
        pos, nrm = tier_point(i, s, phi)
        pos = pos + rng.normal(0, 0.012, pos.shape)
        nrm = nrm + rng.normal(0, 0.35, nrm.shape)          # needle roughness
        g = rng.random(n)
        col = np.stack([0.04 + 0.05 * g, 0.42 + 0.30 * g, 0.13 + 0.09 * g], -1)
        # the part of a tier just below the tier above it sits in shadow -> visible ledges
        s_vis = (yb + h - TIERS[i + 1][0]) / h if i + 1 < len(TIERS) else 0.0
        ao = 0.40 + 0.60 * np.clip((s - s_vis) / 0.45, 0, 1) ** 0.8
        col *= ao[:, None]
        c = cloud(pos, nrm, col, spec=0.04)
        frost = rng.random(n) < 0.035                       # tiny sparkling frost
        c["col"][frost] = (0.85, 0.93, 1.0)
        c["amp"][frost] = 0.9
        c["cyc"][frost] = rng.integers(2, 7, frost.sum())
        c["ph"][frost] = rng.uniform(0, TAU, frost.sum())
        parts.append(c)
    return merge(parts)


def make_trunk(rng, ppu):
    n = int(0.55 * 2 * math.pi * 0.17 * ppu)
    a = rng.uniform(0, TAU, n)
    y = rng.uniform(-1.85, -1.25, n)
    pos = np.stack([0.17 * np.cos(a), y, 0.17 * np.sin(a)], -1)
    nrm = np.stack([np.cos(a), np.zeros(n), np.sin(a)], -1)
    col = np.array([0.38, 0.19, 0.07]) * (0.7 + 0.5 * rng.random(n))[:, None]
    return cloud(pos, nrm, col, spec=0.02)


def make_garland(rng, ppu):
    """Golden string lights spiralling down the tree, with a chasing glow."""
    n = int(1.4 * ppu)
    u = rng.random(n)
    y = 1.78 - 2.85 * u + rng.normal(0, 0.02, n)
    r = envelope(y) * 1.1 + 0.12
    phi = 6.5 * TAU * u + rng.normal(0, 0.02, n)
    pos = np.stack([r * np.cos(phi), y, r * np.sin(phi)], -1)
    nrm = np.stack([np.cos(phi), 0.5 * np.ones(n), np.sin(phi)], -1)
    col = np.array([1.0, 0.78, 0.28]) * (0.85 + 0.3 * rng.random(n))[:, None]
    return cloud(pos, nrm, col, spec=0.5, amp=0.80, cyc=3, ph=-TAU * 10 * u)


ORN_COLORS = [(0.95, 0.10, 0.12), (1.0, 0.75, 0.20), (0.20, 0.45, 1.0),
              (0.85, 0.90, 1.0), (0.95, 0.25, 0.65)]


def make_ornaments(rng, ppu, count=30):
    areas = np.array([math.pi * R * math.hypot(R, h) for _, h, R in TIERS])
    parts, cycs, phs = [], [], []
    for _ in range(count):
        i = rng.choice(len(TIERS), p=areas / areas.sum())
        s = rng.uniform(0.5, 0.95)
        phi = rng.uniform(0, TAU)
        pos, nrm = tier_point(i, np.float32(s), np.float32(phi))
        nrm = nrm / np.linalg.norm(nrm)
        centre = pos + nrm * 0.09 + np.array([0, -0.08, 0])
        radius = 0.12
        n = max(40, int(4 * math.pi * radius ** 2 * ppu * 1.3))
        u = unit_sphere(rng, n)
        cyc, ph = int(rng.integers(1, 4)), rng.uniform(0, TAU)
        col = ORN_COLORS[rng.integers(len(ORN_COLORS))]
        parts.append(cloud(centre + radius * u, u, col, spec=0.9, amp=0.6, cyc=cyc, ph=ph))
        cycs.append(cyc)
        phs.append(ph)
    return merge(parts), np.array(cycs, np.float32), np.array(phs, np.float32)


def make_star(rng, ppu, centre=(0.0, 2.16, 0.0)):
    """Faceted 5-point star for the top of the tree."""
    Ro, Ri, depth = 0.24, 0.095, 0.07
    verts = []
    for k in range(5):
        a_out = math.pi / 2 + k * TAU / 5
        a_in = a_out + TAU / 10
        verts += [(Ro * math.cos(a_out), Ro * math.sin(a_out)),
                  (Ri * math.cos(a_in), Ri * math.sin(a_in))]
    n = int(0.22 * ppu * 2)
    tri = rng.integers(0, 10, n)
    side = rng.choice([-1.0, 1.0], n)
    a, b = rng.random(n), rng.random(n)
    flip = a + b > 1
    a[flip], b[flip] = 1 - a[flip], 1 - b[flip]
    v1 = np.array([verts[t] for t in range(10)])[tri]
    v2 = np.array([verts[(t + 1) % 10] for t in range(10)])[tri]
    xy = a[:, None] * v1 + b[:, None] * v2
    z = side * depth * (1 - a - b)                      # centre of the star is raised
    pos = np.column_stack([xy, z]) + np.array(centre)
    # facet normals: cross product of the two edges leaving the raised centre
    e1 = np.column_stack([v1, -side * depth])
    e2 = np.column_stack([v2, -side * depth])
    nrm = np.cross(e1, e2)
    nrm *= np.sign(nrm[:, 2] * side)[:, None]
    col = np.array([1.0, 0.86, 0.32]) * (0.9 + 0.2 * rng.random(n))[:, None]
    return cloud(pos, nrm, col, spec=0.8, amp=0.55, cyc=2, ph=0.0)


# ---------------------------------------------------------- ground, gifts
def make_ground(rng, ppu):
    n = int(math.pi * GROUND_R ** 2 * ppu * 0.5)
    phi = rng.uniform(0, TAU, n)
    u = np.sqrt(rng.random(n))
    edge = 1 + 0.06 * np.sin(3 * phi + 0.5) + 0.04 * np.sin(5 * phi + 2.0)
    r = GROUND_R * edge * u
    y = GROUND_Y + 0.20 * (1 - u ** 2) + rng.normal(0, 0.008, n)
    pos = np.stack([r * np.cos(phi), y, r * np.sin(phi)], -1)
    nrm = np.stack([0.5 * u * np.cos(phi), np.ones(n), 0.5 * u * np.sin(phi)], -1)
    nrm = nrm + rng.normal(0, 0.05, nrm.shape)
    col = np.array([0.80, 0.88, 1.00]) * (0.8 + 0.2 * rng.random(n))[:, None]
    col *= (1 - 0.5 * u ** 4)[:, None]
    c = cloud(pos, nrm, col, spec=0.05)
    sp = rng.random(n) < 0.05
    c["col"][sp] = (0.9, 0.95, 1.0)
    c["amp"][sp] = 0.9
    c["cyc"][sp] = rng.integers(2, 7, sp.sum())
    c["ph"][sp] = rng.uniform(0, TAU, sp.sum())
    return c


def make_box(rng, ppu, centre, size, yaw, body, ribbon):
    """A gift: box faces + crossed ribbon + a little bow."""
    w, h, d = size
    sz = np.array(size, np.float32)
    areas = np.array([h * d, h * d, w * d, w * d, w * h, w * h])
    n = int(areas.sum() * ppu)
    face = rng.choice(6, n, p=areas / areas.sum())
    axis, sign = face // 2, np.where(face % 2 == 0, 1.0, -1.0)
    p = (rng.random((n, 3)) - 0.5) * sz
    rows = np.arange(n)
    p[rows, axis] = sign * 0.5 * sz[axis]
    nrm = np.zeros((n, 3), np.float32)
    nrm[rows, axis] = sign
    band = 0.11 * min(w, d)
    rib = ((np.abs(p[:, 0]) < band) & (axis != 0)) | ((np.abs(p[:, 2]) < band) & (axis != 2))
    p = p + nrm * (0.012 * rib)[:, None]
    jitter = (0.85 + 0.3 * rng.random(n))[:, None]
    col = np.where(rib[:, None], np.array(ribbon), np.array(body)) * jitter
    ph0 = rng.uniform(0, TAU)
    box = cloud(p, nrm, col, spec=np.where(rib, 0.4, 0.15), amp=np.where(rib, 0.3, 0.0),
                cyc=2, ph=ph0)

    # bow on top: two tilted loops + a knot
    s = min(w, d)
    nb = max(30, int(0.5 * s ** 2 * ppu))
    bits = []
    for sx, tilt in ((-1, 0.6), (1, -0.6)):
        u = unit_sphere(rng, nb)
        radii = np.array([0.16 * s, 0.09 * s, 0.07 * s], np.float32)
        loc = (u * radii) @ rot_z(tilt).T + np.array([sx * 0.15 * s, h / 2 + 0.07 * s, 0])
        nn = (u / radii) @ rot_z(tilt).T
        bits.append(cloud(loc, nn, ribbon, spec=0.4, amp=0.3, cyc=2, ph=ph0))
    u = unit_sphere(rng, nb // 2)
    bits.append(cloud(u * 0.07 * s + np.array([0, h / 2 + 0.05 * s, 0]), u, ribbon,
                      spec=0.4, amp=0.3, cyc=2, ph=ph0))
    gift = merge([box] + bits)
    R = rot_y(yaw)
    gift["pos"] = gift["pos"] @ R.T + np.array(centre, np.float32)
    gift["nrm"] = gift["nrm"] @ R.T
    return gift


GIFTS = [  # angle, radius, (w, h, d), yaw, body, ribbon
    (0.35, 1.95, (0.80, 0.60, 0.70), 0.3, (0.85, 0.10, 0.12), (1.00, 0.82, 0.30)),
    (1.05, 2.15, (0.55, 0.45, 0.55), 0.9, (0.15, 0.40, 0.95), (0.95, 0.95, 1.00)),
    (1.85, 1.85, (0.70, 0.80, 0.60), 0.1, (0.10, 0.62, 0.35), (0.90, 0.15, 0.15)),
    (2.60, 2.10, (0.50, 0.40, 0.50), 0.6, (0.60, 0.28, 0.85), (1.00, 0.82, 0.30)),
    (3.40, 1.90, (0.90, 0.55, 0.65), 1.2, (0.92, 0.93, 1.00), (0.85, 0.10, 0.15)),
    (4.20, 2.15, (0.60, 0.65, 0.60), 0.4, (0.95, 0.65, 0.12), (0.85, 0.10, 0.15)),
    (5.10, 1.85, (0.45, 0.35, 0.45), 0.8, (0.15, 0.75, 0.80), (1.00, 0.95, 0.60)),
    (5.75, 2.10, (0.75, 0.50, 0.60), 0.2, (0.85, 0.10, 0.45), (0.95, 0.95, 1.00)),
]


def make_gifts(rng, ppu):
    parts = []
    for ang, rad, size, yaw, body, ribbon in GIFTS:
        x, z = rad * math.cos(ang), rad * math.sin(ang)
        ground = GROUND_Y + 0.20 * (1 - (rad / GROUND_R) ** 2) - 0.02
        parts.append(make_box(rng, ppu, (x, ground + size[1] / 2, z), size, yaw, body, ribbon))
    return merge(parts)


# --------------------------------------------------------------- the lot
def build_scene(ppu, seed=7):
    """ppu = points per square world-unit (the renderer scales this to the screen)."""
    rng = np.random.default_rng(seed)
    orn, orn_cyc, orn_ph = make_ornaments(rng, ppu)
    scene = merge([
        make_tree(rng, ppu), make_trunk(rng, ppu), make_garland(rng, ppu), orn,
        make_star(rng, ppu), make_ground(rng, ppu * 0.5), make_gifts(rng, ppu),
    ])
    scene["orn_cyc"], scene["orn_ph"] = orn_cyc, orn_ph
    scene["star"] = np.array([0.0, 2.16, 0.0], np.float32)
    return scene


def make_plaza(rng, ppu, half_w):
    """Faint snowy plaza that the visitors walk on. It is NOT part of the spinning turntable."""
    zlo, zhi = -3.6, 4.2
    n = int(2 * half_w * (zhi - zlo) * ppu * 0.035)
    x = rng.uniform(-half_w, half_w, n)
    z = rng.uniform(zlo, zhi, n)
    fade = np.exp(-(x / (0.85 * half_w)) ** 2) * np.exp(-((z - 0.3) / 3.0) ** 2)
    keep = fade > 0.12                                   # don't hide the stars behind invisible dots
    x, z, fade = x[keep], z[keep], fade[keep]
    n = len(x)
    pos = np.stack([x, GROUND_Y + rng.normal(0, 0.004, n), z], -1)
    nrm = np.stack([rng.normal(0, 0.05, n), np.ones(n), rng.normal(0, 0.05, n)], -1)
    col = np.array([0.26, 0.34, 0.55]) * (0.7 + 0.3 * rng.random(n))[:, None] * fade[:, None]
    c = cloud(pos, nrm, col, spec=0.0)
    sp = rng.random(n) < 0.04
    c["col"][sp] = np.array([0.8, 0.9, 1.0]) * fade[sp][:, None]
    c["amp"][sp] = 0.9
    c["cyc"][sp] = rng.integers(2, 7, sp.sum())
    c["ph"][sp] = rng.uniform(0, TAU, sp.sum())
    return c
