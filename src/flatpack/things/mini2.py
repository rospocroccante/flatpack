"""DJI Mini 2 and its RC-N1 remote as line-art parts, in millimetres.

Shape measured on the drawings of the DJI manual: the top view of page 7 is to scale (213 mm between opposite motors)
and gives x and y, the views of page 8 and of the quick start cover give z. The remote comes from the front view of
page 7 of the quick start guide, scaled to 150 mm of width.

Drone: stands on z = 0, middle of the body at x = y = 0, the camera looks along +x, +y is its left side.
Remote: x right, y up towards the phone, z out of the face, origin in the middle of the face.
"""
import functools
import math

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from shapely.geometry import Polygon

from ..lineart import Part, mesh, rotate, translate
from .shapes import W, box, cyl

# ---- places on the drone

MOTORS = {'front_left': (44.3, 87.8), 'front_right': (44.3, -87.8), 'rear_left': (-80.7, 84.7), 'rear_right': (-80.7, -84.7)}
BELL_TOP = {'front': 49.7, 'rear': 23.9}
MARKED = ('front_right', 'rear_left')                    # motors whose arm carries the line
TURN = {'front_left': 62, 'front_right': 22, 'rear_left': 100, 'rear_right': -52}      # how the open blades stand, degrees
CAMERA = (56.0, -3.2, 15.0)
USB = (-65.8, 9.1, 11.2)            # back, under the battery door, left half
CARD = (-65.8, -4.7, 11.4)          # back, beside the USB-C port, right half
POWER = (6.2, 7.7, 4.2)             # on the underside
POWER_LIGHTS = (5.5, -8.2, 4.2)     # underside, in a row with the button
STATUS_LIGHT = (-65.6, -0.5, 6.9)   # back, under the ports

# ---- places on the remote

STICK_LEFT = (-45.8, 28.1, 21.0)
STICK_RIGHT = (45.8, 28.1, 21.0)
MODE_SWITCH = (0.0, -0.4, 1.8)
MODE_C, MODE_N, MODE_S = (-6.6, 7.2, 0.0), (0.0, 7.2, 0.0), (6.6, 7.2, 0.0)      # where the letters go
PAUSE = (-26.0, -0.4, 1.0)          # left of the switch, also return to home
RC_POWER = (25.6, -0.6, 1.0)        # right of the switch
RC_LIGHTS = (0.0, -22.4, 0.0)
PHONE = (146.7, 71.5, 7.4)          # iPhone 12
PHONE_MIDDLE = (0.0, 88.3)
PHONE_FACE = -5.0
PHONE_SCREEN = tuple((x, PHONE_MIDDLE[1] + y, PHONE_FACE) for x, y in ((-69.9, 32.3), (69.9, 32.3), (69.9, -32.3), (-69.9, -32.3)))


# ---- meshes made by hand: they decide which lines the engine draws

def _part(name, tone, *pieces):
    """One part from several meshes: the lines between them are thin, the thick outline goes round them all."""
    at = np.cumsum([0] + [len(v) for v, t in pieces])
    v = np.concatenate([np.asarray(v, float).reshape(-1, 3) for v, t in pieces])
    t = np.concatenate([np.asarray(t, int).reshape(-1, 3) + k for (v, t), k in zip(pieces, at)])
    return Part.raw(v, t, tone, name)


def _solid(shape, tol=.05):
    return mesh(shape, tol, .16)


def _skin(rows, lines=(), cuts=()):
    """Closed shell through rows of points, each row a ring. `lines` are columns, `cuts` rows, drawn even where the surface is flat."""
    r = np.asarray(rows, float)
    m, n = r.shape[:2]
    ids, v, t = {}, [], []

    def at(i, j, a, b):
        p = r[i, j % n]
        key = (*np.round(p, 3), a if j % n in lines else 0, b if i in cuts else 0)
        if key not in ids:
            ids[key] = len(v)
            v.append(p)
        return ids[key]

    for i in range(m - 1):
        for j in range(n):
            a, b, c, d = at(i, j, 1, 1), at(i, j + 1, 2, 1), at(i + 1, j + 1, 2, 2), at(i + 1, j, 1, 2)
            if np.linalg.norm(v[a] - v[c]) <= np.linalg.norm(v[b] - v[d]):
                t += [(a, b, c), (a, c, d)]
            else:
                t += [(a, b, d), (b, c, d)]
    for i, side in ((0, 1), (m - 1, 2)):
        mid = len(v)
        v.append(r[i].mean(0))
        ring = [at(i, j, 0, side) for j in range(n)]
        t += [(mid, ring[(j + 1) % n], ring[j]) if i == 0 else (mid, ring[j], ring[(j + 1) % n]) for j in range(n)]
    v, t = np.array(v), np.array([f for f in t if len(set(f)) == 3])
    if np.einsum('ij,ij->i', v[t[:, 0]], np.cross(v[t[:, 1]], v[t[:, 2]])).sum() < 0:
        t = t[:, ::-1]
    return v, t


def _flip(piece):
    """The same mesh on the other side of the drone."""
    v, t = piece
    return v * [1, -1, 1], t[:, ::-1]


def _strokes(lines, normal):
    """Thin lines on a face that looks along `normal`: slivers of triangles, all edge and no surface."""
    n, v, t = np.asarray(normal, float) / np.linalg.norm(normal), [], []
    for line in lines:
        p = np.asarray(line, float)
        for a, b in zip(p[:-1], p[1:]):
            if np.linalg.norm(b - a) > 1e-6:
                k, c = len(v), (a + b) / 2 + np.cross(n, (b - a) / np.linalg.norm(b - a)) * .01
                v += [a, b, c, 2 * c - (a + b) / 2]
                t += [(k, k + 1, k + 2)] + [(k + 1, k + 3, k + 2), (k, k + 2, k + 3)] * 2
    return np.array(v), np.array(t)


def _ink(shapes, name, tone='black'):
    """Flat print without outline. Shapes are convex, anticlockwise from outside."""
    v, t = [], []
    for s in shapes:
        t += [(len(v), len(v) + i, len(v) + i + 1) for i in range(1, len(s) - 1)]
        v += [list(p) for p in s]
    return _part(name, tone, (np.array(v), np.array(t + t)))


def _oval(w, h, r=None, n=7):
    """Closed rounded rectangle round the origin, anticlockwise."""
    r = min(w, h) / 2 if r is None else r
    a = np.linspace(0, math.pi / 2, n)
    p = [(sx * (w / 2 - r) + r * math.cos(q + k * math.pi / 2), sy * (h / 2 - r) + r * math.sin(q + k * math.pi / 2))
         for k, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))) for q in a]
    return np.array(p + p[:1])


def _on(points, origin, right, up):
    """Flat points placed in space."""
    p = np.asarray(points, float)
    return np.asarray(origin, float) + p[:, :1] * np.asarray(right, float) + p[:, 1:2] * np.asarray(up, float)


# ---- drone: body

# x, then half a section from the deck to the belly: deck edge, shoulder, lip, wall, flare, ledge, ledge foot, chamfer, belly edge
_BODY = [
    (67.6, (18.2, 45.2), (18.6, 44.8), (18.6, 44.0), (18.3, 41.5), (17.9, 39.8), (17.5, 38.9), (17.0, 38.4), (16.8, 38.4), (16.6, 38.4)),
    (61.3, (18.4, 45.6), (23.1, 44.2), (23.2, 43.3), (22.9, 39.0), (21.6, 36.0), (20.4, 35.2), (19.0, 34.8), (18.0, 34.7), (17.0, 34.7)),
    (56.0, (18.6, 45.9), (27.6, 43.6), (27.7, 42.6), (27.3, 37.0), (25.6, 33.8), (24.4, 33.0), (22.0, 32.8), (20.0, 32.7), (18.5, 32.7)),
    (51.0, (18.8, 46.2), (29.7, 43.1), (29.8, 42.1), (28.8, 35.5), (26.8, 31.6), (25.6, 30.8), (24.0, 30.5), (22.0, 30.3), (20.5, 30.3)),
    (41.5, (19.0, 46.6), (30.6, 42.7), (30.6, 41.6), (28.4, 34.5), (26.4, 30.4), (25.0, 29.2), (24.0, 28.5), (23.3, 28.1), (22.7, 27.9)),
    (34.0, (19.1, 46.8), (31.1, 42.4), (31.1, 41.3), (28.0, 31.0), (25.4, 24.6), (23.9, 21.2), (22.8, 19.0), (21.8, 17.4), (20.9, 16.2)),
    (26.0, (19.1, 46.9), (31.6, 42.1), (31.6, 41.0), (27.6, 30.0), (25.2, 21.0), (23.3, 14.0), (21.6, 9.0), (20.4, 6.0), (19.2, 4.2)),
    (18.0, (19.2, 47.0), (32.3, 41.7), (32.3, 40.6), (27.2, 29.0), (25.0, 20.0), (24.3, 14.0), (23.4, 9.5), (21.6, 6.2), (20.0, 4.2)),
    (11.4, (19.2, 47.0), (32.8, 41.4), (32.8, 40.3), (26.8, 29.0), (24.8, 20.0), (24.5, 15.0), (24.2, 12.0), (23.0, 8.5), (20.0, 4.2)),
    (1.0, (19.1, 47.0), (23.7, 44.0), (23.8, 42.9), (24.0, 35.0), (24.0, 28.0), (24.0, 22.0), (24.0, 16.0), (24.0, 10.5), (20.0, 4.2)),
    (-3.4, (19.0, 46.9), (22.0, 44.4), (22.4, 43.3), (23.5, 36.0), (23.9, 29.0), (24.0, 23.0), (24.0, 16.0), (24.0, 10.5), (20.0, 4.2)),
    (-22.0, (18.6, 46.1), (21.2, 43.5), (21.6, 39.5), (22.3, 34.4), (22.8, 30.2), (23.4, 27.4), (23.5, 22.6), (23.7, 10.5), (19.7, 4.2)),
    (-30.0, (18.3, 45.7), (20.8, 42.8), (21.1, 38.2), (22.1, 32.8), (23.9, 28.8), (26.6, 26.3), (26.6, 21.7), (24.0, 10.8), (19.3, 4.2)),
    (-38.5, (18.0, 45.3), (20.2, 42.1), (20.5, 37.2), (22.1, 31.6), (25.4, 27.5), (30.3, 25.0), (30.3, 21.0), (24.6, 11.5), (18.7, 4.2)),
    (-46.0, (17.6, 44.9), (19.7, 41.4), (20.0, 36.6), (21.8, 31.2), (25.4, 27.4), (31.0, 25.0), (31.0, 21.1), (25.0, 12.0), (18.2, 4.2)),
    (-53.0, (17.2, 44.6), (18.8, 41.8), (19.6, 36.4), (21.5, 31.0), (25.4, 27.4), (31.2, 25.2), (31.2, 21.4), (25.0, 12.5), (17.6, 4.7)),
    (-53.4, (16.0, 42.0), (18.2, 40.0), (19.3, 36.2), (21.5, 31.0), (25.4, 27.4), (31.2, 25.2), (31.2, 21.4), (25.0, 12.5), (17.6, 4.7)),
    (-60.0, (15.0, 39.0), (17.6, 37.0), (18.8, 33.6), (20.4, 29.8), (23.4, 27.2), (28.6, 25.3), (28.6, 21.2), (23.0, 12.5), (17.2, 5.6)),
    (-65.6, (13.0, 32.0), (16.0, 31.0), (17.6, 29.6), (19.0, 27.6), (19.8, 26.2), (21.0, 24.6), (20.8, 21.0), (18.4, 13.0), (16.4, 5.6)),
]
_SHARP = (67.6, 11.4, 1.0, -3.4, -53.0, -53.4, -65.6)      # stations where the outline has a corner
_BAY, _BACK, _ROOF = 16.4, 24.0, 29.0      # room for the camera: half width, where it ends, its ceiling


@functools.lru_cache(None)
def _rails():
    """The nine lines of the table as smooth curves between the corners."""
    out = []
    for a, b in zip(_SHARP[:-1], _SHARP[1:]):
        rows = [r for r in _BODY if b <= r[0] <= a][::-1]
        out.append((b, a, PchipInterpolator([r[0] for r in rows], np.array([r[1:] for r in rows], float), axis=0)))
    return out


def _half(x):
    """Half section at any x: nine points (y, z)."""
    return next(f(x) for b, a, f in _rails() if b <= x <= a)


def _ring(x, half=None, bay=None, flat=1.):
    """Whole section at x: left half, belly, right half. The belly is pushed up where the camera bay is. `flat` below 1 closes the nose."""
    half = [tuple(p) for p in (_half(x) if half is None else half)]
    deck, floor = half[0], half[-1][1]
    inner = max(floor, _ROOF) if (x > _BACK if bay is None else bay) else floor
    p = [(0, deck[1] + .5), (deck[0] * .36, deck[1] + .45), (deck[0] * .72, deck[1] + .26), *half, (_BAY, floor), (_BAY, inner), (11, inner), (5.5, inner), (0, inner)]
    out = [(y, 42 + (z - 42) * flat) for y, z in p]
    return [(_nose(x, y, z), y, z) for y, z in out + [(-y, z) for y, z in out[-2:0:-1]]]


def _nose(x, y, z):
    """The front is slightly round and leans back towards the camera."""
    k = min(1, max(0, (x - 55) / 12.6))
    return x + k * (1.3 * max(0, 1 - (y / 18.2) ** 2) - .33 * max(0, 45.2 - z) * (x > 67))


def _on_side(x, k):
    """Point of the left side of the body: x, and the place between the nine lines (1 = shoulder, 3 = wall)."""
    h = _half(x)
    i = min(int(k), 7)
    y, z = h[i] + (h[i + 1] - h[i]) * (k - i)
    return np.array([x, y, z])


def _lifted(x, k, lift):
    n = np.cross(_on_side(x - .4, k) - _on_side(x + .4, k), _on_side(x, k + .05) - _on_side(x, k - .05))
    return _on_side(x, k) + n / np.linalg.norm(n) * (lift if n[1] > 0 else -lift)


def _film(x, lo, hi, lift=.3, n=14):
    """Dark opening that follows the side of the body: edges given along x as places between the nine lines."""
    t, at = np.linspace(0, 1, n), np.linspace(0, 1, len(x))
    xs, a, b = np.interp(t, at, x), np.interp(t, at, lo), np.interp(t, at, hi)
    out = []
    for i in range(n - 1):
        for s0, s1 in ((0, .34), (.34, .67), (.67, 1)):
            q = [_lifted(xs[j], a[j] + (b[j] - a[j]) * s, lift) for j, s in ((i, s0), (i + 1, s0), (i + 1, s1), (i, s1))]
            out.append(np.array(q[::-1]))
    return out


def _body():
    xs = {r[0] for r in _BODY}
    for a, b in zip(_SHARP[:-1], _SHARP[1:]):
        xs |= set(np.round(np.linspace(a, b, max(2, int((a - b) / 1.3) + 1)), 2))
    rows = [_ring(67.6, flat=k) for k in (.02, .35, .7)] + [_ring(x) for x in sorted(xs | {_BACK}, reverse=True) if x > _BACK] + [_ring(_BACK, bay=True), _ring(_BACK, bay=False)]
    rows += [_ring(x) for x in sorted(xs, reverse=True) if x < _BACK]
    return _skin(rows, lines=(3, len(rows[0]) - 3))


_DOOR = [      # edge of the back face (x, half width, z), then where the side of the door ends
    ((-53.0, 17.2, 44.6), (-53.6, 18.4, 43.0)), ((-56.0, 17.3, 44.1), (-54.6, 19.2, 40.6)), ((-59.0, 17.3, 42.9), (-55.0, 19.8, 38.0)),
    ((-61.6, 17.3, 40.9), (-55.1, 20.4, 35.2)), ((-63.8, 17.3, 37.9), (-55.4, 20.9, 32.4)), ((-65.5, 17.4, 34.0), (-59.6, 21.4, 30.2)),
    ((-66.6, 17.8, 30.6), (-63.4, 21.8, 28.2)), ((-67.2, 18.8, 27.8), (-65.4, 22.0, 26.6)), ((-67.4, 20.6, 25.8), (-66.4, 22.1, 25.2)),
    ((-67.6, 21.4, 23.0), (-66.8, 22.1, 23.0)), ((-67.6, 21.2, 20.4), (-66.8, 21.9, 20.4)), ((-67.0, 20.2, 16.2), (-66.2, 20.9, 16.2)), ((-66.4, 19.4, 14.4), (-65.6, 19.9, 14.6))]


def _door():
    rows = []
    for (x, y, z), (a, b, c) in _DOOR:
        inner = (-50.0, 14.0, min(max(z, 18.0), 38.0))
        rows.append([(x - .5, 0, z + .3), (x - .3, y * .6, z + .2), (x, y, z), (a, b, c), inner, (inner[0], -inner[1], inner[2]), (a, -b, c), (x, -y, z), (x - .3, -y * .6, z + .2)])
    low = _strokes([[(-67.2, 17, 14.7), (-67.9, 17, 17), (-68.2, 17.1, 20.6), (-67.8, 21.3, 21.2)]], (-1, 0, 0))
    return _skin(rows), low, _flip(low)


def _feet():
    top = [(-53.5, 13.8, 9), (-66.0, 13.8, 9), (-66.0, 21.5, 11), (-53.5, 22.5, 11)]
    mid = [(-55.6, 14.6, 4), (-64.2, 14.6, 4), (-64.2, 18.6, 4), (-55.6, 18.8, 4)]
    low = [(-56.6, 15.0, 0), (-62.0, 15.0, 0), (-62.0, 17.4, 0), (-56.6, 17.4, 0)]
    left = _skin([top, mid, low])
    return left, _flip(left)


def _details():
    """Lines printed on the body: front corners, air slots, belly, ports."""
    down, back = (0, 0, -1), (-1, 0, 0)
    side = lambda line, lift=.25: np.array([_lifted(x, k, lift) for x, k in line])
    pod = side([(65.4, 2.7), (64.2, 2.3), (61.0, 2.15), (56.0, 2.12), (52.6, 2.15), (51.5, 2.4), (51.4, 3.0), (52.4, 3.5), (54.6, 3.8), (57.6, 3.85), (61.5, 3.6), (64.4, 3.3), (65.4, 3.0), (65.4, 2.7)])
    slot = side([(4.0, 7.5), (2.8, 7.26), (-26.0, 7.26), (-28.4, 7.5), (-27.0, 7.74), (2.6, 7.74), (4.0, 7.5)])
    seam = side([(54.5, 3.95), (50.0, 3.9), (45.0, 3.85), (40.0, 3.7), (35.0, 3.45), (30.0, 3.15)])
    out = [_strokes([pod, seam], (.5, .85, -.1)), _strokes([slot], (0, .8, -.6))]
    out += [_flip(p) for p in out]
    belly = lambda pts, x, y: _on(pts, (x, y, 4.0), (0, -1, 0), (1, 0, 0))
    print_ = [belly(_oval(12.6, 6.2, 2.9), *POWER[:2]), belly(_oval(29, 11.5), -39.3, 0)]
    print_ += [belly(_oval(2 * r, 2 * r), -39.3, y) for y, r in ((-7.5, 3.4), (7.6, 3.4), (.1, 1.7))]
    print_ += [belly(_oval(31, 3.6, 1.2), x, 0) for x in (-3.4, -14.2, -25.0)]
    out.append(_strokes(print_, down))
    out.append(_strokes([_on(_oval(29.4, 5.6, 1.4), (-66.3, 0, 11.2), (0, -1, 0), (0, 0, 1)), _on(_oval(12.2, 1.5), (-66.4, *STATUS_LIGHT[1:]), (0, -1, 0), (0, 0, 1))], back))
    return out


def _blacks():
    """Dark openings: front light, front and side vents, power lights, USB-C port, card slot."""
    shapes = _film([59.4, 58.6, 57.0, 55.0, 53.6, 52.7, 52.4], [2.3, 2.22, 2.22, 2.22, 2.24, 2.3, 2.5], [2.7, 2.95, 3.2, 3.45, 3.5, 3.4, 3.1])
    shapes += _film([-35.0, -35.8, -37.5, -43.0, -48.0, -50.2, -51.0], [1.42, 1.22, 1.14, 1.12, 1.14, 1.24, 1.44], [1.55, 1.76, 1.84, 1.84, 1.86, 1.78, 1.6])
    shapes += [s[::-1] * [1, -1, 1] for s in shapes]
    y = np.linspace(-7.2, 7.2, 9)
    low, high = [np.array([(_nose(67.6, a, z) + .15, a, z) for a in y]) for z in (39.2, 40.1)]
    shapes += [np.array([low[i], low[i + 1], high[i + 1], high[i]]) for i in range(8)]
    dots = [_on(_oval(1.7, 1.7), (5.5, y, 3.9), (0, -1, 0), (1, 0, 0))[:-1] for y in (-14.4, -10.3, -6.2, -2.0)]
    ports = [_on(_oval(9.4, 3.3), (-66.4, *USB[1:]), (0, -1, 0), (0, 0, 1))[:-1], _on(_oval(12.4, 1.7, .5), (-66.4, *CARD[1:]), (0, -1, 0), (0, 0, 1))[:-1]]
    return _ink(shapes + dots + ports, 'openings')


def _camera():
    x, z = 49.4, 17.4
    b = box(41, 55.8, -14, 11, 9.2, 25.6, 4.6, '|Y').union(cyl(7.9, 4.2, 'y', (x, 11, z))).union(cyl(7.7, 5.4, 'y', (x, -19.4, z)))
    b = b.union(box(35.5, 47, 2.5, 13.8, 9.6, 22, 2, '|Y')).union(cyl(6.5, 9, 'z', (39, 2, 21)))
    circle = _oval(13.4, 13.4, n=10)
    rings = [_on(circle, (x, 15.3, z), (-1, 0, 0), (0, 0, 1)), _on(_oval(11.6, 11.6, n=10), (x, -19.5, z), (1, 0, 0), (0, 0, 1))]
    glass = box(55.6, 56.2, -11.1, 4.7, 9.9, 20.1, 2.4, '|X')
    return [_part('camera', None, _solid(b), _strokes(rings[:1], (0, 1, 0)), _strokes(rings[1:], (0, -1, 0))), _part('lens', 'grey', _solid(glass))]


# ---- drone: arms, motors, propellers

def _beam(stations):
    """Arm through stations: rear point, front point, height at rear top, front top, front low, belly, rear low."""
    rows = []
    for r, f, rt, ft, fl, zb, rl in stations:
        r, f = np.array(r, float), np.array(f, float)
        w = (f - r) / np.linalg.norm(f - r)
        a, b = r + w * 1.6, f - w * 2.6
        rows.append([(*r, rt), (*f, ft), (*f, fl), (*b, zb), (*a, zb), (*r, rl)])
    return _skin(rows)


def _arc(middle, along, r, half, width=0., n=9, z=(0, 0)):
    """Curved line: part of a circle of radius r whose bulge looks along the angle `along`; its middle is at `middle`."""
    a = np.radians(along + np.linspace(-half, half, n))
    c = np.array([math.cos(math.radians(along)), math.sin(math.radians(along))])
    p = [np.array(middle[:2]) - c * r + np.stack([np.cos(a), np.sin(a)], 1) * (r + k) for k in ((0,) if not width else (-width / 2, width / 2))]
    return [np.column_stack([q, np.full(n, middle[2]) + z[0] * (q[:, 0] - middle[0]) + z[1] * (q[:, 1] - middle[1])]) for q in p]


def _band(middle, along, r, half, width, z=(0, 0)):
    """The same line with a width, as small print."""
    a, b = _arc(middle, along, r, half, width, z=z)
    return [np.array([a[i], b[i], b[i + 1], a[i + 1]]) for i in range(len(a) - 1)]


ARM_MARK = {'front_right': ((36.0, -76.0, 42.4), 111, (-.38, -.38 * .36)), 'rear_left': ((-75.6, 71.6, 17.2), 125, (.19, .13))}


def _front_arm():
    """Left one, with the mount of the motor and the leg."""
    arm = _beam([((20.4, 44.8), (25, 32.5), 44.2, 39.5, 34.6, 32, 35.4), ((34.3, 82.2), (40.9, 74.9), 44.1, 39.5, 34.6, 32, 35.4),
                 ((34.3, 82.2), (40.9, 74.9), 42, 39.4, 34.6, 32.3, 35.4), ((37.5, 87.5), (46.5, 81.5), 42, 40.5, 34.6, 32.3, 35.4)])
    knuckle = box(9.5, 21.5, 20, 41, 31.6, 38.6, 5.5, '|Z')
    x, y = MOTORS['front_left']
    mount = W('XZ').moveTo(0, 32.2).lineTo(7.6, 32.2).lineTo(9.2, 33.6).lineTo(9.9, 36).lineTo(9.9, 42.4).lineTo(0, 42.4).close().revolve(360, (0, 0, 0), (0, 1, 0)).translate((x, y, 0))
    out, side = np.array([.745, .667]), np.array([-.667, .745])
    rows, face = [], []
    for z, d0, d1, w in ((0, 9.4, 11.7, 4.0), (.5, 8.8, 12.4, 4.9), (1.6, 8.3, 12.8, 5.3), (12, 8.2, 13.4, 5.7), (24, 8.1, 14.1, 6.1), (30, 8.0, 14.5, 6.3), (33, 5, 14.7, 6.4), (38.4, 4, 14.9, 6.4), (42.3, 4, 10.4, 6.2)):
        ring = [(d0, -w)] + [(d1 - 1.4 + 1.4 * math.sin(q), -w + 1.4 - 1.4 * math.cos(q)) for q in np.linspace(0, math.pi / 2, 5)]
        ring += [(d, -s) for d, s in ring[::-1]]
        rows.append([(*(np.array([x, y]) + out * d + side * s), z) for d, s in ring])
        face.append((z, d1, w))
    zs = [f[0] for f in face]
    on_leg = lambda s, z, k=.2: (*(np.array([x, y]) + out * (np.interp(z, zs, [f[1] for f in face]) + k) + side * s), z)
    w = lambda z: np.interp(z, zs, [f[2] for f in face]) - 1.7
    panel = [on_leg(s * w(z), z) for s, z in ((.6, 2.4), (.9, 3), (1, 4.4), (1, 20), (1, 34.6), (.9, 36), (.6, 36.6), (-.6, 36.6), (-.9, 36), (-1, 34.6), (-1, 20), (-1, 4.4), (-.9, 3), (-.6, 2.4), (.6, 2.4))]
    window = [on_leg(s, z) for s, z in ((3.4, 39.2), (4, 39.7), (4, 41.0), (3.4, 41.5), (-3.4, 41.5), (-4, 41.0), (-4, 39.7), (-3.4, 39.2), (3.4, 39.2))]
    return arm, _solid(knuckle), _solid(mount), _skin(rows), _strokes([panel], (*out, 0)), _strokes([window], (*out * .7, .7))


_REAR_FRONT = [(-37.4, 24), (-37.4, 29), (-37.6, 33), (-38.6, 36.4), (-40.6, 39.2), (-43.4, 41.2), (-46.8, 42.8), (-49.6, 44.2), (-52.2, 46.6), (-71.7, 75.6), (-73.6, 80.5)]
_REAR_BACK = [(-52.0, 24), (-52.8, 29), (-53.4, 33), (-54.2, 35), (-55.6, 36.4), (-57.2, 37.6), (-58.6, 38.6), (-60.0, 39.8), (-62.0, 42.8), (-83.1, 71.8), (-86.5, 78.5)]
_REAR_TOP = [(17.0, 17.0), (18.6, 18.4), (19.4, 19.6), (19.7, 20.5), (19.6, 21.0), (19.4, 21.3), (19.2, 21.3), (18.9, 21.1), (18.6, 20.8), (15.8, 18.4), (15.8, 16.4)]
_REAR_LOW = [9.6, 8.2, 7.4, 6.9, 6.7, 6.8, 7.0, 7.2, 7.3, 7.4, 9.6]


def _rear_arm():
    """Left one, with the mount of the motor."""
    s = [(r, f, rt, ft, low, low - 1.6, low + .4) for r, f, (rt, ft), low in zip(_REAR_BACK, _REAR_FRONT, _REAR_TOP, _REAR_LOW)]
    x, y = MOTORS['rear_left']
    mount = W('XZ').moveTo(0, 8.6).lineTo(8.6, 8.6).lineTo(9.6, 9.8).lineTo(9.8, 16.6).lineTo(0, 16.6).close().revolve(360, (0, 0, 0), (0, 1, 0)).translate((x, y, 0))
    p = np.array(_REAR_FRONT[2:10], float)
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    line = lambda d, z: (*(np.array([np.interp(d, along, p[:, k]) for k in (0, 1)]) + np.array([.8, .55]) * .3), z)
    panel = [line(d, z) for d, z in ((1.5, 14), (2.5, 15.8), (5, 17), (9, 17.5), (14, 17.6), (18, 17.3), (47.5, 15.2), (48.6, 14.4), (48.6, 11.6), (47.5, 10.8), (18, 10.6), (14, 10.3), (9, 10.1), (5, 10.6), (2.5, 12), (1.5, 14))]
    return _beam(s), _solid(mount), _strokes([panel], (.8, .55, 0))


def _bell(turn):
    """Motor bell on z = 0, its bridge along `turn`. The bridge has a threaded hole for each blade."""
    b = cyl(9.1, 7.3).faces('>Z').edges().chamfer(.5)
    room = cyl(7.4, 3, 'z', (0, 0, 4.6)).cut(box(-9, 9, -3.2, 3.2, 4, 8)).rotate((0, 0, 0), (0, 0, 1), turn)
    a = math.radians(turn)
    holes = [_on(_oval(2 * r, 2 * r), (d * math.cos(a), d * math.sin(a), 7.4), (1, 0, 0), (0, 1, 0)) for d, r in ((-4.9, 1.1), (4.9, 1.1))]
    return [_solid(b.cut(room)), _strokes(holes, (0, 0, 1))]


HUB = 4.9                         # from the axis of the motor to the screw of a blade
_BLADE = [(1.5, 2.2, -2.2), (3.2, 2.9, -2.5), (5, 3.7, -3.6), (8, 5.1, -5.4), (11, 5.8, -6.6), (14, 6.0, -7.4), (18, 6.0, -8.0), (23, 5.9, -8.35), (28, 5.7, -8.3), (33, 5.3, -7.9),
          (38, 4.9, -7.2), (43, 4.2, -6.1), (48, 3.5, -4.8), (52, 2.9, -3.4), (53.6, 2.3, -2.6), (54.1, 1.2, -1.4)]      # from the screw: distance, front edge, rear edge


def _section(r, marked):
    """Four points of a blade at distance r from its screw: front edge, top, rear edge, underside, as (y, z)."""
    t = np.array(_BLADE)
    front, rear = np.interp(r, t[:, 0], t[:, 1]), np.interp(r, t[:, 0], t[:, 2])
    pitch = min(math.atan(10.5 / (r + HUB)), math.radians(21)) * min(1, r / 9)
    full = min(1, (54.1 - r) / 5)
    side = 1 if marked else -1
    return [(side * y * math.cos(pitch), 3 + .3 * min(1, r / 20) + y * math.sin(pitch) + up * full) for y, up in ((front, 0), (front * .3 + rear * .7, .55), (rear, 0), (front * .5 + rear * .5, -.45))]


def _blade(marked):
    """One blade along +x with its screw at the origin. The marked one turns anticlockwise seen from above, the other clockwise."""
    at = sorted({r for r, _, _ in _BLADE} | set(np.arange(2, 52, 2.)))
    return _skin([[(r, y, z) for y, z in _section(r, marked)] for r in at])


MARK_AT = 6.6                     # from the screw of the blade to its mark


def _blade_mark():
    """The curved line near the root of a marked blade, lying on it."""
    out = []
    for quad in _band((MARK_AT, 0, 0), 0, 7.5, 24, 1.15):
        q = []
        for r, y, _ in quad:
            p = _section(r, True)
            rear, top, front = p[2], p[1], p[0]
            q.append((r, y, np.interp(y, [rear[0], top[0], front[0]], [rear[1], top[1], front[1]]) + .3))
        out.append(np.array(q))
    return out


def _propeller(marked, turn=0., cross=False):
    """Pieces of a pair of blades on z = 0, and the shapes of the marks."""
    pieces, marks = [], []
    for k in (0, 180):
        m = rotate('z', turn + k) @ translate(HUB, 0, 0)
        move = lambda p: (np.asarray(p, float) @ m[:3, :3].T) + m[:3, 3]
        post = cyl(2.95, 5.3).faces('>Z').edges().chamfer(.35)
        head = [_on(_oval(3.7, 3.7), (0, 0, 5.4), (1, 0, 0), (0, 1, 0))]
        if cross:
            head += [[(-1, 0, 5.4), (1, 0, 5.4)], [(0, -1, 5.4), (0, 1, 5.4)]]
        for v, t in (_blade(marked), _solid(post), _strokes(head, (0, 0, 1))):
            pieces.append((move(v), t))
        if marked:
            marks += [move(b) for b in _blade_mark()]
    return pieces, marks


def _motor_parts(where, propellers):
    x, y = MOTORS[where]
    top, turn = BELL_TOP[where.split('_')[0]], TURN[where]
    at = lambda piece, z: (piece[0] + [x, y, z], piece[1])
    out = [_part('motor-' + where, None, *[at(p, top - 7.3) for p in _bell(turn)])]
    if propellers:
        pieces, marks = _propeller(where in MARKED, turn)
        out.append(_part('propeller-' + where, None, *[at(p, top) for p in pieces]))
        if marks:
            out.append(_ink([m + [x, y, top] for m in marks], 'mark-' + where))
    return out


@functools.lru_cache(None)
def _drone(propellers):
    out = [_part('body', None, _body(), *_door(), *_feet(), *_details()), _blacks()] + _camera()
    for name, pieces in (('front', _front_arm()), ('rear', _rear_arm())):
        out.append(_part(f'arm-{name}_left', None, *pieces))
        out.append(_part(f'arm-{name}_right', None, *[_flip(p) for p in pieces]))
    for where, (middle, along, slope) in ARM_MARK.items():
        out.append(_ink(_band(middle, along, 9, 20, .9, z=slope), 'mark-arm-' + where))
    for where in MOTORS:
        out += _motor_parts(where, propellers)
    return out


def _copy(parts):
    return [p.moved(np.eye(4)) for p in parts]


def drone(propellers=True):
    return _copy(_drone(propellers))


# ---- remote


def _round(points, times=2):
    """Open line with its corners cut, ends kept."""
    p = np.asarray(points, float)
    for _ in range(times):
        a, b = p[:-1], p[1:]
        p = np.concatenate([p[:1], np.stack([a * .75 + b * .25, a * .25 + b * .75], 1).reshape(-1, 2)[1:-1], p[-1:]])
    return [tuple(q) for q in p]


_LOW = _round([(-74.0, -26.0), (-73.6, -31.0), (-72.8, -34.4), (-71.3, -37.4), (-68.6, -40.3), (-64.9, -42.8), (-61.0, -44.7), (-56.5, -46.4), (-50.0, -48.2)]) + [(0, -48.2)]
_FACE = [(0, 47.3), (-27.8, 47.3), (-33, 50), (-47, 50.4), (-73.3, 46.1), (-74.2, 28), (-74.8, 10), (-74.9, -6), (-74.5, -18)] + _LOW
_GRIP = [(0, 44), (-40, 44), (-46, 54.6), (-50.5, 54.4), (-60, 51.6), (-69.5, 47.6), (-73, 44.5), (-73.8, 28), (-74.4, 10), (-74.5, -6), (-74.1, -18)] + [(x * .995, y * .99) for x, y in _LOW]


def _slab(half, rows):
    """Rounded plate from half an outline; rows are (z, inset)."""
    ring = Polygon(half + [(-x, y) for x, y in half[::-1]]).buffer(-1.4).buffer(2.8).buffer(-1.4).simplify(.02)
    p = np.array(ring.exterior.coords)[:-1]
    return _skin([[(x * (1 - i / 75), y * (1 - i / 48), z) for x, y in p] for z, i in rows])


def _stick(tilt):
    """Stick on the origin. The tilt is in degrees: to the right, up."""
    s = W('XZ').moveTo(0, -1).lineTo(2.6, -1).lineTo(2.6, 8.6).lineTo(4.9, 11.6).lineTo(4.9, 17.8).lineTo(3.7, 18.4).lineTo(3.7, 21).lineTo(0, 21).close().revolve(360, (0, 0, 0), (0, 1, 0))
    v, t = _solid(s)
    m = rotate('y', tilt[0])[:3, :3] @ rotate('x', -tilt[1])[:3, :3]
    return v @ m.T, t


def _phone():
    w, h, d = PHONE
    x, y = PHONE_MIDDLE
    slab = box(x - w / 2, x + w / 2, y - h / 2, y + h / 2, PHONE_FACE - d, PHONE_FACE, 11, '|Z')
    flat = lambda p, dz=.1: _on(p, (x, y, PHONE_FACE + dz), (1, 0, 0), (0, 1, 0))
    notch = [(-73.2 + a, b) for a, b in ((3.2, -18.4), (6.6, -17.4), (8.6, -15.4), (8.6, 15.4), (6.6, 17.4), (3.2, 18.4))]
    return [_part('phone', None, _solid(slab), _strokes([flat(_oval(139.8, 64.6, 7.6))], (0, 0, 1))), _ink([flat(notch, .15)], 'notch')]


_PLUG = (73.35, PHONE_MIDDLE[1], PHONE_FACE - 3.7)      # where the plug meets the phone


def phone_plug(tongue=True):
    """Lightning plug of the remote's short cable. The mouth is at the origin, the tongue looks along -x, the cable leaves along -y."""
    b = box(0, 11.4, -6.6, 7.2, -3.4, 3.4, 1.4, '|X').union(box(11.4, 15, -7.4, 8, -3.8, 3.8, 1.2, '|X')).union(box(2, 5.8, -10.4, -6, -1.9, 1.9, .8, '|Y'))
    out = [_part('plug', None, _solid(b))]
    return out + [_part('tongue', 'grey', _solid(box(-6.7, .2, -3.35, 3.35, -.75, .75, .7, '|Y')))] if tongue else out


def _tube(points, r, n=12, step=1.5):
    """Round cable through points, on a smooth curve."""
    p = np.asarray(points, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    f = CubicSpline(s, p, axis=0)
    t = np.linspace(0, s[-1], int(s[-1] / step))
    q, d = f(t), f(t, 1)
    side, rows = np.array([0, 0, 1.]), []
    for a, b in zip(q, d):
        b = b / np.linalg.norm(b)
        side = side - b * (side @ b)
        side /= np.linalg.norm(side)
        up = np.cross(b, side)
        rows.append([a + r * (side * math.cos(c) + up * math.sin(c)) for c in np.linspace(0, 2 * math.pi, n, endpoint=False)])
    return _skin(rows)


def _cable():
    x, y, z = _PLUG
    return _part('cable', None, _tube([(50.4, 48, -21), (50.8, 54, -22), (54, 61.5, -22), (62, 64.5, -20), (71.5, 66.5, -14), (x + 3.7, y - 15.5, z - .4), (x + 3.9, y - 11.5, z), (x + 3.9, y - 8, z)], 1.7, 16))


def _holder():
    """Two rails and the clamp that holds the phone from above; the antennas are in the clamp."""
    top = PHONE_MIDDLE[1] + PHONE[1] / 2
    rails = [box(s * 14.9 - 5.4, s * 14.9 + 5.4, 40, top + 6, -21.5, -17, 1.2, '|Y') for s in (-1, 1)]
    sleeve = box(-23, 23, 44, 62, -25, -14.6, 2, '|Y')
    beam = box(-20, 20, top + 4.8, top + 13.8, -26, -1.5, 1.6, '|X')
    ends = [W('YZ', origin=(min(s * 17.4, s * 34), 0, 0)).polyline([(top + 2.4, -26), (top + 2.4, 0), (top + 5, 1.4), (top + 14.4, 1.4), (top + 17.6, -1), (top + 17.6, -24), (top + 15.6, -27), (top + 4, -27)]).close().extrude(16.6).edges('|Z').chamfer(1.6) for s in (-1, 1)]
    feet = [box(s * 25 - 5, s * 25 + 5, top - 2, top + 4, -15.5, -2.6, 1, '|Z') for s in (-1, 1)]
    clamp = beam
    for b in ends:
        clamp = clamp.union(b)
    grip = _strokes([_on(_oval(16.6, 2.6), (0, top + 11.6, -1.3), (1, 0, 0), (0, 1, 0))], (0, 0, 1))
    return [_part('rails', None, _solid(sleeve), *[_solid(r) for r in rails]), _part('holder', None, _solid(clamp), *[_solid(f) for f in feet], grip)]


@functools.lru_cache(None)
def _remote(phone, left, right, mode):
    front, foot = (0, 0, 1), (0, -1, 0)
    on = lambda p, x, y, z=.12: _on(p, (x, y, z), (1, 0, 0), (0, 1, 0))
    round_ = lambda r: _oval(2 * r, 2 * r, n=max(6, int(r * 1.3) + 3))
    lines = [on(round_(r), x, STICK_LEFT[1]) for x in (STICK_LEFT[0], STICK_RIGHT[0]) for r in (13.1, 9.7, 4.7)]
    lines += [on(round_(7.1), *p[:2]) for p in (PAUSE, RC_POWER)] + [on(round_(3.3), x, 36.5) for x in (-67.1, 67.1)]
    lines += [on(round_(1.1), x, RC_LIGHTS[1]) for x in (-9, -3, 3, 9)]
    x, y = RC_POWER[:2]
    a = np.radians(np.linspace(125, 415, 14))
    lines += [on(np.stack([np.cos(a), np.sin(a)], 1) * 2.5, x, y, 1.1), on([(0, .4), (0, 3.2)], x, y, 1.1)]
    under = [_on(_oval(9.2, 3.4), (0, -48.4, -13), (1, 0, 0), (0, 0, 1))] + [_on(_oval(21, 7, 2), (s * 31, -48.4, -13), (1, 0, 0), (0, 0, 1)) for s in (-1, 1)]
    case = _slab(_FACE, [(0, 1.5), (-1.5, 0), (-17.5, 0), (-17.6, .8)])
    grip = _slab(_GRIP, [(-17.5, 0), (-30, 0), (-38, 4), (-41, 11)])
    keys = [_solid(cyl(5.5, 1, 'z', (*p[:2], 0))) for p in (PAUSE, RC_POWER)]
    lips = [_solid(W('XY', origin=(s * 41.4, 47, -3.4)).polyline([(-5.7, 0), (5.7, 0), (3.8, 7.8), (-3.8, 7.8)]).close().extrude(3)) for s in (-1, 1)]
    out = [_part('case', None, case, grip, *keys, *lips, _strokes(lines, front), _strokes(under, foot))]
    out.append(_ink([on([(-.55, -1.7), (.55, -1.7), (.55, 1.7), (-.55, 1.7)], PAUSE[0] + d, PAUSE[1], 1.15) for d in (-1.1, 1.1)], 'pause-bars'))
    out.append(_part('mode-slot', 'dark', _solid(box(-9.9, 9.9, -4.9, 4.1, -1, .3, 4.45, '|Z'))))
    move = {'C': -2.9, 'N': 0., 'S': 2.9}[mode]
    knob = _solid(box(move - 6.4, move + 6.4, -4, 3.2, .3, 1.8, 3.55, '|Z'))
    out.append(_part('mode-knob', None, knob, _strokes([on([(move + d, -2.6), (move + d, 1.8)], 0, 0, 1.9) for d in (-2, 0, 2)], front)))
    for name, place, tilt in (('left', STICK_LEFT, left), ('right', STICK_RIGHT, right)):
        v, t = _stick(tilt)
        out.append(_part('stick-' + name, None, (v + [place[0], place[1], 0], t)))
    out += _holder() + (_phone() if phone else [])
    move = translate(*_PLUG)
    out += [_cable()] + [p.moved(move) for p in phone_plug(tongue=not phone)]
    return out


def remote(phone=True, left=(0, 0), right=(0, 0), mode='N'):
    """`left` and `right` push the sticks: degrees to the right and up. `mode` is the place of the switch: C, N or S."""
    return _copy(_remote(phone, tuple(left), tuple(right), mode))


# ---- parts shown by themselves

def propeller(marked=True):
    """The two blades of one motor, open along x, their posts on z = 0. On the drone they are two separate pieces, a screw each."""
    pieces, marks = _propeller(marked, 0, cross=True)
    return [_part('propeller', None, *pieces)] + ([_ink(marks, 'mark')] if marks else [])


# ---- places a manual may point at

def _turned(where, d):
    a = math.radians(TURN[where])
    x, y = MOTORS[where]
    return x + d * math.cos(a), y + d * math.sin(a), BELL_TOP[where.split('_')[0]]


POINTS = {
    'drone': {
        'camera': CAMERA, 'usb': USB, 'card': CARD, 'power': POWER, 'power_lights': POWER_LIGHTS, 'status_light': STATUS_LIGHT, 'battery': (-67.0, 0.0, 32.0),
        'front_light': (67.1, 0.0, 39.7), 'sensors': (-39.3, 0.0, 4.2), 'deck': (0.0, 0.0, 47.6),
        **{'motor_' + k: (*v, BELL_TOP[k.split('_')[0]]) for k, v in MOTORS.items()},
        **{f'screw_{k}_{n}': (*_turned(k, d)[:2], _turned(k, d)[2] + 5.4) for k in MOTORS for n, d in ((1, HUB), (2, -HUB))},
        **{f'blade_{k}_{n}': (*_turned(k, d)[:2], _turned(k, d)[2] + 3.6) for k in MOTORS for n, d in ((1, 38), (2, -38))},
        **{f'mark_propeller_{k}': (*_turned(k, HUB + MARK_AT)[:2], _turned(k, 0)[2] + 3.9) for k in MARKED},
        **{'mark_arm_' + k: v[0] for k, v in ARM_MARK.items()},
        **{'arm_' + k: p for k, p in (('front_left', (30.0, 60.0, 42.0)), ('front_right', (30.0, -60.0, 42.0)), ('rear_left', (-66.0, 58.0, 18.5)), ('rear_right', (-66.0, -58.0, 18.5)))},
        'leg_front_left': (54.6, 97.0, 18.0), 'leg_front_right': (54.6, -97.0, 18.0), 'foot_rear_left': (-59.3, 16.2, 0.0), 'foot_rear_right': (-59.3, -16.2, 0.0),
    },
    'remote': {
        'stick_left': STICK_LEFT, 'stick_right': STICK_RIGHT, 'mode_switch': MODE_SWITCH, 'mode_c': MODE_C, 'mode_n': MODE_N, 'mode_s': MODE_S, 'pause': PAUSE,
        'rc_power': RC_POWER, 'rc_lights': RC_LIGHTS, 'fn_button': (-67.1, 36.5, 0.0), 'photo_button': (67.1, 36.5, 0.0), 'rc_usb': (0.0, -48.4, -13.0),
        'stick_slot_left': (-31.0, -48.4, -13.0), 'stick_slot_right': (31.0, -48.4, -13.0), 'holder': (0.0, 134.0, -1.5), 'antenna_left': (-25.7, 132.0, 1.4), 'antenna_right': (25.7, 132.0, 1.4),
        'phone_socket': _PLUG, 'cable_plug': (_PLUG[0] + 6, _PLUG[1], _PLUG[2] + 3.4), 'cable': (78.0, 77.0, -9.5), 'phone': (0.0, PHONE_MIDDLE[1], PHONE_FACE),
    },
    'propeller': {'screw_1': (HUB, 0.0, 5.4), 'screw_2': (-HUB, 0.0, 5.4), 'mark_1': (HUB + MARK_AT, 0.0, 3.9), 'mark_2': (-HUB - MARK_AT, 0.0, 3.9), 'blade_1': (40.0, 0.0, 3.6), 'blade_2': (-40.0, 0.0, 3.6)},
}
FACES = {'remote': {'screen': PHONE_SCREEN}}

WAYS = {
    'drone': {
        **{p: (-1, 0, 0) for p in ('usb', 'card', 'battery')},
        **{p: (0, 0, 1) for p in POINTS['drone'] if p.startswith(('motor', 'screw', 'blade', 'mark'))},
    },
    'remote': {p: (0, 0, 1) for p in ('stick_left', 'stick_right', 'mode_switch', 'pause', 'rc_power')},
}
