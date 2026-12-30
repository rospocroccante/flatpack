"""The things around the drone: laptop, phone, printed sheet, brick wall, box, small tools. Millimetres."""
import functools
import math

import cadquery as cq
import cv2
import numpy as np
from shapely.affinity import rotate as turn
from shapely.affinity import translate as shift
from shapely.geometry import box as rect
from shapely.ops import unary_union

from ..lineart import Part, rotate, translate
from .shapes import W, box, cone, cyl

# ---- meshes made by hand, to decide which lines the engine draws

def ink(shapes, tone='black', name='ink'):
    """Flat print, no outline: every triangle is there twice, so the engine finds no edge. Shapes are convex."""
    v, t = [], []
    for s in shapes:
        t += [(len(v), len(v) + i, len(v) + i + 1) for i in range(1, len(s) - 1)]
        v += list(s)
    return Part.raw(v, t + t, tone, name)


def cards(shapes, tone=None, name='cards'):
    """Flat four-cornered faces, anticlockwise from outside. Each has its own four edges and hides nothing by itself."""
    i = np.arange(len(shapes))[:, None] * 4
    return Part.raw(np.concatenate([np.asarray(s, float) for s in shapes]), np.concatenate([i + [0, 1, 2], i + [0, 2, 3]]), tone, name)


def _sliver(a, b, normal):
    return (a + b) / 2 + np.cross(normal, (b - a) / np.linalg.norm(b - a)) * .01


def strokes(lines, normal, name='strokes'):
    """Lines on a face that looks along `normal`: slivers of triangles, all edge and no surface.

    A line is thin when what lies to its right belongs to the same part. The doubled triangles silence the other edges.
    """
    n, v, t = np.asarray(normal, float), [], []
    for line in lines:
        p = np.asarray(line, float)
        for a, b in zip(p[:-1], p[1:]):
            if np.linalg.norm(b - a) > 1e-6:
                k, c = len(v), _sliver(a, b, n)
                v += [a, b, c, 2 * c - (a + b) / 2]
                t += [(k, k + 1, k + 2)] + [(k + 1, k + 3, k + 2), (k, k + 2, k + 3)] * 2
    return Part.raw(v, t, None, name)


def rims(edges, crease=False, name='rims'):
    """Edges of a convex solid, each (a, b, normal of one face, normal of the other), drawn where they are the outline.

    With `crease` they are also drawn where both faces are in view.
    """
    v, t = [], []
    for a, b, *normals in edges:
        a, b, normals, k = np.asarray(a, float), np.asarray(b, float), np.asarray(normals, float), len(v)
        v += [a, b]
        for n, other in zip(normals, normals[::-1]):      # each face runs from the edge away from the other one
            c, e = (a + b) / 2 - other * .01, len(v)
            p, q = (k, k + 1) if np.cross(b - a, c - a) @ n > 0 else (k + 1, k)
            v += [c, 2 * c - (a + b) / 2]
            t += [(p, q, e)] + [(q, e + 1, e), (p, e, e + 1)] * 2 if crease else [(p, q, e)] * 2
    return Part.raw(v, t, None, name)


def sides(x0, x1, y0, y1, z0, z1):
    """The six faces of a box, anticlockwise from outside."""
    return [[(x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0)], [(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)],
            [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)], [(x0, y1, z0), (x0, y1, z1), (x1, y1, z1), (x1, y1, z0)],
            [(x0, y0, z0), (x0, y1, z0), (x1, y1, z0), (x1, y0, z0)], [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]]


def fuse(parts, tone=None, name=''):
    """Several meshes under one name: the lines between them are thin, the outline goes round them all."""
    at = np.cumsum([0] + [len(p.v) for p in parts])
    return Part.raw(np.concatenate([p.v for p in parts]), np.concatenate([p.t + k for p, k in zip(parts, at)]), tone, name)


def put(parts, matrix):
    return [p.moved(matrix) for p in parts]


def points(matrix, corners):
    return [tuple(float(round(c, 3)) for c in (matrix @ [*p, 1])[:3]) for p in corners]


def ring(x0, x1, z0, z1, r, n=8):
    """Outline of a rounded rectangle, anticlockwise and closed."""
    out = []
    for cx, cz, a in ((x1 - r, z1 - r, 0), (x0 + r, z1 - r, 90), (x0 + r, z0 + r, 180), (x1 - r, z0 + r, 270)):
        out += [(cx + r * math.cos(math.radians(a + 90 * k / n)), cz + r * math.sin(math.radians(a + 90 * k / n))) for k in range(n + 1)]
    return out + out[:1]


# ---- laptop

LID = translate(0, 103, 12) @ rotate('x', -20)            # leans back 20 degrees: open at 110
LAPTOP_SCREEN = points(LID, [(-149, 0, 204), (149, 0, 204), (149, 0, 15), (-149, 0, 15)])
USB = 44, 6.2                                             # y and z of the port on each side


def laptop():
    """14 inch laptop on z = 0, the person on the -y side."""
    base = Part(box(-156, 156, -110.5, 110.5, 0, 12, 14, '|Z').faces('<Z').edges().chamfer(3), None, 'base')
    top = [ring(-142, 142, -16, 80, 4), ring(-62, 62, -101, -27, 5)]
    lines = strokes([[(x, y, 12) for x, y in line] for line in top], (0, 0, 1))
    keys = []
    for row in range(5):
        y0 = -11 + 18 * row
        cuts = [-137, -99, 63, 137] if row == 0 else [-137, -112 + 9 * (4 - row) * (row < 4), 112 - 9 * (4 - row) * (row < 4), 137]
        keys += [[(a + 1, y0, 12.1), (b - 1, y0, 12.1), (b - 1, y0 + 14, 12.1), (a + 1, y0 + 14, 12.1)] for a, b in zip(cuts, cuts[1:])]
    hinge = [[(-122, 94, 12.1), (122, 94, 12.1), (122, 104, 12.1), (-122, 104, 12.1)]]
    lid = Part(box(-156, 156, 0, 5, 0, 212, 12, '|Y').edges('<Y').fillet(2.2), None, 'lid', .15)
    glass = strokes([[(x, 0, z) for x, z in ring(-149, 149, 15, 204, 3, 4)]], (0, -1, 0))
    port = ring(USB[0] - 4.2, USB[0] + 4.2, USB[1] - 1.3, USB[1] + 1.3, 1.2)
    ports = [[(156.1, y, z) for y, z in port], [(-156.1, y, z) for y, z in port[::-1]]]
    return [fuse([base, lines], None, 'base'), ink(keys, 'grey', 'keys'), ink(hinge, 'dark', 'hinge'), ink(ports, 'black', 'ports'),
            fuse([lid, glass], None, 'lid').moved(LID)]


# ---- phone

PHONE_SCREEN = [(-32.3, -3.7, 143.25), (32.3, -3.7, 143.25), (32.3, -3.7, 3.45), (-32.3, -3.7, 3.45)]
PHONE_CAMERA = 24.5, 6.8, 129.5                           # between the two lenses
PHONE_PORT = 0, 0, 0                                      # a cable leaves towards -z


def phone(back=True):
    """iPhone 12 upright on z = 0, its display towards -y. `back` adds the camera."""
    body = Part(box(-35.75, 35.75, -3.7, 3.7, 0, 146.7, 11, '|Y'), None, 'phone', .1)
    glass = strokes([[(x, -3.7, z) for x, z in ring(-32.3, 32.3, 3.45, 143.25, 7.8)]], (0, -1, 0))
    notch = [(x, -3.8, z) for x, z in ring(-17.4, 17.4, 137.6, 150, 3.4)[9:-1] if z < 143.3]
    notch = [(-17.4, -3.8, 143.4)] + notch + [(17.4, -3.8, 143.4)]
    bump = Part(box(4.5, 32.5, 3.7, 5.2, 115.5, 143.5, 7, '|Y'), None, 'bump', .1)
    out = [fuse([body, glass], None, 'phone'), ink([notch], 'black', 'notch')]
    return out + ([bump] + [Part(cyl(6, 1.6, 'y', (24.5, 5.2, z)), 'dark', 'lens', .05) for z in (136, 123)] if back else [])


# ---- the printed sheet, from brickgauge/sheet.py

PAGE = 210, 297                                           # page coordinates: mm from the top left corner
MARKS = [(30, 35), (180, 35), (180, 265), (30, 265)]      # middle of the crosses: 150 by 230 apart
ARM, CODE, CELLS = 15, (45, 68, 120), 8                   # square of a cross; left, top and side of the code
LINES = [(199.8, 45.5, 89.8), (209.6, 45.5, 98), (214.5, 45.5, 141.5), (219.4, 48.3, 138.6), (224.4, 48.3, 70.6),
         (229.2, 45.5, 132.1), (234.1, 48.5, 80.8), (239, 45.5, 148.3)]      # lines of small print: top, left, right
PAPER = .5


def on_page(u, v, lift=0.):
    """Point of the page as you read it, on the upright sheet that looks along -x."""
    return -PAPER - lift, PAGE[0] / 2 - u, PAGE[1] / 2 - v


SHEET_CROSSES = [on_page(*m) for m in MARKS]              # top left, top right, bottom right, bottom left


@functools.lru_cache(None)
def _printed():
    """Black areas of the page: the code in runs of cells, then the two squares of every cross."""
    tags = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36H11)
    black = cv2.aruco.generateImageMarker(tags, 0, CELLS) == 0
    left, top, side = CODE
    step, out = side / CELLS, []
    for row in range(CELLS):
        edge = np.flatnonzero(np.diff(np.r_[0, black[row].astype(int), 0]))
        out += [(left + a * step, top + row * step, left + b * step, top + (row + 1) * step) for a, b in zip(edge[::2], edge[1::2])]
    for u, v in MARKS:
        out += [(u - ARM, v - ARM, u, v), (u, v, u + ARM, v + ARM)]
    return out


def _area(u0, v0, u1, v1, lift=.2):
    return [on_page(u0, v0, lift), on_page(u0, v1, lift), on_page(u1, v1, lift), on_page(u1, v0, lift)]


def sheet(text=True):
    """The A4 page. Its small print is grey bars: leave it out when the page is drawn small."""
    w, h = PAGE
    out = [Part(box(-PAPER, 0, -w / 2, w / 2, -h / 2, h / 2), None, 'paper'), ink([_area(*r) for r in _printed()], 'black', 'print')]
    return out + ([ink([_area(a, v + .4, b, v + 3) for v, a, b in LINES], 'dark', 'text')] if text else [])



# ---- wall

BRICK, JOINT = (210, 50, 100), 12
TAPE = 90, 34


def _tapes():
    """Four strips across the corners of the page, as (y, z) shapes around its middle. They stay clear of the crosses."""
    strip = rect(-TAPE[0] / 2, -TAPE[1] / 2, TAPE[0] / 2, TAPE[1] / 2)
    return [shift(turn(strip, -45 * sy * sz, origin=(0, 0)), sy * (PAGE[0] / 2 - 3), sz * (PAGE[1] / 2 - 3)) for sy in (1, -1) for sz in (1, -1)]


def _facing(shape, tone=None, name='face'):
    """A (y, z) shape as a flat face in the plane x = 0 that looks along -x."""
    out = []
    for g in [shape] if shape.geom_type == 'Polygon' else shape.geoms:
        if g.geom_type == 'Polygon' and g.area > 1:
            wire = cq.Wire.makePolygon([cq.Vector(0, y, z) for y, z in list(g.exterior.coords)[:-1]], close=True)
            verts, tris = cq.Face.makeFromWires(wire).tessellate(.5)
            v, t = np.array([p.toTuple() for p in verts]), np.array(tris)
            n = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
            t[n[:, 0] > 0] = t[n[:, 0] > 0][:, ::-1]
            out.append(Part.raw(v, t))
    return fuse(out, tone, name)


def _wall_size(width, height):
    """Half bricks along, courses, and the width and height they really make."""
    half, course = (BRICK[0] + JOINT) / 2, BRICK[1] + JOINT
    n, rows = max(2, round((width + JOINT) / half)), max(1, round((height + JOINT) / course))
    return n, rows, n * half - JOINT, rows * course - JOINT


def taped(text=False):
    """sheet() with a strip of tape across each corner, for a wall. To be seen from the front."""
    tapes = _tapes()
    page = rect(-PAGE[0] / 2, -PAGE[1] / 2, PAGE[0] / 2, PAGE[1] / 2)
    paper = [_facing(page.difference(unary_union(tapes)), None, 'paper')] + [_facing(t, 'grey', 'tape') for t in tapes]
    return put(paper, translate(-PAPER, 0, 0)) + sheet(text)[1:]


def _few(width, height, sheet_height):
    """A smooth wall with small groups of bricks drawn here and there, for pictures in which other things matter more."""
    length, high, deep = BRICK
    half, course = (length + JOINT) / 2, high + JOINT
    n, rows, w, h = _wall_size(width, height)
    rng, middles = np.random.default_rng(4), []
    for y in np.arange(-w / 2 + 300, w / 2, 640):
        for z in np.arange(200, h, 480):
            middles.append((y + rng.uniform(-150, 150), z + rng.uniform(-110, 110)))
    lines = []
    for c in range(rows):
        i = 0
        while i < n:
            k = 1 if i == 0 and c % 2 else min(2, n - i)
            y0, y1, z0, z1 = -w / 2 + i * half, -w / 2 + (i + k) * half - JOINT, c * course, c * course + high
            i += k
            y, z = (y0 + y1) / 2, (z0 + z1) / 2
            near = min(math.hypot((y - a) / 210, (z - b) / 75) for a, b in middles) < 1
            clear = sheet_height is None or abs(y) > 300 or abs(z - sheet_height) > 260
            if near and clear:
                lines.append([(-.5, a, b) for a, b in ((y0, z0), (y1, z0), (y1, z1), (y0, z1), (y0, z0))])
    slab = Part(box(0, deep, -w / 2, w / 2, 0, h), None, 'wall')
    return [fuse([slab, strokes(lines, (-1, 0, 0))], None, 'wall')]


def wall(width=3000, height=2300, sheet_height=None, bricks='all'):
    """Running bond on z = 0, centred on y = 0, its front in the plane x = 0 looking along -x.

    Width and height go to the nearest half brick and whole course. With `sheet_height` the sheet is taped on it, its middle
    that high. Only the faces of the bricks have edges. What lies between them is filled and has none, so nothing shows
    through, however small the wall is drawn.
    """
    if bricks == 'few':
        paper = [] if sheet_height is None else put(taped(), translate(0, 0, sheet_height))
        return _few(width, height, sheet_height) + paper
    length, high, deep = BRICK
    half, course = (length + JOINT) / 2, high + JOINT
    n, rows, w, h = _wall_size(width, height)
    a, b = -w / 2, w / 2
    tapes = [] if sheet_height is None else [shift(t, 0, sheet_height) for t in _tapes()]
    page = [rect(-PAGE[0] / 2, sheet_height - PAGE[1] / 2, PAGE[0] / 2, sheet_height + PAGE[1] / 2)] if tapes else []
    covered = unary_union(page + tapes)
    faces, cut, edges = [], [], []
    for c in range(rows):
        z0, z1, i = c * course, c * course + high, 0
        while i < n:
            k = 1 if i == 0 and c % 2 else min(2, n - i)
            y0, y1 = a + i * half, a + (i + k) * half - JOINT
            i += k
            front = rect(y0, z0, y1, z1)
            if front.intersects(covered):
                cut.append(front.difference(covered))
            else:
                faces.append([(0, y0, z0), (0, y0, z1), (0, y1, z1), (0, y1, z0)])
            faces.append([(deep, y0, z0), (deep, y1, z0), (deep, y1, z1), (deep, y0, z1)])
            if y0 == a:
                faces.append([(0, a, z0), (deep, a, z0), (deep, a, z1), (0, a, z1)])
            if i == n:
                faces.append([(0, b, z0), (0, b, z1), (deep, b, z1), (deep, b, z0)])
            if c == rows - 1:
                faces.append([(0, y0, h), (deep, y0, h), (deep, y1, h), (0, y1, h)])
            if c == 0:
                faces.append([(0, y0, 0), (0, y1, 0), (deep, y1, 0), (deep, y0, 0)])
            if i < n:                                     # the outline goes on across the joints
                for x, side in ((0, (-1, 0, 0)), (deep, (1, 0, 0))):
                    edges += [((x, y1, z), (x, y1 + JOINT, z), side, up) for z, up, at in ((h, (0, 0, 1), rows - 1), (0, (0, 0, -1), 0)) if c == at]
        if c < rows - 1:
            for x, side in ((0, (-1, 0, 0)), (deep, (1, 0, 0))):
                edges += [((x, y, z1), (x, y, z1 + JOINT), side, end) for y, end in ((a, (0, -1, 0)), (b, (0, 1, 0)))]
    p, q = .2, deep - .2                                  # the lines draw the recess; the fill reaches the outline
    core = ink(sides(p, q, a, b, 0, h))
    bricks = fuse([cards(faces), core, rims(edges)] + [_facing(s) for s in cut if s.area > 1], None, 'wall')
    return [bricks] + (put(taped(), translate(0, 0, sheet_height)) if tapes else [])


# ---- box, measure, small tools

CRATE = 400, 300, 350


def crate():
    """Cardboard box 400 x 300 x 350 on z = 0. Its flaps meet along x under a strip of tape."""
    x, y, h = CRATE[0] / 2, CRATE[1] / 2, CRATE[2]
    t, d, e = 25, 75, .1                                  # half the tape, its length down the ends, its thickness
    both, top = (1, -1), (0, 0, 1)
    edges = [((-x, i * y, z), (x, i * y, z), (0, i, 0), (0, 0, j)) for i in both for z, j in ((0, -1), (h, 1))]
    edges += [((i * x, j * y, 0), (i * x, j * y, h), (i, 0, 0), (0, j, 0)) for i in both for j in both]
    edges += [((i * x, -y, 0), (i * x, y, 0), (i, 0, 0), (0, 0, -1)) for i in both]
    edges += [((i * x, j * t, h), (i * x, j * y, h), (i, 0, 0), top) for i in both for j in both]
    body = [ink(sides(-x, x, -y, y, 0, h)), rims(edges, crease=True), strokes([[(-x, -t, h), (x, -t, h)], [(x, t, h), (-x, t, h)]], top)]
    strip, seam = [[(-x, -t, h + e), (x, -t, h + e), (x, t, h + e), (-x, t, h + e)]], [strokes([[(-x, 0, h + e), (x, 0, h + e)]], top)]
    for i in both:
        body.append(strokes([[(i * x, -i * t, h), (i * x, -i * t, h - d), (i * x, i * t, h - d), (i * x, i * t, h)]], (i, 0, 0)))
        strip.append([(i * (x + e), -i * t, h - d), (i * (x + e), i * t, h - d), (i * (x + e), i * t, h + e), (i * (x + e), -i * t, h + e)])
        seam.append(strokes([[(i * (x + e), 0, h), (i * (x + e), 0, h - d)]], (i, 0, 0)))
    seam.append(rims([((i * (x + e), -t, h + e), (i * (x + e), t, h + e), (i, 0, 0), top) for i in both], crease=True))
    return [fuse(body, None, 'crate'), fuse([ink(strip)] + seam, 'grey', 'tape')]


def measure(length=150, hook=False):
    """Tape measure on z = 0. The blade runs along x from its free end at x = 0 to the case at x = length, its scale on y = 0.

    `hook` bends the end down below z = 0: for the measure by itself, not when it lies on something.
    """
    L = length
    case = box(L, L + 70, -1, 27, 0, 66).edges('|Y and >Z').fillet(24).edges('|Y and <Z and >X').fillet(14).edges('|Y and <Z and <X').fillet(1)
    label = strokes([[(L + 36 + 21 * math.cos(a), -1, 33 + 21 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 61)]], (0, -1, 0))
    case = fuse([Part(case, None, 'case', .1), label], None, 'case')
    blade = Part(box(0, L, 0, 19, 0, .6), None, 'blade', .05)
    ticks = strokes([[(x, 0, .6), (x, 13 if x % 50 == 0 else 7, .6)] for x in range(20, int(L), 10)] + [[(10, 0, .6), (10, 19, .6)]], (0, 0, 1))
    end = [[(0, 0, .7), (10, 0, .7), (10, 19, .7), (0, 19, .7)]]
    out = [fuse([blade, ticks], None, 'blade'), ink(end, 'dark', 'end'), case]
    return out + ([Part(box(-1, 0, 0, 19, -9, .6), 'dark', 'hook', .05)] if hook else [])


def screwdriver():
    """Cross-head screwdriver along x, its tip at x = 0, lying on z = 0."""
    r, z = 14, 14
    grip = W('XY').moveTo(60, 0).lineTo(60, 6.5).lineTo(64, 7).threePointArc((74, 11.5), (86, r)).lineTo(136, r)
    grip = grip.threePointArc((144.5, 10), (148, 0)).close().revolve(360, (0, 0, 0), (1, 0, 0)).translate((0, 0, z))
    lines = []
    for k in range(8):
        a = math.radians(45 * k + 20)
        n = np.array([0, math.cos(a), math.sin(a)])
        lines.append(strokes([[np.array([86, 0, z]) + n * r, np.array([134, 0, z]) + n * r]], n))
    steel = cyl(3.2, 52, 'x', (9, 0, z)).union(cone(1, 3.2, 9, 'x', (0, 0, z)))
    return [Part(steel, None, 'shaft', .05), fuse([Part(grip, None, 'grip', .08)] + lines, 'grey', 'grip')]


def card(enlarge=1):
    """MicroSD card 11 x 15 x 1 on z = 0, its contacts up and towards +y."""
    outline = [(-5.5, 0), (5.5, 0), (5.5, 15), (-4.2, 15), (-4.2, 9.1), (-5.5, 7.9)]
    shape = W().polyline(outline).close().extrude(1)
    shape = shape.edges('|Z and (>X or <Y or >Y)').fillet(.6)
    pads = [[(x, 11.2, 1.02), (x + .72, 11.2, 1.02), (x + .72, 14.2, 1.02), (x, 14.2, 1.02)] for x in np.arange(8) * 1.1 - 3.55]
    return put([Part(shape, None, 'card', .02), ink(pads, 'dark', 'pads')], np.diag([enlarge, enlarge, enlarge, 1.]))


def _lathe(profile, tone=None, name='lathe', turns=60):
    """Surface round z from a closed outline of (r, z) points, anticlockwise."""
    a, m = np.arange(turns) * 2 * math.pi / turns, len(profile)
    v = [(r * math.cos(k), r * math.sin(k), z) for r, z in profile for k in a]
    i, j = (k.ravel() for k in np.meshgrid(np.arange(m), np.arange(turns), indexing='ij'))
    p, q, step = i * turns, (i + 1) % m * turns, (j + 1) % turns
    return Part.raw(v, np.concatenate([np.stack([p + j, p + step, q + step], 1), np.stack([p + j, q + step, q + j], 1)]), tone, name)


def _pulled():
    """The tape pulled off the roll, seen from above: its outward direction and the points along it."""
    t = math.radians(-78)
    out, along = np.array([math.cos(t), math.sin(t)]), np.array([-math.sin(t), math.cos(t)])
    return out, [out * (50 + s * s / 260) + along * s for s in np.linspace(0, 58, 16)]


ROLL_END = (*(float(round(c, 3)) for c in _pulled()[1][-1]), 12.5)


def roll():
    """Masking tape lying on z = 0, its end pulled off to the right."""
    band = _lathe([(37, 0), (50, 0), (50, 25), (37, 25), (37, 1)])      # the short row at the foot of the hole keeps its hidden edge hidden
    core = strokes([[(40 * math.cos(a), 40 * math.sin(a), 25) for a in np.linspace(0, 2 * math.pi, 73)]], (0, 0, 1))
    out, path = _pulled()
    strip = W().polyline([tuple(p) for p in path] + [tuple(p + out * 1.2) for p in path[::-1]]).close().extrude(25)
    return [fuse([band, core], None, 'roll'), Part(strip, 'grey', 'strip', .1)]


# ---- cables

def usb_c(k=1.):
    """Plug along +x. The cable leaves it at the origin, towards -x."""
    grip = box(7, 29, -6, 6, -3.4, 3.4, 3.2, '|X').faces('<X').edges().fillet(1.2)
    parts = [Part(box(29, 36, -4.2, 4.2, -1.3, 1.3, 1.2, '|X'), 'dark', 'usb-c', .05),
             fuse([Part(grip, None, 'grip', .05), Part(cyl(2.9, 9, 'x', (-1, 0, 0)), None, 'relief', .05)], None, 'grip')]
    return put(parts, np.diag([k, k, k, 1.]))


def lightning(k=1.):
    """Plug along +x. The cable leaves it at the origin, towards -x."""
    grip = box(7, 24, -4.6, 4.6, -2.8, 2.8, 2.6, '|X').faces('<X').edges().fillet(1)
    parts = [Part(box(24, 31, -3.4, 3.4, -.8, .8, .7, '|X'), 'dark', 'lightning', .05),
             fuse([Part(grip, None, 'grip', .05), Part(cyl(2.6, 9, 'x', (-1, 0, 0)), None, 'relief', .05)], None, 'grip')]
    return put(parts, np.diag([k, k, k, 1.]))


# ---- where a page may point, and the flat places it may write on

def middle(corners):
    return tuple(float(round(c, 3)) for c in np.mean(corners, axis=0))


def wall_points(width=3000, height=2300, sheet_height=None):
    """POINTS of a wall of any size. With the sheet on it: also `sheet` and the four crosses."""
    _, _, w, h = _wall_size(width, height)
    out = {'middle': (0, 0, h / 2), 'top': (0, 0, h), 'foot': (0, 0, 0), 'top_left': (0, w / 2, h), 'top_right': (0, -w / 2, h),
           'bottom_right': (0, -w / 2, 0), 'bottom_left': (0, w / 2, 0)}
    if sheet_height is not None:
        out['sheet'] = (-PAPER, 0, sheet_height)
        out |= dict(zip(CROSSES, points(translate(0, 0, sheet_height), SHEET_CROSSES)))
    return out


def wall_faces(width=3000, height=2300):
    """FACES of a wall of any size."""
    p = wall_points(width, height)
    return {'front': tuple(p[k] for k in ('top_left', 'top_right', 'bottom_right', 'bottom_left'))}


def measure_points(length=150):
    """POINTS of a tape measure pulled out to any length."""
    return {'blade_start': (0, 0, .6), 'blade_end': (length, 0, .6), 'blade': (length / 2, 9.5, .6), 'tab': (5, 9.5, .7), 'case': (length + 36, -1, 33)}


def _upright(x0, x1, y0, y1, z0, z1):
    """The four upright faces of a box, each top left, top right, bottom right, bottom left as seen from in front of it."""
    at = {'front': ((x0, y0), (x1, y0)), 'right': ((x1, y0), (x1, y1)), 'back': ((x1, y1), (x0, y1)), 'left': ((x0, y1), (x0, y0))}
    return {k: ((*a, z1), (*b, z1), (*b, z0), (*a, z0)) for k, (a, b) in at.items()}


CROSSES = 'cross_top_left', 'cross_top_right', 'cross_bottom_right', 'cross_bottom_left'
_x, _y, _h = CRATE[0] / 2, CRATE[1] / 2, CRATE[2]
FACES = {                                                 # object -> name -> top left, top right, bottom right, bottom left as you read it
    'laptop': {'screen': tuple(LAPTOP_SCREEN)},
    'phone': {'screen': tuple(PHONE_SCREEN)},
    'sheet': {'page': tuple(on_page(u, v) for u, v in ((0, 0), (PAGE[0], 0), PAGE, (0, PAGE[1])))},
    'wall': wall_faces(),
    'crate': _upright(-_x, _x, -_y, _y, 0, _h),
    'card': {'label': ((-4.8, 8, 1), (4.8, 8, 1), (4.8, .8, 1), (-4.8, .8, 1))},
}
POINTS = {                                                # object -> name -> (x, y, z), in the frame of the object as its function draws it
    'laptop': {'usb_left': (-156, *USB), 'usb_right': (156, *USB), 'trackpad': (0, -64, 12), 'keyboard': (0, 32, 12), 'hinge': (0, 103, 12),
               'screen': middle(LAPTOP_SCREEN), 'lid_top': points(LID, [(0, 2.5, 212)])[0]},
    'phone': {'lightning': PHONE_PORT, 'camera': PHONE_CAMERA, 'screen': middle(PHONE_SCREEN), 'notch': (0, -3.8, 140.4), 'top': (0, 0, 146.7)},
    'sheet': {'middle': on_page(PAGE[0] / 2, PAGE[1] / 2), 'code': on_page(CODE[0] + CODE[2] / 2, CODE[1] + CODE[2] / 2), 'text': on_page(97, 219.4),
              **dict(zip(CROSSES, SHEET_CROSSES))},
    'wall': wall_points(),
    'crate': {'top': (0, 0, _h), 'tape_end': (_x, 0, _h - 75), **{k: middle(v) for k, v in FACES['crate'].items()}},
    'measure': measure_points(),
    'screwdriver': {'tip': (0, 0, 14), 'shaft': (36, 0, 14), 'grip': (110, 0, 14), 'grip_end': (148, 0, 14)},
    'card': {'contacts': (0, 12.7, 1), 'label': middle(FACES['card']['label']), 'notch': (-4.8, 8.5, 1)},
    'roll': {'hole': (0, 0, 25), 'top': (0, 45, 25), 'side': (-32.1, -38.3, 12.5), 'tape_end': ROLL_END},
    'usb_c': {'cable': (0, 0, 0), 'grip': (18, 0, 0), 'tip': (36, 0, 0)},
    'lightning': {'cable': (0, 0, 0), 'grip': (15.5, 0, 0), 'tip': (31, 0, 0)},
}
FACING = {'wall': 90, 'sheet': 90}
