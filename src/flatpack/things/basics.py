"""Plain shapes, fasteners and tools, for whatever the library does not have. Sizes in millimetres."""
from ..lineart import Part
from .shapes import W, box, cone, cyl


def block(x=200, y=120, z=80, round=0):
    return Part(box(-x / 2, x / 2, -y / 2, y / 2, 0, z, round, '|Z'), None, 'block')


def cylinder(d=60, h=100):
    return Part(cyl(d / 2, h), None, 'cylinder', 0.01 * d)


def pipe(d=60, h=200, wall=4):
    return Part(cyl(d / 2, h).cut(cyl(d / 2 - wall, h)), None, 'pipe', 0.01 * d)


def table(x=1200, y=700, z=740):
    b = box(-x / 2, x / 2, -y / 2, y / 2, z - 30, z, 15, '|Z')
    for a in (-x / 2 + 40, x / 2 - 100):
        for c in (-y / 2 + 40, y / 2 - 100):
            b = b.union(box(a, a + 60, c, c + 60, 0, z - 30))
    return Part(b, None, 'table')


def bolt(d=8, length=40):
    """Head up, thread down, with the underside of the head at z = 0."""
    b = cyl(d / 2, length, 'z', (0, 0, -length)).union(W().polygon(6, 1.85 * d).extrude(0.65 * d))
    for i in range(min(16, int(2.4 * length / d))):
        at = (0, 0, -length + (0.2 + 0.25 * i) * d)
        b = b.cut(cyl(0.55 * d, 0.1 * d, 'z', at).cut(cyl(0.43 * d, 0.1 * d, 'z', at)))
    return Part(b, None, 'bolt', 0.02 * d)


def bolt_points(d=8, length=40):
    return {'head': (0, 0, 0.65 * d), 'neck': (0, 0, 0), 'tip': (0, 0, -length)}


def nut(d=8):
    return Part(W().polygon(6, 1.85 * d).circle(d / 2).extrude(0.8 * d), None, 'nut', 0.02 * d)


def washer(d=8):
    return Part(W().circle(d).circle(0.54 * d).extrude(0.2 * d), None, 'washer', 0.02 * d)


def dowel(d=8, length=35):
    return Part(cyl(d / 2, length).edges().chamfer(0.12 * d), None, 'dowel', 0.02 * d)


def hexkey(size=5):
    """Hexagon key with its short leg down, the tip at 0, 0, 0."""
    k = size / 21.7
    path = W('XZ').lineTo(0, 100 * k).radiusArc((24 * k, 124 * k), 24 * k).lineTo(330 * k, 124 * k)
    return Part(W().polygon(6, 25 * k).sweep(path), None, 'hexkey', 0.02 * size)


def hexkey_points(size=5):
    return {'tip': (0, 0, 0), 'grip': (13 * size, 0, 5.7 * size)}


def wrench():
    """Torque wrench along x, its socket looking down."""
    b = cyl(15, 150, 'x')
    for x in range(12, 140, 14):
        b = b.cut(cyl(16, 4, 'x', (x, 0, 0)).cut(cyl(13, 4, 'x', (x, 0, 0))))
    b = b.union(cyl(9.5, 260, 'x', (150, 0, 0))).union(cyl(13, 26, 'x', (150, 0, 0)))
    b = b.union(cyl(27, 30, 'z', (430, 0, -15))).union(box(392, 414, -13, 13, -12, 12, 4, '|X'))
    return Part(b.union(cyl(19, 60, 'z', (430, 0, -74))), None, 'wrench')


def drill(bit=True):
    """Cordless drill that points to +x."""
    b = box(-90, 42, -22, 22, -26, 26, 12, '|X').union(box(-101, -88, -18, 18, -22, 22, 7, '|X'))
    b = b.union(box(-84, -53, -13, 13, -114, -18, 8, '|Z')).union(box(-106, -28, -22, 22, -146, -112, 7, '|Z'))
    b = b.union(cyl(18, 24, 'x', (42, 0, 0))).union(cone(16, 11, 31, 'x', (66, 0, 0)))
    b = b.union(box(-55, -44, -5, 5, -46, -26))
    if bit:
        b = b.union(cyl(3, 80, 'x', (97, 0, 0))).union(cone(3, 0.4, 5, 'x', (177, 0, 0)))
    return Part(b, None, 'drill', 0.3)


def drill_points(bit=True):
    return {'tip': (182 if bit else 97, 0, 0), 'trigger': (-44, 0, -36), 'grip': (-68, 0, -70), 'battery': (-67, 0, -129)}


def level():
    """Spirit level along x."""
    b = box(-300, 300, -14, 14, 0, 64, 5, '|X')
    b = b.cut(box(-52, 52, -20, 20, 34, 70)).union(cyl(12, 104, 'x', (-52, 0, 50)))
    for x in (-228, 228):
        b = b.cut(cyl(24, 40, 'y', (x, -20, 32))).union(cyl(9, 44, 'z', (x, 0, 10)))
    for x in (-15, 14):
        b = b.union(cyl(12.8, 2, 'x', (x, 0, 50)))
    return Part(b, None, 'level')


POINTS = {
    'block': {}, 'cylinder': {}, 'pipe': {}, 'table': {}, 'nut': {}, 'washer': {}, 'dowel': {},
    'bolt': bolt_points(),
    'hexkey': hexkey_points(),
    'wrench': {'socket': (430, 0, -74), 'grip': (75, 0, 0)},
    'drill': drill_points(),
    'level': {'bubble': (0, 0, 62)},
}
WAYS = {'bolt': {'neck': (0, 0, 1)}, 'hexkey': {'tip': (0, 0, -1)}, 'drill': {'tip': (1, 0, 0)}, 'wrench': {'socket': (0, 0, -1)}}
