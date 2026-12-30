"""Shapes the objects are made of, in millimetres."""
import cadquery as cq

W = cq.Workplane


def cyl(r, h, axis='z', at=(0, 0, 0)):
    """Cylinder that starts at `at` and grows along +axis."""
    d = {'x': (1, 0, 0), 'y': (0, 1, 0), 'z': (0, 0, 1)}[axis]
    return W(cq.Solid.makeCylinder(r, h, cq.Vector(*at), cq.Vector(*d)))


def box(x0, x1, y0, y1, z0, z1, r=0, edges=None):
    b = W().box(x1 - x0, y1 - y0, z1 - z0).translate(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2))
    return b.edges(edges).fillet(r) if r else b


def cone(r0, r1, h, axis='z', at=(0, 0, 0)):
    d = {'x': (1, 0, 0), 'y': (0, 1, 0), 'z': (0, 0, 1)}[axis]
    return W(cq.Solid.makeCone(r0, r1, h, cq.Vector(*at), cq.Vector(*d)))
