"""Reads a 3D file made of several parts and works out the order in which a person puts it together.

The object is taken apart and the result is reversed. A piece can leave along a direction if nothing still
in place is in its way: in any column along that direction the lowest point of the piece must not be under
the highest point of another. That is exact for a straight move, whatever the shapes.
"""

import itertools
import math
import re
import struct
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from xml.parsers import expat

import cadquery as cq
import cv2
import numpy as np
from numba import njit

from .lineart import Part, _fill

AXES = [(0, 0, 1), (0, 0, -1), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)]
VIEWS = [(a, e) for e in (24, -24, 52) for a in (-52, 38, -142, 128)]  # the first one is the usual one
CELLS = 160  # grid cells on the long side of a pair of pieces
MOST = 3_000_000  # corners and triangles in one .3mf: a tiny file can claim to hold billions


@dataclass
class Piece:
    part: Part  # mesh, in the place it has in the finished object
    kind: int  # same number = same shape, wherever it sits and however it is turned
    name: str  # from the file, cleaned up; '' if the file has none


@dataclass
class Step:
    pieces: list[int]  # the ones that go on in this step
    direction: tuple[float, float, float]  # unit vector away from the object: they are drawn lifted that way
    distance: float  # mm along it, enough to show a clear gap; 0 in the first step
    view: tuple[float, float]  # azimuth and elevation for Drawing, so that the new pieces are visible
    forced: bool  # nothing was free to move, so this place in the order is a guess


# --- names

SPACER = re.compile(r'spacer|stand-?off|distan[zc]|abstand|entretoise', re.I)
FASTENER = re.compile(
    r'\b(screws?|bolts?|nuts?|washers?|rivets?|vit[ei]|dad[oi]|rondell[ae]|bullon[ei]|schrauben?|'
    r'muttern?|scheiben?|vis|[eé]crous?|tornillos?|tuercas?|'
    r'(din|iso) ?\d+|m\d+(\.\d)? ?x ?\d+)\b',
    re.I,
)
NO_NAME = re.compile(
    r'(solid|body|bodies|part|component|compound|shape|object|assembly|mesh|unnamed|untitled|nauo|'
    r'brep|corpo|solido|körper|corps|cuerpo|实体|零件|open cascade.*|manifold.*|part feature|'
    r'[0-9a-f]{8}([ -][0-9a-f]{4}){3}[ -][0-9a-f]{12}|=>.*)?[ \d.:()]*',
    re.I,
)


def clean(name):
    """A name as a person would write it: no file ending, copy number, version or underscores."""
    name = re.sub(r'\.(step|stp|stl|3mf|sldprt|sldasm|ipt|iam|f3d)$', '', name.strip(), flags=re.I)
    name = re.sub(r'[_\s]+', ' ', name).strip()
    name = re.sub(r'( v\d+|:\d+| ?\(\d+\))+$', '', name).strip()
    return '' if NO_NAME.fullmatch(name) else name


# --- shapes


def _signature(v, t):
    """What does not change when a shape is moved and turned: sizes, and how lopsided it is on its own axes."""
    a, b, c = (v[t[:, k]] for k in range(3))
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    volume = abs(np.einsum('ij,ij->i', a, np.cross(b, c)).sum()) / 6
    # seven points per triangle integrate polynomials up to the third degree without error
    p = np.concatenate([(a + b + c) / 3, a, b, c, (a + b) / 2, (b + c) / 2, (c + a) / 2])
    w = np.concatenate([area * k / 60 for k in (27, 3, 3, 3, 8, 8, 8)]) / max(area.sum(), 1e-12)
    centre = w @ p
    p = p - centre
    spread, axes = np.linalg.eigh((p * w[:, None]).T @ p)
    if np.linalg.det(axes) < 0:
        axes[:, 0] *= -1
    spread = np.sqrt(np.maximum(spread, 0))
    q = p @ axes / max(spread[2], 1e-12)
    third = np.einsum('n,ni,nj,nk->ijk', w, q, q, q, optimize=True)
    return {'volume': volume, 'area': area.sum(), 'spread': spread, 'axes': axes, 'third': third, 'centre': centre}


def _same(p, q):
    """True for one shape in two places. A mirror image is another shape."""
    size = max(p['spread'][2], q['spread'][2])
    if (
        abs(p['volume'] - q['volume']) > 0.01 * max(p['volume'], q['volume'])
        or abs(p['area'] - q['area']) > 0.01 * max(p['area'], q['area'])
        or np.abs(p['spread'] - q['spread']).max() > 0.004 * size
    ):
        return False
    if np.diff(p['spread']).min() < 0.01 * size:  # round or square: its axes are not defined
        return True
    turns = [np.array(s) for s in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1))]
    return min(np.abs(p['third'] - np.einsum('ijk,i,j,k->ijk', q['third'], s, s, s)).max() for s in turns) < 0.02


def _is_screw(v, sign):
    """Round, and with a head: one end much wider than the longer rest."""
    for k in (2, 0):  # the long axis, or the short one of a flat screw
        axis = sign['axes'][:, k]
        r = v - sign['centre']
        h = r @ axis
        r = r - h[:, None] * axis
        turn = np.radians(np.arange(0, 180, 15))
        side = np.outer(np.cos(turn), sign['axes'][:, k - 1]) + np.outer(np.sin(turn), sign['axes'][:, k - 2])
        widths = np.ptp(r @ side.T, axis=0)
        if widths.max() > 1.17 * widths.min():
            continue
        r, h = np.linalg.norm(r, axis=1), (h - h.min()) / max(np.ptp(h), 1e-12)
        for up in (h, 1 - h):
            shank = r[up < 0.55]
            if len(shank) and shank.max() < 0.75 * r.max():
                return True
    return False


# --- which piece is in the way of which


def _paint(points, t, number, depth, ids):
    """Put a mesh into a depth buffer that keeps the highest point of each cell."""
    ids_in = np.full(len(t), number, np.int64)
    _fill(np.ascontiguousarray(points[t].reshape(-1, 9)), ids_in, depth, ids)


@njit(cache=True)
def _sweep(v, t, lo, cell, grid, mark):
    """Walk over a surface in small paces. Marks the grid cells it passes, or tells if it comes by a marked one."""
    nx, ny, nz = grid.shape
    for f in range(t.shape[0]):
        a, b, c = v[t[f, 0]], v[t[f, 1]], v[t[f, 2]]
        out = False
        for k in range(3):
            top = lo[k] + grid.shape[k] * cell
            if max(a[k], b[k], c[k]) < lo[k] or min(a[k], b[k], c[k]) > top:
                out = True
        if out:
            continue
        n = int(max(np.abs(b - a).max(), np.abs(c - a).max(), np.abs(c - b).max()) / (0.7 * cell)) + 1
        for i in range(n + 1):
            for j in range(n + 1 - i):
                x = int(np.floor((a[0] + (b[0] - a[0]) * i / n + (c[0] - a[0]) * j / n - lo[0]) / cell))
                y = int(np.floor((a[1] + (b[1] - a[1]) * i / n + (c[1] - a[1]) * j / n - lo[1]) / cell))
                z = int(np.floor((a[2] + (b[2] - a[2]) * i / n + (c[2] - a[2]) * j / n - lo[2]) / cell))
                if x < 0 or y < 0 or z < 0 or x >= nx or y >= ny or z >= nz:
                    continue
                if mark:
                    grid[x, y, z] = 1
                elif grid[max(x - 1, 0) : x + 2, max(y - 1, 0) : y + 2, max(z - 1, 0) : z + 2].any():
                    return True
    return False


@njit(cache=True)
def _inside(p, v, t):
    """True if a point is in the material of a closed mesh: a line up from it crosses the surface an odd time."""
    odd = False
    for f in range(t.shape[0]):
        a, b, c = v[t[f, 0]], v[t[f, 1]], v[t[f, 2]]
        area = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        if area == 0:
            continue
        s = ((p[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (p[1] - a[1])) / area
        r = ((b[0] - a[0]) * (p[1] - a[1]) - (p[0] - a[0]) * (b[1] - a[1])) / area
        if s >= 0 and r >= 0 and s + r < 1 and a[2] + s * (b[2] - a[2]) + r * (c[2] - a[2]) > p[2]:
            odd = not odd
    return odd


class _Bodies:
    """Meshes seen along a few directions. Every question about two of them is answered once and kept."""

    def __init__(self, meshes, size, tol):
        self.v, self.t = [m[0] for m in meshes], [m[1] for m in meshes]
        self.n, self.tol, self.reach = len(meshes), tol, 0.002 * size + 2 * tol
        self.frames, self.seen, self.box = [], [], []
        self.pairs, self.ways = {}, {}
        self.holes = set()  # (view, i, j): i goes through j, but j has no hole
        for d in AXES[::2]:
            self.along(d)
        self.lo = np.array([v.min(0) for v in self.v])
        self.hi = np.array([v.max(0) for v in self.v])
        self.size = np.linalg.norm(self.hi - self.lo, axis=1)

    def along(self, d):
        """(view, sign) of a direction. A view holds the meshes turned so that the direction is their z."""
        d = np.asarray(d, float)
        for k, frame in enumerate(self.frames):
            if abs(frame[2] @ d) > 0.9998:
                return k, 1 if frame[2] @ d > 0 else -1
        side = np.cross(d, np.eye(3)[np.argmin(np.abs(d))])
        side /= np.linalg.norm(side)
        frame = np.stack([side, np.cross(d, side), d])
        self.frames.append(frame)
        self.seen.append([v @ frame.T for v in self.v])
        self.box.append((np.array([s.min(0) for s in self.seen[-1]]), np.array([s.max(0) for s in self.seen[-1]])))
        return len(self.frames) - 1, 1

    def _depths(self, k, i, lo, cell, w, h):
        """Lowest and highest point of a piece in each column, inside one window."""
        p = self.seen[k][i]
        p = np.column_stack([(p[:, :2] - lo) / cell - 0.5, p[:, 2]])
        high, low, no = np.full((h, w), -1e18), np.full((h, w), -1e18), np.empty((h, w), np.int64)
        t = self.t[i]
        if len(t) > 500:  # only the triangles that come into the window
            out = np.packbits(np.column_stack([p[:, 0] < 0, p[:, 0] > w, p[:, 1] < 0, p[:, 1] > h]), axis=1)[:, 0]
            t = t[(out[t[:, 0]] & out[t[:, 1]] & out[t[:, 2]]) == 0]
        _paint(p, t, 0, high, no)
        p[:, 2] *= -1
        _paint(p, t, 0, low, no)
        return -low, high

    def meet(self, k, i, j):
        """For i < j: mm2 of j over i, and mm2 of i over j."""
        if (k, i, j) in self.pairs:
            return self.pairs[k, i, j]
        lo, hi = self.box[k]
        a, b = np.maximum(lo[i], lo[j]), np.minimum(hi[i], hi[j])
        out = (0.0, 0.0)
        if min(b[:2] - a[:2]) > 2 * self.tol:
            cell = max(b[:2] - a[:2]) / CELLS
            w, h = (max(2, math.ceil(x)) for x in (b[:2] - a[:2]) / cell)
            (ilo, ihi), (jlo, jhi) = (self._depths(k, n, a[:2], cell, w, h) for n in (i, j))
            both = (ihi > -1e17) & (jhi > -1e17)
            if both.any():
                over, under = both & (jhi > ilo + 2 * self.tol), both & (ihi > jlo + 2 * self.tol)
                # threads and press fits overlap in a thin ring: what is thinner than `fit` does not count
                fit = min(0.8, 0.1 * min((hi - lo)[i, :2].min(), (hi - lo)[j, :2].min()))
                brush = np.ones((max(2, round(fit / cell)),) * 2, np.uint8)
                out = [
                    np.count_nonzero(cv2.erode(np.pad(m, 1).astype(np.uint8), brush, borderValue=0)) * cell**2
                    for m in (over, under)
                ]
        self.pairs[k, i, j] = out
        return out

    def way(self, i, d):
        """What is in the way of piece i along d: a bit mask, and mm2 for each."""
        k, sign = self.along(d)
        if (i, k, sign) not in self.ways:
            lo, hi = self.box[k]
            ahead = hi[:, 2] > lo[i, 2] + 2 * self.tol if sign > 0 else lo[:, 2] < hi[i, 2] - 2 * self.tol
            shared = (np.minimum(hi, hi[i]) - np.maximum(lo, lo[i]))[:, :2].min(1)
            near = ahead & (shared > 2 * self.tol)
            mask, area = 0, {}
            for j in np.flatnonzero(near).tolist():
                if j == i or (k, i, j) in self.holes:
                    continue
                over, under = self.meet(k, min(i, j), max(i, j))
                mm2 = over if (i < j) == (sign > 0) else under
                if mm2 > 0.01 * self.smaller(k, i, j):  # parts drawn a hair too large still go together
                    mask |= 1 << j
                    area[j] = mm2
            self.ways[i, k, sign] = mask, area
        return self.ways[i, k, sign]

    def smaller(self, k, i, j):
        """Mm2 of the smaller of two pieces, as a rectangle in one view."""
        lo, hi = self.box[k]
        return (hi[[i, j]] - lo[[i, j]])[:, :2].prod(1).min()

    def snag(self, i, d, left):
        """How badly the worst piece in the way of i holds it, as a share of the smaller of the two."""
        k = self.along(d)[0]
        return max((a / self.smaller(k, i, j) for j, a in self.way(i, d)[1].items() if left >> j & 1), default=0.0)

    def pierced(self, i, centre, axis, others):
        """Look for pieces that i runs through without a hole: files often leave it out. They are not in its way."""
        k = self.along(axis)[0]
        h = (self.v[i] - centre) @ axis
        for at in np.linspace(h.min(), h.max(), 13)[1:-1]:
            p = centre + axis * at + self.tol * np.array([0.137, 0.071, 0.0])
            if not _inside(p, self.v[i], self.t[i]):
                continue
            for j in _bits(others):
                if (k, i, j) not in self.holes and _inside(p, self.v[j], self.t[j]):
                    self.holes |= {(k, i, j), (k, j, i)}

    def near(self, i, j, reach):
        """True if the surfaces of two pieces come closer than about `reach` somewhere."""
        a, b = np.maximum(self.lo[i], self.lo[j]) - reach, np.minimum(self.hi[i], self.hi[j]) + reach
        if (b <= a).any():
            return False
        cell = max(reach, (np.prod(b - a) / 4e6) ** (1 / 3))
        grid = np.zeros([math.ceil(x) + 1 for x in (b - a) / cell], np.uint8)
        _sweep(self.v[i], self.t[i], a, cell, grid, True)
        return _sweep(self.v[j], self.t[j], a, cell, grid, False)

    def touching(self, loose=False):
        """For each piece a bit mask of the ones it touches. With `loose` nobody is left alone."""
        out = [0] * self.n
        for i, j in itertools.combinations(range(self.n), 2):
            if self.near(i, j, self.reach):
                out[i] |= 1 << j
                out[j] |= 1 << i
        for i in range(self.n):
            reach = self.reach
            while loose and self.n > 1 and not out[i]:
                reach *= 3
                for j in range(self.n):
                    if j != i and self.near(i, j, reach):
                        out[i] |= 1 << j
                        out[j] |= 1 << i
        return out

    def travel(self, i, d, others):
        """How far piece i has to go along d to be past the ones it touches."""
        k, sign = self.along(d)
        lo, hi = self.box[k]
        far = 0.0
        for j in _bits(others):
            if (np.minimum(hi[i], hi[j]) - np.maximum(lo[i], lo[j]))[:2].min() > 2 * self.tol:
                far = max(far, hi[j, 2] - lo[i, 2] if sign > 0 else hi[i, 2] - lo[j, 2])
        return far


def _bits(mask):
    while mask:
        low = mask & -mask
        yield low.bit_length() - 1
        mask ^= low


def _mask(items):
    out = 0
    for i in items:
        out |= 1 << i
    return out


def _reached(start, touch, allowed):
    """Everything that holds on to `start` through the pieces in `allowed`."""
    seen, edge = 0, start & allowed
    while edge:
        seen |= edge
        grown = 0
        for i in _bits(edge):
            grown |= touch[i]
        edge = grown & allowed & ~seen
    return seen


# --- reading files


@dataclass
class _Solid:
    v: np.ndarray
    t: np.ndarray
    name: str  # its own, '' if it has none
    group: tuple  # nodes of the product tree above it, from the top
    single: bool = False  # a product of its own, so never a crumb of something else


def _welded(v, t):
    """One vertex where several triangles meet, as `mesh` in lineart does."""
    _, first, inverse = np.unique(np.round(v, 3), axis=0, return_index=True, return_inverse=True)
    t = inverse.reshape(-1)[t]
    return v[first], t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 2] != t[:, 0])]


def _outline(shape):
    """Points on the edges of a shape: quick, and close to its size, where the box of a spline can be miles off."""
    out = []
    for e in shape.Edges():
        try:
            c = e._geomAdaptor()
            a, b = c.FirstParameter(), c.LastParameter()
            if math.isfinite(a) and math.isfinite(b):
                out += [c.Value(a + (b - a) * k / 4) for k in range(4)]
        except Exception:  # an edge without a curve, such as the tip of a cone
            continue
    if not out:
        b = shape.BoundingBox()
        return np.array([[b.xmin, b.ymin, b.zmin], [b.xmax, b.ymax, b.zmax]])
    return np.array([(p.X(), p.Y(), p.Z()) for p in out])


def _from_step(path):
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.Interface import Interface_Static
    from OCP.STEPCAFControl import STEPCAFControl_Reader
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.TDataStd import TDataStd_Name
    from OCP.TDF import TDF_Label, TDF_LabelSequence
    from OCP.TDocStd import TDocStd_Document
    from OCP.TopAbs import TopAbs_FACE, TopAbs_SHELL, TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.XCAFDoc import XCAFDoc_DocumentTool, XCAFDoc_ShapeTool

    doc = TDocStd_Document(TCollection_ExtendedString('flatpack'))
    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)
    Interface_Static.SetIVal_s('read.stepcaf.subshapes.name', 1)  # names of the solids inside one product
    if reader.ReadFile(str(path)) != IFSelect_RetDone or not reader.Transfer(doc):
        raise ValueError(f'cannot read {path}')
    tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())

    def name(label):
        n = TDataStd_Name()
        return clean(n.Get().ToExtString()) if label.FindAttribute(TDataStd_Name.GetID_s(), n) else ''

    def listed(fill):
        seq = TDF_LabelSequence()
        fill(seq)
        return [seq.Value(i) for i in range(1, seq.Length() + 1)]

    def solids(shape):
        for what in (TopAbs_SOLID, TopAbs_SHELL, TopAbs_FACE):
            walk, out = TopExp_Explorer(shape, what), []
            while walk.More():
                out.append(walk.Current())
                walk.Next()
            if out:
                return out
        return []

    found, count = [], itertools.count()

    def visit(label, place, above, called):
        target = TDF_Label()
        if XCAFDoc_ShapeTool.GetReferredShape_s(label, target):
            place, called = place * XCAFDoc_ShapeTool.GetLocation_s(label), name(label) or called
            label = target
        called = name(label) or called
        above = (*above, next(count))
        if XCAFDoc_ShapeTool.IsAssembly_s(label):
            for part in listed(lambda seq: XCAFDoc_ShapeTool.GetComponents_s(label, seq)):
                visit(part, place, above, '')
            return
        inside = solids(XCAFDoc_ShapeTool.GetShape_s(label))
        for s in inside:
            sub, own = TDF_Label(), ''
            if len(inside) > 1 and tool.FindSubShape(label, s, sub):
                own = name(sub)
            # in a file that is one single product its name is the name of the object, not of the solids
            own = own or ('' if len(inside) > 1 and len(tops) == 1 and len(above) == 1 else called)
            found.append((cq.Shape.cast(s.Moved(place)), own, above, len(inside) == 1))

    tops = listed(tool.GetFreeShapes)
    for top in tops:
        visit(top, TopLoc_Location(), (), '')
    if not found:
        return []
    boxes = [_outline(shape) for shape, *_ in found]
    size = np.linalg.norm(np.ptp(np.concatenate(boxes), axis=0))
    out = []
    for (shape, own, above, single), box in zip(found, boxes, strict=True):
        v, t = _triangles(shape, size, np.linalg.norm(np.ptp(box, axis=0)) < 0.12 * size)
        if len(t):
            out.append(_Solid(v, t, own, above, single))
    return out


def _triangles(shape, size, small):
    """The mesh of a solid. Detail much smaller than the object is left coarse, or a thread costs more than a wing."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.BRepTools import BRepTools
    from OCP.IMeshTools import IMeshTools_Parameters
    from OCP.TopAbs import TopAbs_REVERSED
    from OCP.TopLoc import TopLoc_Location

    how = IMeshTools_Parameters()
    how.Deflection, how.Angle, how.MinSize = size / 2500, 0.4 if small else 0.2, size / 400
    BRepMesh_IncrementalMesh(shape.wrapped, how)
    if not BRepTools.Triangulation_s(shape.wrapped, size):  # some face failed: once more without the shortcut
        how.MinSize = -1
        BRepMesh_IncrementalMesh(shape.wrapped, how)
    points, corners = [], []
    for f in shape.Faces():
        place = TopLoc_Location()
        poly = BRep_Tool.Triangulation_s(f.wrapped, place)
        if poly is None:
            continue
        turn, start = place.Transformation(), len(points)
        nodes = [poly.Node(i).Transformed(turn) for i in range(1, poly.NbNodes() + 1)]
        points += [(p.X(), p.Y(), p.Z()) for p in nodes]
        flip = f.wrapped.Orientation() == TopAbs_REVERSED
        for tri in poly.Triangles():
            a, b, c = tri.Get()
            corners.append((start + a - 1, start + (c if flip else b) - 1, start + (b if flip else c) - 1))
    if not corners:
        return np.zeros((0, 3)), np.zeros((0, 3), int)
    return _welded(np.array(points), np.array(corners))


def _from_stl(path):
    raw = path.read_bytes()
    count = struct.unpack('<I', raw[80:84])[0] if len(raw) >= 84 else -1
    if len(raw) == 84 + 50 * count:
        row = np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('x', '<u2')])
        v = np.frombuffer(raw, row, count, 84)['v'].reshape(-1, 3).astype(float)
    else:
        found = re.findall(rb'vertex\s+(\S+)\s+(\S+)\s+(\S+)', raw)
        v = np.array(found, dtype='S32').astype(float).reshape(-1, 3)
    if not len(v) or len(v) % 3:
        raise ValueError(f'cannot read {path}')
    v, t = _welded(v, np.arange(len(v)).reshape(-1, 3))
    return _Solid(v, t, clean(path.stem), (path.name,), True)


def _check(text, path):
    """Reads through the text of a 3MF without keeping any of it, and refuses what would fill the memory."""
    left = MOST

    def count(*_):
        nonlocal left
        left -= 1
        if left < 0:
            raise ValueError(f'{path} is too large')

    def refuse(*_):  # never in a real 3MF, and what a DOCTYPE declares can grow without end
        raise ValueError(f'{path} is not a plain 3MF')

    reader = expat.ParserCreate()
    reader.StartElementHandler = count
    reader.StartDoctypeDeclHandler = refuse
    reader.Parse(text, True)


def _from_3mf(path):
    """The objects on the plate of a 3MF. An object made of several others stays one piece."""
    try:
        with zipfile.ZipFile(path) as z:
            model = next(i for i in z.infolist() if i.filename.lower().endswith('.model'))
            if model.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                raise ValueError(f'{path} is not a plain 3MF')
            if model.file_size > 100 * MOST:  # bytes: a corner or a triangle takes fewer than 100
                raise ValueError(f'{path} is too large')
            text = z.read(model)
        _check(text, path)
        root = ET.fromstring(text)
    except (zipfile.BadZipFile, StopIteration, ET.ParseError, expat.ExpatError):
        raise ValueError(f'cannot read {path}') from None
    unit = {'micron': 0.001, 'centimeter': 10, 'inch': 25.4, 'foot': 304.8, 'meter': 1000}.get(root.get('unit'), 1)
    objects = {o.get('id'): o for o in root.iterfind('{*}resources/{*}object')}

    items = root.findall('{*}build/{*}item')

    @cache
    def weight(own):
        """How many corners and triangles an object has, with those of the objects inside it."""
        if own not in objects:
            return 1
        inside = sum(weight(c.get('objectid')) for c in objects[own].iterfind('{*}components/{*}component'))
        return inside + sum(1 for _ in objects[own].iter())

    try:
        if sum(weight(i.get('objectid')) for i in items) > MOST:
            raise ValueError(f'{path} is too large')
    except RecursionError:
        raise ValueError(f'{path} has an object inside itself') from None

    def built(item):
        if any(k.endswith('}path') for k in item.attrib):
            raise ValueError(f'{path} keeps its parts in several files. Save each part as .stl, all in one folder')
        o = objects[item.get('objectid')]
        m = np.array((item.get('transform') or '1 0 0 0 1 0 0 0 1 0 0 0').split(), float)
        parts = [built(c) for c in o.iterfind('{*}components/{*}component')]
        for body in o.iterfind('{*}mesh'):
            parts.append(
                (
                    np.array([[float(p.get(k)) for k in 'xyz'] for p in body.iterfind('{*}vertices/{*}vertex')]),
                    np.array(
                        [[int(f.get(k)) for k in ('v1', 'v2', 'v3')] for f in body.iterfind('{*}triangles/{*}triangle')]
                    ),
                )
            )
        start = np.cumsum([0] + [len(v) for v, _ in parts])
        v = np.concatenate([v for v, _ in parts]) @ m[:9].reshape(3, 3) + m[9:]
        return v, np.concatenate([t + s for (_, t), s in zip(parts, start, strict=False)])

    out = []
    for i, item in enumerate(items):
        v, t = built(item)
        out.append(_Solid(*_welded(v * unit, t), clean(objects[item.get('objectid')].get('name') or ''), (i,), True))
    return out


def _items(solids, bodies, signs, size):
    """Groups of solids that a person holds as one thing."""
    touch = bodies.touching()
    reach = bodies.reach
    boxes = [
        _mask(np.flatnonzero(((bodies.lo <= hi + reach) & (bodies.hi >= lo - reach)).all(1)).tolist())
        for lo, hi in zip(bodies.lo, bodies.hi, strict=True)
    ]

    def clusters(ids, touch):
        left, out = _mask(ids), []
        while left:
            out.append(_reached(left & -left, touch, left))
            left &= ~out[-1]
        return out

    def small(ids):
        return np.linalg.norm(bodies.hi[ids].max(0) - bodies.lo[ids].min(0)) < 0.5 * size

    def alike(ids):
        """A few equal shapes side by side are pieces to put together; a pack of many, such as cells, is not."""
        return 1 < len(ids) <= 8 and all(_same(signs[ids[0]], signs[i]) for i in ids)

    def split(ids, depth):
        """A product that hangs together and is small next to the object is bought as it is; others are opened."""
        if len(ids) == 1:
            return [ids]
        nested = any(len(solids[i].group) > depth for i in ids)
        parts = clusters(ids, boxes if nested else touch)  # a rotor hangs in its stator without touching it
        if len(parts) == 1 and small(ids) and (nested or not alike(ids)):
            return [ids]
        deeper = {}
        for i in ids:
            deeper.setdefault(solids[i].group[: depth + 1], []).append(i)
        if nested:
            return [part for g in deeper.values() for part in split(g, depth + 1)]
        out = []
        for c in (list(_bits(c)) for c in parts):
            out += [c] if small(c) and not alike(c) else [[i] for i in c]
        return out

    top = {}
    for i, s in enumerate(solids):
        top.setdefault(s.group[:1], []).append(i)
    items = [part for g in top.values() for part in split(g, 1)] if len(top) > 1 else split(list(range(len(solids))), 1)
    if len(items) == 1 and len(solids) > 1:  # the whole file is one thing: show what it is made of
        items = [[i] for i in range(len(solids))]

    # two halves of a clamp are not one thing if together they could never get around what they hold
    def locked(ids, j):
        return all(any(j_in_way(i, j, k, up) for i in ids) for k in range(3) for up in (True, False))

    def j_in_way(i, j, k, up):
        over, under = bodies.meet(k, min(i, j), max(i, j))
        return (over if (i < j) == up else under) > 0

    opened = []
    for item in items:
        held = _mask(item)
        beside = list(_bits(_mask(j for i in item for j in _bits(touch[i])) & ~held)) if 1 < len(item) <= 8 else []
        clamp = any(locked(item, j) and not any(locked([i], j) for i in item) for j in beside)
        opened += [[i] for i in item] if clamp else [item]
    items = opened

    # crumbs: solids without a product of their own that sit on something much bigger
    host = list(range(len(items)))
    where = {i: n for n, item in enumerate(items) for i in item}
    lone = [n for n, item in enumerate(items) if len(item) == 1 and not solids[item[0]].single]
    screws = {
        n
        for n in lone
        if FASTENER.search(solids[items[n][0]].name) or _is_screw(solids[items[n][0]].v, signs[items[n][0]])
    }
    guests = {}
    for n in lone:
        i = items[n][0]
        near = [j for j in _bits(touch[i]) if where[j] != n and bodies.size[j] > 2.5 * bodies.size[i]]
        if n in screws or not near:
            continue
        j = max(near, key=lambda j: bodies.size[j])
        if bodies.size[i] < 0.04 * bodies.size[j] and signs[i]['volume'] < 0.005 * signs[j]['volume']:
            host[n] = where[j]
        else:
            guests.setdefault(where[j], []).append(n)
    for n, sitting in guests.items():  # a crowd of different things on one plate is a circuit board
        kinds = []
        for g in sitting:
            sign = signs[items[g][0]]
            if not any(_same(sign, k) for k in kinds):
                kinds.append(sign)
        if len(sitting) >= 12 and len(kinds) >= 6 and len(sitting) < len(items) - 1:
            for g in sitting:
                host[g] = n
    out = {}
    for n, item in enumerate(items):
        while host[n] != n:
            n = host[n]
        out.setdefault(n, []).extend(item)
    # the main solid first: it gives the name
    return [sorted(item, key=lambda i: -signs[i]['volume']) for item in out.values()]


def load(path, up='z'):
    """The pieces of a .step, .stp, .stl or .3mf file, or of a folder with one .stl per piece."""
    path = Path(path)
    turns = {'x': [(0, 0, -1), (0, 1, 0), (1, 0, 0)], 'y': [(1, 0, 0), (0, 0, -1), (0, 1, 0)], 'z': np.eye(3)}
    axis = np.array(turns.get(up.lstrip('-'), ()), float)
    if not len(axis):
        raise ValueError(f"up is 'x', 'y' or 'z', with a '-' if it points down, not {up!r}")
    if up.startswith('-'):
        axis = np.diag([1, -1, -1]) @ axis
    if path.is_dir():
        solids = [_from_stl(p) for p in sorted(path.iterdir()) if p.suffix.lower() == '.stl']
    elif path.suffix.lower() in ('.step', '.stp'):
        solids = _from_step(path)
    elif path.suffix.lower() == '.3mf':
        solids = _from_3mf(path)
    elif path.suffix.lower() == '.stl':
        solids = [_from_stl(path)]
    else:
        raise ValueError(f'{path} is not a .step, .stp, .stl or .3mf file or a folder of .stl')
    if not solids:
        raise ValueError(f'no solids in {path}')
    for s in solids:
        s.v = s.v @ axis.T
    floor = min(s.v[:, 2].min() for s in solids)
    for s in solids:
        s.v = s.v - [0, 0, floor]
    size = np.linalg.norm(np.ptp(np.array([f(s.v, axis=0) for s in solids for f in (np.min, np.max)]), axis=0))
    signs = [_signature(s.v, s.t) for s in solids]
    items = _items(solids, _Bodies([(s.v, s.t) for s in solids], size, size / 2500), signs, size)

    pieces, known = [], []
    for item in items:
        start = np.cumsum([0] + [len(solids[i].v) for i in item])
        v = np.concatenate([solids[i].v for i in item])
        t = np.concatenate([solids[i].t + s for i, s in zip(item, start, strict=False)])
        sign = signs[item[0]] if len(item) == 1 else _signature(v, t)
        kind = next((k for k, other in enumerate(known) if _same(sign, other)), len(known))
        if kind == len(known):
            known.append(sign)
        part = Part.raw(v, t, None, solids[item[0]].name)
        pieces.append(Piece(part, kind, part.name))
    # 'screw 1' to 'screw 4' of one kind are all called 'screw'
    stem = [re.sub(r'[ .-]?\d+$', '', p.name) for p in pieces]
    for k in range(len(known)):
        same = [i for i, p in enumerate(pieces) if p.kind == k]
        if len({pieces[i].name for i in same}) > 1 and len({stem[i] for i in same}) == 1:
            for i in same:
                pieces[i].name = pieces[i].part.name = stem[i]
    return pieces


# --- the order


@dataclass
class _Stage:
    """A step while the plan is being made."""

    pieces: list
    d: tuple
    forced: bool = False


class _Plan:
    def __init__(self, pieces):
        self.pieces = pieces
        v = [p.part.v for p in pieces]
        size = self.size = np.linalg.norm(np.ptp(np.concatenate(v), axis=0))
        self.bodies = _Bodies([(p.part.v, p.part.t) for p in pieces], size, size / 2500)
        self.touch = self.bodies.touching(loose=True)
        self.signs = [_signature(p.part.v, p.part.t) for p in pieces]
        self.screws = _mask(i for i, p in enumerate(pieces) if self._fastens(i, p))
        for i, sign in enumerate(self.signs):
            thin, wide, long = sign['spread']
            if self.bodies.size[i] < 0.5 * size and thin > 0.8 * wide and wide < 0.5 * long:  # a round pin
                self.bodies.pierced(i, sign['centre'], sign['axes'][:, 2], self.touch[i])
        self.used = []  # views so far
        self.accepted = {}  # what a forced piece is allowed to cut
        self.needs = [0] * len(pieces)  # what a fastener holds, so it comes after them

    def _fastens(self, i, p):
        if p.name and SPACER.search(p.name):
            return False
        if p.name and FASTENER.search(p.name):
            return True
        return bool(self.bodies.size[i] < 0.1 * self.size and _is_screw(p.part.v, self.signs[i]))

    def base(self):
        """The big low piece that most others hold on to."""
        b, n = self.bodies, range(len(self.pieces))
        held = [(self.touch[i] & ~self.screws).bit_count() for i in n]
        fit = [i for i in n if held[i] * 3 >= max(held) and not self.screws >> i & 1] or list(n)
        ground = np.prod((b.hi - b.lo)[:, :2], axis=1)
        wide = [i for i in fit if ground[i] >= 0.6 * max(ground[j] for j in fit)]
        return min(wide, key=lambda i: (round(b.lo[i, 2] / (0.01 * self.size)), -held[i], -ground[i], i))

    def best_way(self, i, left, dirs):
        """The direction in which piece i is clear of the others soonest, and if the way is long; or None."""
        free = [d for d in dirs if not self.bodies.way(i, d)[0] & left]
        if not free:
            return None
        cost = {(0, 0, 1): 1.0, (0, 0, -1): 1.2}
        far = {d: self.bodies.travel(i, d, self.touch[i] & left) for d in free}
        d = min(free, key=lambda d: (far[d] + 0.05 * self.size) * cost.get(d, 1.3))
        k = self.bodies.along(d)[0]
        long = far[d] > self.bodies.box[k][1][i, 2] - self.bodies.box[k][0][i, 2] + 0.03 * self.size
        return d, bool(long)

    def own_axes(self, left):
        """Directions of the pieces themselves, for the ones that sit at an angle."""
        out = []
        for i in _bits(left):
            for d in self.signs[i]['axes'].T:
                if np.abs(d).max() < 0.9998 and all(abs(d @ o) < 0.9998 for o in out):
                    out.append(d)
        return [tuple(float(x) for x in s * d) for d in out[:24] for s in (1, -1)]

    def apart(self):
        """Take everything off the base, one group at a time, and return the stages from first on to last on."""
        base = self.base()
        left, out, last = _mask(range(len(self.pieces))), [], None
        while left != 1 << base:
            loose = [i for i in _bits(left) if i != base]
            ways = {i: w for i in loose if (w := self.best_way(i, left, AXES))}
            block = self.block(left, base, True) if all(long for _, long in ways.values()) else None
            if not ways and not block:
                slanted = self.own_axes(left)
                ways = {i: w for i in loose if (w := self.best_way(i, left, slanted))}
            forced, group = False, None
            if ways and not block:
                group = self._next(ways, left, base, last)
                d = ways[group[0]][0]
                if self.hanging(group, left, base):  # better a whole motor than what the motor stands on
                    block = self.block(left, base, False)
                    if block and (self.comes_apart(block[0]) or self.hanging(block[0], left, base)):
                        block = None
            elif not block:
                group, d = self.stuck(loose, left, 0.05) or self.block(left, base, False) or self.stuck(loose, left)
                forced = len(group) == 1 or not self.comes_apart(group)
                if len(group) == 1:
                    self.accepted[group[0]] = self.bodies.way(group[0], d)[0] & left
            if block:
                group, d = block
                forced = not self.comes_apart(group)
            for i in group:
                left &= ~(1 << i)
            for i in group:
                if self.screws >> i & 1:
                    self.needs[i] = self.touch[i] & left & ~self.screws
            out.append(_Stage(group, d, forced))
            last = d
        return [_Stage([base], AXES[0]), *reversed(out)]

    def stuck(self, loose, left, most=math.inf):
        """The piece that is held the least, with its direction, or None if they are all held by more than `most`."""
        held = {(i, d): self.bodies.snag(i, d, left) for i in loose for d in AXES}
        i, d = min(held, key=lambda c: (round(held[c], 2), self.bodies.travel(*c, self.touch[c[0]] & left)))
        return ([i], d) if held[i, d] <= most else None

    def hanging(self, group, left, base):
        """How many pieces hang in the air without this group."""
        mask = _mask(group)
        held = _reached(1 << base, self.touch, left)
        return (held & ~_reached(1 << base, self.touch, left & ~mask) & ~mask).bit_count()

    def block(self, left, base, equal):
        """A few pieces that hold each other and leave together, with their direction, or None."""
        found = []
        for d in AXES[:2] if equal else AXES:
            for i in _bits(left & ~(1 << base)):
                group, new = 1 << i, 1 << i
                while new and not group >> base & 1 and group.bit_count() <= 8:
                    more = 0
                    for j in _bits(new):
                        more |= self.bodies.way(j, d)[0] & left
                    new = more & ~group
                    group |= new
                ids = list(_bits(group))
                if (
                    group >> base & 1
                    or not 1 < len(ids) <= 8
                    or len(ids) * 2 > len(self.pieces)
                    or equal
                    and len({self.pieces[j].kind for j in ids}) > 1
                ):
                    continue
                away = np.array(d)
                top = self.bodies.hi[ids].max(0) @ np.maximum(away, 0) - self.bodies.lo[ids].min(0) @ np.maximum(
                    -away, 0
                )
                found.append((len(ids), -round(float(top), 3), ids, d))
        return min(found)[2:] if found else None

    def comes_apart(self, group):
        """True if the pieces of a block can be put together before it goes on."""
        left = _mask(group)
        while left & (left - 1):
            free = [i for i in _bits(left) if any(not self.bodies.way(i, d)[0] & left for d in AXES)]
            if not free:
                return False
            left &= ~(1 << free[0])
        return True

    def _next(self, ways, left, base, last):
        """The piece to take off now, with the identical ones that leave the same way."""
        b = self.bodies

        def key(i):
            d, long = ways[i]
            k, sign = b.along(d)
            top = b.box[k][1][i, 2] if sign > 0 else -b.box[k][0][i, 2]
            pins = 0 if self.screws >> i & 1 else self.touch[i] & left & self.screws
            held = 2 if any(j in ways for j in _bits(pins)) else int(pins > 0)
            side = d not in AXES[:2]
            turn = 0 if d == last else {(0, 0, -1): 1, (0, 0, 1): 2}.get(d, 3)  # what goes on from below is last
            # one of four screws that comes free before the others waits for them
            beside = [
                j
                for j in _bits(left)
                if self.pieces[j].kind == self.pieces[i].kind and abs(b.box[k][0][i, 2] - b.box[k][0][j, 2]) < b.reach
            ]
            alone = any(j not in ways or ways[j][0] != d for j in beside)
            # further than its own length: it is slipped in sideways, and may lift off once more is out of the way
            return long, held == 2, alone, side, held, turn, -round(top / (0.02 * self.size)), b.size[i]

        # identical pieces are judged together: three of four screws can go, but the last one still holds the board
        keys, groups = {i: key(i) for i in ways}, {}
        for i in sorted(ways, key=keys.get):
            groups.setdefault((ways[i][0], self.pieces[i].kind, keys[i][:5]), []).append(i)
        best = None
        for group in groups.values():
            n = self.hanging(group, left, base)
            if best is None or n < best[0]:
                best = n, group
            if n == 0:
                break
        return best[1]

    def harm(self, stages, i, j, early, d):
        """What goes wrong if stages i < j become one, in the place of i or of j: (cuts, pieces left in the air)."""
        before = _mask(p for s in stages[:i] for p in s.pieces)
        placed = before if early else _mask(p for s in stages[:j] for p in s.pieces)
        group = _mask(stages[i].pieces + stages[j].pieces)
        cuts, loose = self._wrong(group, d, placed & ~group)
        for s in stages[i + 1 : j]:
            mine = _mask(s.pieces)
            more = self._wrong(mine, s.d, before | (group if early else 0))
            cuts, loose = cuts + more[0], loose + more[1]
            before |= mine
        return cuts, loose

    def _wrong(self, group, d, placed):
        """Pieces of a step that cut what is in place, and pieces that hold on to nothing."""
        cuts, loose, there = 0, 0, placed | group
        for p in _bits(group):
            cuts += bool(self.bodies.way(p, d)[0] & placed & ~self.accepted.get(p, 0))
            loose += bool(self.needs[p] & ~there or self.touch[p] and not self.touch[p] & there)
        return cuts, loose

    def merge(self, stages, i, j, early, d, forced):
        one = [_Stage(stages[i].pieces + stages[j].pieces, d, forced)]
        between = stages[i + 1 : j]
        return stages[:i] + (one + between if early else between + one) + stages[j + 1 :]

    def together(self, stages):
        """Identical pieces that go on the same way go on in one step, if that harms nothing."""
        again = True
        while again:
            again = False
            for i, j in itertools.combinations(range(1, len(stages)), 2):
                a, b = stages[i], stages[j]
                if (
                    a.d != b.d
                    or a.forced
                    or b.forced
                    or {self.pieces[p].kind for p in a.pieces} != {self.pieces[p].kind for p in b.pieces}
                ):
                    continue
                early = next((e for e in (True, False) if self.harm(stages, i, j, e, a.d) == (0, 0)), None)
                if early is not None:
                    stages, again = self.merge(stages, i, j, early, a.d, False), True
                    break
        return stages

    def shorten(self, stages, most):
        """Join the steps that a person can best do at once until there are few enough."""

        def cost(i, j, early, d):
            a, b = stages[i], stages[j]
            cuts, loose = self.harm(stages, i, j, early, d)
            small = min(max(self.bodies.size[p] for p in s.pieces) for s in (a, b)) / self.size
            names = [{self.pieces[p].name or self.pieces[p].kind for p in s.pieces} for s in (a, b)]
            stacked = any(self.touch[p] & _mask(b.pieces) for p in a.pieces)
            return (
                1000 * cuts
                + 60 * loose
                + 8 * (a.d != b.d)
                + 3 * stacked
                + 15 * self.hides(b, a)
                + 6 * small
                + (j - i - 1)
                + 1.5 * len(names[0] ^ names[1])
            ), cuts

        while len(stages) > most:
            if len(stages) == 2:
                i, j, early, d, cuts = 0, 1, True, stages[0].d, 0
            else:
                tries = [
                    (*cost(i, j, early, d), i, j, early, d)
                    for i in range(1, len(stages))
                    for j in range(i + 1, min(i + 6, len(stages)))
                    for early in (True, False)
                    for d in dict.fromkeys((stages[i].d, stages[j].d))
                ]
                _, cuts, i, j, early, d = min(tries)
            stages = self.merge(stages, i, j, early, d, stages[i].forced or stages[j].forced or cuts > 0)
        return stages

    def hides(self, stage, below):
        """True if a much larger piece of a stage covers one of the stage below: nobody would see that one go on."""
        k = self.bodies.along(stage.d)[0]
        for p in below.pieces:
            over = self.bodies.way(p, stage.d)[1]
            for q in stage.pieces:
                if self.bodies.size[q] > 1.5 * self.bodies.size[p] and over.get(q, 0) > 0.25 * self.bodies.smaller(
                    k, p, q
                ):
                    return True
        return False

    def distance(self, stage, placed):
        far = max(self.bodies.travel(p, stage.d, self.touch[p] & placed) for p in stage.pieces)
        return round(float(far + 0.08 * self.size), 2)

    def visible(self, view, stage, distance, placed):
        """Shares of the new pieces that can be seen, lifted and in their place."""
        a, e = np.radians(view)
        toward = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
        right = np.array([-np.sin(a), np.cos(a), 0])
        basis = np.stack([right, np.cross(toward, right), toward])
        out = []
        new = [self.pieces[p].part for p in stage.pieces]
        old = [(self.pieces[p].part.v @ basis.T, self.pieces[p].part.t) for p in _bits(placed)]
        for lift in (distance, 0):
            pts = [(p.v + np.array(stage.d) * lift) @ basis.T for p in new]
            lo, hi = np.min([p.min(0) for p in pts], 0)[:2], np.max([p.max(0) for p in pts], 0)[:2]
            least = min(np.ptp(p[:, :2], axis=0).max() for p in pts)
            cell = max(least / 24, max(hi - lo) / 420)
            w, h = (math.ceil(x) + 1 for x in (hi - lo) / cell)
            z, ids = np.full((h, w), -1e18), np.full((h, w), -1, np.int64)
            for n, (p, part) in enumerate(zip(pts, new, strict=True)):
                q = np.column_stack([(p[:, :2] - lo) / cell, p[:, 2]])
                _paint(q, part.t, n, z, ids)
            front, own = np.full((h, w), -1e18), np.empty((h, w), np.int64)
            for p, t in old:
                q = np.column_stack([(p[:, :2] - lo) / cell, p[:, 2]])
                _paint(q, t, 0, front, own)
            alone = np.bincount(ids[ids >= 0], minlength=len(new))
            seen = np.bincount(ids[(ids >= 0) & (z >= front - 2 * self.bodies.tol)], minlength=len(new))
            share = (seen / np.maximum(alone, 1))[alone > 0]
            out.append(float(share.mean() + share.min()) / 2 if len(share) else 0.0)
        return out[0], out[1], float(toward @ stage.d)

    def view(self, stage, distance, placed, now):
        """The view of the step before if it shows the new pieces, or else the best of the standard ones."""

        def score(view):
            lifted, home, facing = self.visible(view, stage, distance, placed)
            return lifted + min(home, 0.5) + 0.25 * (facing > 0), lifted > 0.5 and home > 0.06

        for known in dict.fromkeys((now, *self.used)):  # better one that the reader has already seen
            if score(known)[1]:
                return known
        return max(VIEWS, key=lambda v: (round(score(v)[0] / 0.1), -VIEWS.index(v)))


def plan(pieces, most_steps=16):
    """The steps to put the pieces together, at most `most_steps`. The first one holds the base."""
    if not pieces:
        return []
    p = _Plan(pieces)
    stages = p.shorten(p.together(p.apart()), max(1, most_steps))
    steps, placed, view = [], 0, VIEWS[0]
    p.used = [view]
    for n, s in enumerate(stages):
        distance = p.distance(s, placed) if n else 0.0
        if n:
            view = p.view(s, distance, placed, view)
            p.used.append(view)
        steps.append(Step(sorted(s.pieces), tuple(s.d), distance, view, s.forced))
        placed |= _mask(s.pieces)
    return steps
