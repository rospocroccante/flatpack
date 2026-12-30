"""Line drawings of CadQuery solids: thick outline around each part, thin inner edges, no hidden lines.

Everything comes from the triangle mesh. A depth buffer decides what is visible, and the lines
stay vectors, so the page prints sharp.
"""

import math
from collections import defaultdict

import cv2
import numpy as np
import shapely
from numba import njit
from shapely.geometry import LineString, MultiLineString
from shapely.ops import linemerge

CREASE = math.cos(math.radians(28))
TONES = {'grey': '#dcdcdc', 'dark': '#9a9a9a', 'black': '#111111', None: '#ffffff'}


@njit(cache=True)
def _fill(tri, ids, zbuf, idbuf):
    h, w = zbuf.shape
    for t in range(tri.shape[0]):
        x0, y0, z0, x1, y1, z1, x2, y2, z2 = tri[t]
        area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(area) < 1e-9:
            continue
        xa, xb = max(int(min(x0, x1, x2)), 0), min(int(max(x0, x1, x2)) + 1, w - 1)
        ya, yb = max(int(min(y0, y1, y2)), 0), min(int(max(y0, y1, y2)) + 1, h - 1)
        for y in range(ya, yb + 1):
            for x in range(xa, xb + 1):
                b = ((x - x0) * (y2 - y0) - (x2 - x0) * (y - y0)) / area
                c = ((x1 - x0) * (y - y0) - (x - x0) * (y1 - y0)) / area
                a = 1 - b - c
                if a < -1e-6 or b < -1e-6 or c < -1e-6:
                    continue
                z = a * z0 + b * z1 + c * z2
                if z > zbuf[y, x]:
                    zbuf[y, x] = z
                    idbuf[y, x] = ids[t]


@njit(cache=True)
def _trace(q, edges, start, count, opposite, facing, zbuf, idbuf, me):
    """The visible stretches of the edges of part `me`: x0, y0, x1, y1 and whether they are part of its outline.

    Beside each point of an edge the depth buffer says whether the part is in view there, and the other side
    whether it ends there."""
    h, w = zbuf.shape
    out = []
    for e in range(len(start)):
        a, b = q[edges[e, 0]], q[edges[e, 1]]
        dx, dy, dz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
        dist = math.hypot(dx, dy)
        if dist < 1e-3:
            continue
        ux, uy = dx / dist, dy / dist
        m = max(1, int(dist / 1.6))
        state, begin = 0, 0
        for n in range(m + 1):
            now = 0
            u = (n + 0.5) / m
            x, y, z = a[0] + dx * u, a[1] + dy * u, a[2] + dz * u
            if n < m and 0 < x < w - 1 and 0 < y < h - 1:
                seen = other = False
                for k in range(start[e], start[e] + count[e]):
                    if not facing[k]:
                        continue
                    o = q[opposite[k]]
                    along = (o[0] - a[0]) * ux + (o[1] - a[1]) * uy
                    sx, sy = o[0] - a[0] - ux * along, o[1] - a[1] - uy * along
                    reach = math.hypot(sx, sy)
                    if reach < 1e-6:
                        continue
                    sx, sy = sx / reach, sy / reach
                    slope = (o[2] - a[2] - dz * along / dist) / reach
                    px = min(max(int(np.rint(x + sx * 1.7)), 0), w - 1)
                    py = min(max(int(np.rint(y + sy * 1.7)), 0), h - 1)
                    if zbuf[py, px] <= z + slope * min(1.7, reach) + 2.2 + 2.0 * min(abs(slope), 12.0):
                        seen = True
                    px = min(max(int(np.rint(x - sx * 2.4)), 0), w - 1)
                    py = min(max(int(np.rint(y - sy * 2.4)), 0), h - 1)
                    if idbuf[py, px] != me:
                        other = True
                if seen:
                    now = 1 if other else 2
            if now != state:
                if state:
                    p0, p1 = begin / m, n / m
                    out.append((a[0] + dx * p0, a[1] + dy * p0, a[0] + dx * p1, a[1] + dy * p1, state == 1))
                state, begin = now, n
    return out


def mesh(shape, tol=0.6, ang=0.13):
    if hasattr(shape, 'combine'):
        shape = shape.combine().val() if shape.size() > 1 else shape.val()
    verts, tris = shape.tessellate(tol, ang)
    v = np.array([p.toTuple() for p in verts])
    t = np.array(tris)
    _, first, inverse = np.unique(np.round(v, 3), axis=0, return_index=True, return_inverse=True)
    t = inverse.reshape(-1)[t]
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
    return v[first], t


class Part:
    def __init__(self, shape, tone=None, name='', tol=0.6):
        self.tone, self.name = tone, name
        self.v, self.t = mesh(shape, tol)

    @classmethod
    def raw(cls, v, t, tone=None, name=''):
        """A part from a ready mesh."""
        new = object.__new__(cls)
        new.tone, new.name = tone, name
        new.v, new.t = np.asarray(v, float).reshape(-1, 3), np.asarray(t, int).reshape(-1, 3)
        return new

    def moved(self, matrix, tone='same'):
        v = self.v @ matrix[:3, :3].T + matrix[:3, 3]
        return Part.raw(v, self.t, self.tone if tone == 'same' else tone, self.name)


def translate(x=0, y=0, z=0):
    m = np.eye(4)
    m[:3, 3] = x, y, z
    return m


def rotate(axis, degrees):
    a = math.radians(degrees)
    c, s = math.cos(a), math.sin(a)
    m = np.eye(4)
    i, j = {'x': (1, 2), 'y': (2, 0), 'z': (0, 1)}[axis]
    m[i, i] = m[j, j] = c
    m[i, j], m[j, i] = -s, s
    return m


class Drawing:
    """Orthographic view of parts. `azimuth` and `elevation` say where the viewer stands."""

    def __init__(
        self,
        parts,
        azimuth=-52,
        elevation=24,
        width=None,
        height=None,
        thick=0.62,
        thin=0.22,
        res=11.0,
        extra_points=(),
        window=None,
        groups=None,
        find=(),
    ):
        a, e = math.radians(azimuth), math.radians(elevation)
        toward = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
        right = np.array([-math.sin(a), math.cos(a), 0])
        up = np.cross(toward, right)
        self.basis = np.stack([right, up, toward])
        self.parts, self.groups, self.thick, self.thin = parts, groups, thick, thin
        pts = [p.v @ self.basis.T for p in parts]
        if len(extra_points):
            pts.append(np.array(extra_points, float) @ self.basis.T)
        allp = np.concatenate(pts)
        lo, hi = allp[:, :2].min(0), allp[:, :2].max(0)
        if window is not None:  # (point, half width, half height): only what is around the point
            middle = (self.basis @ np.array(window[0], float))[:2]
            lo, hi = middle - window[1:], middle + window[1:]
        size = hi - lo
        self.scale = min((width or 1e9) / size[0], (height or 1e9) / size[1])  # page mm for one model mm
        self.lo, self.hi = lo, hi
        self.w, self.h = size * self.scale
        self.res = res  # buffer pixels for one page mm
        self._render()
        self.markup = self._svg()
        self.spots = {i: self._spot(i) for i in find}  # numbers of parts -> where they can be seen
        del self.parts, self.idbuf, self.paths  # keeps only what the pages need

    def pt(self, x, y=None, z=None):
        """Page position (mm, y down) of a model point."""
        p = self.basis @ np.array(x if y is None else (x, y, z), float)
        return float((p[0] - self.lo[0]) * self.scale), float((self.hi[1] - p[1]) * self.scale)

    def _spot(self, i):
        """Where the reader sees part i, as near to its middle as can be. None when the part is hidden."""
        seen = (self.idbuf == i).astype(np.uint8)
        seen[:8] = seen[-8:] = seen[:, :8] = seen[:, -8:] = 0  # the buffer is a little larger than the page
        if not seen.any():
            return None
        inside = cv2.distanceTransform(seen, cv2.DIST_L2, 3)
        y, x = np.nonzero(inside >= 0.6 * inside.max())
        v = self.parts[i].v
        middle = self._px((v.min(0) + v.max(0))[None] / 2)[0]
        k = np.argmin((x - middle[0]) ** 2 + (y - middle[1]) ** 2)
        return tuple(float(c) for c in self._page(np.array([x[k], y[k]], float)))

    def _px(self, v):
        p = v @ self.basis.T
        k = self.scale * self.res
        out = np.empty_like(p)
        out[:, 0] = (p[:, 0] - self.lo[0]) * k + 8
        out[:, 1] = (self.hi[1] - p[:, 1]) * k + 8
        out[:, 2] = p[:, 2] * k
        return out

    def _render(self):
        w, h = int(self.w * self.res) + 18, int(self.h * self.res) + 18
        zbuf, idbuf = np.full((h, w), -1e18), np.full((h, w), -1, np.int64)
        projected = [self._px(p.v) for p in self.parts]
        for i, (p, q) in enumerate(zip(self.parts, projected)):
            _fill(q[p.t].reshape(-1, 9), np.full(len(p.t), i), zbuf, idbuf)
        self.idbuf = idbuf
        lines, weights = defaultdict(list), self._weights()  # stretches by width
        for i, (p, q) in enumerate(zip(self.parts, projected)):
            self._edges(i, p, q, zbuf, idbuf, lines, weights[i])
        self.paths = {k: self._merge(v) for k, v in lines.items()}

    def _weights(self):
        """How heavy the lines of each part are. An object that comes out small gets finer ones, or it turns black.
        `groups` says how many parts each object has."""
        out = []
        for n in self.groups or []:
            v = np.concatenate([p.v for p in self.parts[len(out) : len(out) + n]]) @ self.basis[:2].T
            out += [min(1, max(0.4, round(np.ptp(v, axis=0).max() * self.scale / 45, 1)))] * n
        return out + [1] * (len(self.parts) - len(out))

    def _edges(self, i, part, q, zbuf, idbuf, lines, weight):
        t, v = part.t, part.v
        n = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
        length = np.linalg.norm(n, axis=1)
        good = length > 1e-9
        t, n = t[good], n[good] / length[good, None]
        if not len(t):
            return
        front = n @ self.basis[2] > 1e-6
        edges = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
        opposite = np.concatenate([t[:, 2], t[:, 0], t[:, 1]])
        tri = np.tile(np.arange(len(t)), 3)
        order = np.lexsort((edges[:, 1], edges[:, 0]))
        edges, opposite, tri = edges[order], opposite[order], tri[order]
        start = np.flatnonzero(np.r_[True, np.any(edges[1:] != edges[:-1], axis=1)])
        count = np.diff(np.r_[start, len(edges)])
        # An edge shows where the surface ends, bends, or turns away from the reader. The others lie in a smooth face.
        facing = front[tri]
        flat = np.einsum('ij,ij->i', n[tri[start]], n[tri[np.minimum(start + 1, len(tri) - 1)]]) > CREASE
        smooth = (count >= 2) & np.logical_and.reduceat(facing, start) & flat
        keep = np.logical_or.reduceat(facing, start) & ~smooth
        start, count = start[keep], count[keep]
        for x0, y0, x1, y1, outline in _trace(q, edges[start], start, count, opposite, facing, zbuf, idbuf, i):
            line = (round(x0, 2), round(y0, 2)), (round(x1, 2), round(y1, 2))
            lines[(self.thick if outline else self.thin) * weight].append(line)

    def _merge(self, segments):
        segments = [s for s in segments if s[0] != s[1]]
        if not segments:
            return []
        merged = linemerge(MultiLineString(segments))
        merged = [merged] if isinstance(merged, LineString) else list(merged.geoms)
        merged = self._bridge([np.array(g.coords) for g in merged])
        merged = [LineString(g) for g in merged if len(g) > 1]
        return [np.array(g.simplify(0.35).coords) for g in merged if g.length > 5]

    @staticmethod
    def _bridge(lines, reach=7.0):
        """Joins ends that are close and point the same way: a depth test can drop a few pixels."""
        if len(lines) < 2:
            return lines
        # Line n has the ends 2 n and 2 n + 1. A heading points out of the line.
        ends = np.array([p for line in lines for p in (line[0], line[-1])])
        inner = np.array([p for line in lines for p in (line[min(3, len(line) - 1)], line[max(-4, -len(line))])])
        heading = ends - inner
        heading /= np.maximum(np.linalg.norm(heading, axis=1), 1e-9)[:, None]
        spots = shapely.points(ends)
        i, j = shapely.STRtree(spots).query(spots, predicate='dwithin', distance=reach)
        i, j = i[i // 2 < j // 2], j[i // 2 < j // 2]
        step = ends[j] - ends[i]
        far = np.linalg.norm(step, axis=1)
        facing = np.einsum('ij,ij->i', heading[i], heading[j]) < -0.93
        good = facing & ((far < 0.8) | (np.einsum('ij,ij->i', heading[i], step) > 0.8 * far))
        partner, root = {}, list(range(len(lines)))

        def top(n):
            while root[n] != n:
                root[n] = n = root[root[n]]
            return n

        for n in np.flatnonzero(good)[np.argsort(far[good], kind='stable')]:
            a, b = int(i[n]), int(j[n])
            if a not in partner and b not in partner and top(a // 2) != top(b // 2):
                partner[a], partner[b] = b, a
                root[top(a // 2)] = top(b // 2)
        joined, done = [], set()
        for end in range(2 * len(lines)):
            if end in partner or end // 2 in done:
                continue
            chain = []
            while end is not None:
                done.add(end // 2)
                chain.append(lines[end // 2][::-1] if end % 2 else lines[end // 2])
                end = partner.get(end ^ 1)
            joined.append(np.concatenate(chain))
        return joined

    def _page(self, p):
        return (p - 8) / self.res

    def _svg(self):
        out = []
        for tone in sorted({p.tone for p in self.parts}, key=str):
            mask = np.isin(self.idbuf, [i for i, p in enumerate(self.parts) if p.tone == tone]).astype(np.uint8)
            contours, _ = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
            d = []
            for c in contours:
                if len(c) < 12:
                    continue
                c = self._page(cv2.approxPolyDP(c, 0.8, True)[:, 0, :].astype(float))
                d.append('M' + 'L'.join(f'{a:.2f} {b:.2f}' for a, b in c) + 'Z')
            if d:
                out.append(f'<path d="{"".join(d)}" fill="{TONES[tone]}" fill-rule="evenodd" stroke="none"/>')
        for width, lines in sorted(self.paths.items()):
            d = ''.join('M' + 'L'.join(f'{a:.2f} {b:.2f}' for a, b in self._page(p)) for p in lines)
            if d:
                out.append(f'<path d="{d}" fill="none" stroke="#111" stroke-width="{width:.3f}"/>')
        return ''.join(out)
