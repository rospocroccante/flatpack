"""One picture of a manual: objects beside, on and into each other, and the marks a step puts on them.

x grows to the right of the picture, y away from the reader, z up, all in millimetres.
"""

import math
from dataclasses import dataclass, field

import numpy as np

from . import library
from .ink import ARMS, FACES, ITEMS
from .library import Mistake, Thing
from .lineart import TONES, Drawing, Part, rotate, translate

VIEWS = {  # where the reader stands: azimuth and elevation in degrees
    'front': (-62, 22),
    'left': (-118, 22),
    'right': (-28, 22),
    'back': (118, 22),
    'top': (-62, 58),
    'below': (-62, -30),
}
BESIDE = {'right_of': (0, 1), 'left_of': (0, 0), 'behind': (1, 1), 'before': (1, 0), 'above': (2, 1)}
TURNING = {'turn', 'tilt', 'roll', 'lying', 'grow', 'tone'}
PLACING = {'as', 'at', 'on', 'gap', 'held_by', 'into', 'off', 'by', 'away', 'along', *BESIDE, *TURNING}
NUMBERS = {'turn': 1, 'tilt': 1, 'roll': 1, 'grow': 1, 'gap': 1, 'away': 1, 'at': 3, 'along': 3}  # how many
PERSON = (480, 300, 1750)
LOOKS = {'pose': ARMS, 'face': FACES, 'item': ITEMS, 'flip': (), 'vest': (), 'hat': ()}  # what each may be, if fixed
LINES = {'thick': 0.5, 'thin': 0.17}
LENS = 36  # page mm


@dataclass
class Picture:
    """A drawing and its marks, in page millimetres from the top left corner."""

    drawing: Drawing
    wide: bool = False
    names: list = field(default_factory=list)  # x, y, text
    arrows: list = field(default_factory=list)  # (x, y), (x, y)
    sizes: list = field(default_factory=list)  # (x, y), (x, y), text
    people: list = field(default_factory=list)  # x, y of the feet, height, settings
    screens: list = field(default_factory=list)  # SVG matrix, width, height, content
    rings: list = field(default_factory=list)  # x, y of a place with a circle around it
    zooms: list = field(default_factory=list)  # x, y, picture of the detail, text
    whole: tuple | None = None  # drawing of all of it, and two corners of what this picture shows from near
    framed: dict | None = None  # where the layout put the frame around it


def split(item):
    """`phone` or `phone: {turn: 20}` as a name and its settings."""
    if isinstance(item, str):
        return item, {}
    if isinstance(item, dict) and len(item) == 1:
        ((name, settings),) = item.items()
        if settings is None or isinstance(settings, dict):
            return name, dict(settings or {})
    raise Mistake(f'an object is a name, or a name with settings in curly brackets. This is neither: {item}')


def numbers(value, what, n=1, positive=False):
    """A setting that has to be a number, or a list of `n` numbers."""
    try:
        out = np.array(value, float)
    except (TypeError, ValueError):
        out = np.array(np.nan)
    if out.shape != (() if n == 1 else (n,)) or not np.isfinite(out).all() or (positive and out.min() <= 0):
        kind = f'a list of {n} numbers' if n > 1 else 'a number above 0' if positive else 'a number'
        raise Mistake(f'{what} should be {kind}. This is not: {value}')
    return float(out) if n == 1 else out


def view(v):
    if isinstance(v, str):
        if v not in VIEWS:
            raise Mistake(f'there is no view called "{v}". There are: {", ".join(VIEWS)}, or [azimuth, elevation]')
        return VIEWS[v]
    return tuple(numbers(v, '"view"', 2))


def tube(line, r, sides=16):
    """Round cable along a line of points."""
    line = np.asarray(line, float)
    ahead = np.gradient(line, axis=0)
    ahead /= np.linalg.norm(ahead, axis=1)[:, None]
    side = np.cross(ahead[0], [0, 0, 1] if abs(ahead[0][2]) < 0.9 else [1, 0, 0])
    angle = np.linspace(0, 2 * math.pi, sides, endpoint=False)[:, None]
    v = []
    for p, d in zip(line, ahead):
        side = side - d * (side @ d)
        side /= np.linalg.norm(side)
        v.append(p + r * (np.cos(angle) * side + np.sin(angle) * np.cross(d, side)))
    j = np.arange(sides)
    k = (j + 1) % sides
    t = []
    for i in range(len(line) - 1):
        a, b = i * sides, (i + 1) * sides
        t += [np.stack([a + j, a + k, b + k], 1), np.stack([a + j, b + k, b + j], 1)]
    first, last, end = len(line) * sides, len(line) * sides + 1, (len(line) - 1) * sides
    t += [np.stack([0 * j + first, k, j], 1), np.stack([0 * j + last, end + j, end + k], 1)]
    return Part.raw(np.concatenate([*v, line[:1], line[-1:]]), np.concatenate(t), None, 'cable')


def _person(looks, azimuth, elevation):
    """The room a person takes, and the places on the figure that is drawn there later. It faces the reader."""
    x, y, z = PERSON
    corners = [(a, b, c) for a in (-x / 2, x / 2) for b in (-y / 2, y / 2) for c in (0, z)]
    pose = looks.get('pose', 'stand')
    hands = [arm[-1] for arm in ARMS[pose][: 2 if pose in ('hold', 'reach') else 1]]
    side, high = np.mean(hands, axis=0) * z / 100
    side *= math.cos(math.radians(elevation)) * (-1 if looks.get('flip') else 1)  # from above it is drawn smaller
    return Thing(
        'person',
        [Part.raw(corners, [])],
        {'head': (0, 0, 0.8 * z), 'hand': plane(azimuth, elevation)[0] * side + [0, 0, high + 0.035 * z]},
    )


class Scene:
    def __init__(self, show, link=(), objects=None, seen_from=VIEWS['front']):
        if not show:
            raise Mistake('a picture needs at least one object under "show"')
        self.things, self.people, self.objects, self.seen_from = {}, {}, objects or {}, seen_from
        self.moves = []  # from, to: an object on its way into its place or out of it
        self.cables = []
        for item in show:
            self._add(*split(item))
        for ends in link:
            if not isinstance(ends, (list, tuple)) or len(ends) != 2:
                raise Mistake(f'"link" is a list of pairs, such as [[phone, drone.usb]]. This is not a pair: {ends}')
            self._cable(*ends)

    def parts(self):
        return [p for t in self.things.values() for p in t.parts] + self.cables

    def _find(self, ref):
        """The object and the place behind `drone.usb`. With one object in the picture `usb` is enough."""
        label, _, point = str(ref).partition('.')
        if label not in self.things and not point and len(self.things) == 1:
            label, point = next(iter(self.things)), ref
        if label not in self.things:
            raise Mistake(f'"{label}" is not in this picture. There are: {", ".join(self.things)}')
        return self.things[label], point or 'middle'

    def place(self, ref):
        if not isinstance(ref, str):
            return numbers(ref, 'a place without a name', 3)
        thing, point = self._find(ref)
        return thing.point(point)

    def piece(self, ref):
        """The number of the part behind `stool.leg_2`, among all parts of the picture. None for any other place."""
        if not isinstance(ref, str):
            return None
        thing, point = self._find(ref)
        first = 0
        for other in self.things.values():
            if other is thing:
                break
            first += len(other.parts)
        return first + thing.pieces[point] if point in thing.pieces else None

    def outward(self, ref):
        if not isinstance(ref, str):
            return np.array([0.0, 0.0, 1.0])
        thing, point = self._find(ref)
        return thing.outward(point)

    def arrow(self, a):
        start = self.place(a['from'])
        if 'to' in a:
            return start, self.place(a['to'])
        if 'go' not in a:
            raise Mistake('an arrow needs "to", a place, or "go", how far in x, y and z')
        return start, start + numbers(a['go'], '"go"', 3)

    def _add(self, name, settings):
        own = {k: settings.pop(k) for k in list(settings) if k in PLACING}
        own |= {k: numbers(own[k], f'"{k}"', n, positive=k == 'grow') for k, n in NUMBERS.items() if k in own}
        own |= {k: str(own[k]) for k in ('as', 'by', 'tone') if k in own}
        label = own.get('as', name)
        if label in self.things:
            raise Mistake(f'two objects are called "{label}": give one of them another name with "as"')
        if name == 'person':
            for k, v in settings.items():
                if k not in LOOKS:
                    raise Mistake(f'a person has no setting called "{k}". It has: {", ".join(LOOKS)}')
                if LOOKS[k] and str(v) not in LOOKS[k]:
                    raise Mistake(f'there is no {k} called "{v}". There are: {", ".join(LOOKS[k])}')
            self.people[label] = settings
            thing = _person(settings, *self.seen_from)
        elif name in self.objects:
            if settings:
                raise Mistake(f'{name} comes from a file and has no setting called "{next(iter(settings))}"')
            thing = library.from_file(name, **self.objects[name])
        else:
            thing = library.get(name, **settings)
        size, tone = own.get('grow', 1), own.get('tone', 'same')
        if tone != 'same' and tone not in TONES:
            raise Mistake(f'there is no tone called "{tone}". There are: {", ".join(filter(None, TONES))}')
        tilt = own.get('tilt', -90 if own.get('lying') else 0)
        turned = rotate('z', own.get('turn', 0)) @ rotate('x', tilt) @ rotate('y', own.get('roll', 0))
        thing = thing.moved(turned @ np.diag([size, size, size, 1.0]), tone)
        if 'held_by' in own:
            low, high = thing.box  # it lies on the hand
            hand = self.place(f'{own["held_by"]}.hand') + own.get('at', 0)
            shift = hand - [*(low + high)[:2] / 2, low[2]]
        else:
            shift = self._apart(thing, own) if 'into' in own or 'off' in own else self._stand(thing, own)
        self.things[label] = thing.moved(translate(*shift))

    def _stand(self, thing, own):
        """The shift that puts an object where its settings say. Without any it goes right of the last one."""
        low, high = thing.box
        shift = np.array([0.0, 0.0, -low[2]])
        beside = [k for k in (*BESIDE, 'on') if k in own]
        if not beside and self.things and 'at' not in own:
            beside, own = ['right_of'], {**own, 'right_of': next(reversed(self.things))}
        fixed = {BESIDE[k][0] for k in beside if k != 'on'}
        for k in beside:
            a, b = self._find(own[k])[0].box
            for axis in {0, 1} - fixed:
                shift[axis] = (a + b - low - high)[axis] / 2
            if k == 'on':
                shift[2] = b[2] - low[2]
                continue
            axis, end = BESIDE[k]
            gap = own.get('gap', 0.12 * max((b - a).max(), (high - low).max()))
            if axis < 2:
                shift[2] = a[2] - low[2]  # on the same floor as the other one
            shift[axis] = b[axis] + gap - low[axis] if end else a[axis] - gap - high[axis]
        return shift + own.get('at', 0)

    def _apart(self, thing, own):
        """The shift of an object drawn away from its place, and the arrow that says whether it goes in or out."""
        way = 'into' if 'into' in own else 'off'
        target = self.place(own[way])
        out = own['along'] if 'along' in own else self.outward(own[way])
        out = out / np.linalg.norm(out)
        low, high = thing.box
        near = thing.point(own['by']) if 'by' in own else (low + high) / 2 - out * (high - low) / 2
        away = own.get('away', 0.5 * (high - low).max())
        start = target + out * away
        if away:
            self.moves.append((start, target) if way == 'into' else (target, start))
        return start - near

    def _cable(self, a, b, r=1.8):
        p, q = self.place(a), self.place(b)
        reach = 0.4 * np.linalg.norm(p - q)
        u = np.linspace(0, 1, 40)[:, None]
        line = (1 - u) ** 3 * p + 3 * (1 - u) ** 2 * u * (p + self.outward(a) * reach)
        line = line + 3 * (1 - u) * u**2 * (q + self.outward(b) * reach) + u**3 * q
        line[:, 2] = np.maximum(line[:, 2], r)
        self.cables.append(tube(line, r))


def _elbows(scene, azimuth, elevation):
    """Points at both sides of every person. They face the reader, and their arms reach further than their box."""
    a, out = math.radians(azimuth), []
    for label, looks in scene.people.items():
        low, high = scene.things[label].box
        tall = (high - low)[2] * math.cos(math.radians(elevation)) / 100
        xs = [x * (-1 if looks.get('flip') else 1) for arm in ARMS[looks.get('pose', 'stand')] for x, _ in arm]
        for x in (min(xs) - 4, max(xs) + 4):
            out.append((low + high) / 2 + x * tall * np.array([-math.sin(a), math.cos(a), 0]))
    return out


def plane(azimuth, elevation):
    """The directions across and up the page, as the reader sees them."""
    a, e = math.radians(azimuth), math.radians(elevation)
    return np.array(
        [[-math.sin(a), math.cos(a), 0], [-math.cos(a) * math.sin(e), -math.sin(a) * math.sin(e), math.cos(e)]]
    )


def flat(points, azimuth, elevation):
    return points @ plane(azimuth, elevation).T


def _screen(scene, d, ref, content):
    """Where to write on a flat face: an SVG matrix from the face, in page mm, to the page."""
    thing, face = scene._find(ref)
    if face == 'middle':
        face = next(iter(thing.faces), '')
    if face not in thing.faces:
        raise Mistake(f'{thing.name} has no face called "{face}". It has: {", ".join(thing.faces) or "none"}')
    corners = np.asarray(thing.faces[face], float)
    width, height = (np.linalg.norm(corners[i] - corners[0]) * d.scale for i in (1, 3))
    o, x, y = (np.array(d.pt(corners[i])) for i in (0, 1, 3))
    x, y = (x - o) / width, (y - o) / height
    if x[0] * y[1] - x[1] * y[0] <= 0.05:
        raise Mistake(f'"{ref}" cannot be read from this view')
    return (*x, *y, *o), width, height, str(content)


def make(spec, column=84, tall=70):
    """Draws what a step shows. It takes two columns of the page when it is much wider than high."""
    azimuth, elevation = view(spec.get('view', 'front'))
    scene = Scene(spec.get('show'), spec.get('link', []), spec.get('objects'), (azimuth, elevation))

    def pieces(refs):
        return {i for ref in refs if (i := scene.piece(ref)) is not None}

    def spot(drawing, ref):
        return drawing.spots.get(scene.piece(ref)) or drawing.pt(scene.place(ref))

    arrows = scene.moves + [scene.arrow(a) for a in spec.get('arrows', [])]
    sizes = [(scene.place(s['from']), scene.place(s['to']), str(s['text'])) for s in spec.get('sizes', [])]
    marks = [p for a in arrows for p in a] + [p for s in sizes for p in s[:2]]
    marks += _elbows(scene, azimuth, elevation)
    parts = scene.parts()
    groups = [len(t.parts) for t in scene.things.values()]
    points = np.concatenate([p.v for p in parts] + [np.reshape(marks, (-1, 3))])
    across, up = np.ptp(flat(points, azimuth, elevation), axis=0)
    wide = bool(spec.get('wide', across > 1.7 * up))
    room = {'width': column * (2.1 if wide else 1), 'height': tall * (1.25 if wide else 1)}
    named, rings = spec.get('names', {}), spec.get('rings', [])
    d = Drawing(
        parts, azimuth, elevation, extra_points=marks, groups=groups, find=pieces([*named, *rings]), **room, **LINES
    )
    out = Picture(d, wide)
    out.names = [(*spot(d, ref), str(text)) for ref, text in named.items()]
    out.arrows = [(d.pt(a), d.pt(b)) for a, b in arrows]
    out.sizes = [(d.pt(a), d.pt(b), text) for a, b, text in sizes]
    out.rings = [spot(d, ref) for ref in rings]
    for label, settings in scene.people.items():
        low, high = scene.things[label].box
        foot = d.pt((low + high) / 2 * [1, 1, 0] + [0, 0, low[2]])
        height = (high - low)[2] * d.scale * math.cos(math.radians(elevation))
        out.people.append((*foot, height, settings))
    out.screens = [_screen(scene, d, ref, content) for ref, content in spec.get('screens', {}).items()]
    for z in spec.get('zooms', []):
        p, thing = scene.place(z['at']), scene._find(z['at'])[0]
        half = numbers(z.get('size', 0.3 * (thing.box[1] - thing.box[0]).max()), '"size"', positive=True) / 2
        seen_from = view(z['view']) if 'view' in z else (azimuth, elevation)
        across = LENS * (1.25 if wide else 1)
        rings = z.get('rings', [])
        lens = Drawing(parts, *seen_from, width=across, window=(p, half, half), find=pieces(rings), **LINES)
        detail = Picture(lens, rings=[spot(lens, ref) for ref in rings])
        out.zooms.append((*d.pt(p), detail, str(z.get('text', ''))))
    return out
