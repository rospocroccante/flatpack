"""The objects a manual can show, and the places on them that a step can point at.

Each module in `things/` lists its objects in `POINTS`: a name there is a function of that module that returns
parts in millimetres. `FACING` says by how many degrees to turn an object so that its front faces the
reader, who stands at -y. `WAYS` says which way is out at a point where the shape alone does not tell.
Meshes are kept on disk, so an object is built once. CadQuery is slow to load and is
needed only for an object that is not there yet.
"""

import functools
import hashlib
import importlib
import inspect
import os
import pickle
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .lineart import Part, rotate, translate

HERE = Path(__file__).parent
CACHE = Path(os.environ.get('FLATPACK_CACHE') or Path.home() / '.cache' / 'flatpack')
SIDES = {'left': (0, 0), 'right': (0, 1), 'front': (1, 0), 'back': (1, 1), 'bottom': (2, 0), 'top': (2, 1)}


class Mistake(Exception):
    """Something the user has to correct. The command prints it as one line, without a stack trace."""


@dataclass
class Thing:
    name: str
    parts: list[Part]
    points: dict = field(default_factory=dict)  # name -> x, y, z
    faces: dict = field(default_factory=dict)  # name -> top left, top right, bottom right, bottom left
    frame: np.ndarray = field(default_factory=lambda: np.eye(4))  # from the object's own axes to here
    ways: dict = field(default_factory=dict)  # name of a point -> the way out there, in the object's own axes
    pieces: dict = field(default_factory=dict)  # name -> number of its part, when a 3D file gives the names

    @functools.cached_property
    def box(self):
        v = np.concatenate([p.v for p in self.parts])
        return v.min(0), v.max(0)

    def moved(self, matrix, tone='same'):
        def go(p):
            return np.asarray(p, float) @ matrix[:3, :3].T + matrix[:3, 3]

        return Thing(
            self.name,
            [p.moved(matrix, tone) for p in self.parts],
            {k: go(p) for k, p in self.points.items()},
            {k: go(f) for k, f in self.faces.items()},
            matrix @ self.frame,
            self.ways,
            self.pieces,
        )

    def point(self, name):
        """A named place, or the middle of a side of the box around the object."""
        if name in self.points:
            return np.asarray(self.points[name], float)
        if name in self.faces:
            return np.mean(self.faces[name], axis=0)
        middle = (self.box[0] + self.box[1]) / 2
        if name in SIDES:
            axis, end = SIDES[name]
            middle[axis] = self.box[end][axis]
        elif name != 'middle':
            places = ', '.join(dict.fromkeys([*sorted(self.points), 'middle', *SIDES]))
            raise Mistake(f'{self.name} has no place called "{name}". It has: {places}')
        return middle

    def outward(self, name):
        """Unit vector that leaves the object at one of its places, square to the object's own sides."""
        if name in self.ways:
            out = self.frame[:3, :3] @ np.asarray(self.ways[name], float)
            return out / np.linalg.norm(out)
        if name not in self.points:
            axis, end = SIDES.get(name, (2, 1))
            return np.eye(3)[axis] * (1 if end else -1)
        own = self.moved(np.linalg.inv(self.frame))
        low, high = own.box
        away = (own.points[name] - (low + high) / 2) / np.maximum((high - low) / 2, 1e-6)
        axis = int(np.argmax(np.abs(away)))
        out = self.frame[:3, axis] * np.sign(away[axis] or 1)
        return out / np.linalg.norm(out)


def shelf(name, key):
    """Where on disk something made with this key is kept."""
    return CACHE / f'{name}-{hashlib.sha256(repr(key).encode()).hexdigest()[:20]}.pkl'


def kept(name, key, make):
    """What `make()` returns, from disk if it was made before with the same key."""
    file = shelf(name, key)
    if file.exists():
        os.utime(file)
        # Safe to unpickle: the folder is this user's own cache and only this function writes to it.
        return pickle.loads(file.read_bytes())
    value = make()
    CACHE.mkdir(parents=True, exist_ok=True)
    new = file.with_suffix(f'.{os.getpid()}')
    new.write_bytes(pickle.dumps(value))
    new.replace(file)
    return value


def forget(days=30):
    """Removes from disk what has not been used for a while."""
    for file in CACHE.glob('*.pkl'):
        if time.time() - file.stat().st_mtime > days * 86400:
            file.unlink()


@functools.cache
def _sources():
    return {f.stem: f.read_text() for f in sorted((HERE / 'things').glob('[!_]*.py'))}


def _module(name):
    return importlib.import_module(f'{__package__}.things.{name}')


def _places(module):
    m = _module(module)
    return {n: (points, getattr(m, 'FACES', {}).get(n, {})) for n, points in getattr(m, 'POINTS', {}).items()}


@functools.cache
def catalogue():
    """Every object of the library: name -> module, points, faces."""
    found = {}
    for module, text in _sources().items():
        places = kept(f'places-{module}', text, functools.partial(_places, module))
        found |= {n: (module, *p) for n, p in places.items()}
    return found


def _build(name, options):
    module, *usual = catalogue()[name]
    module = _module(module)
    make = getattr(module, name)
    known = inspect.signature(make).parameters
    for option in options:
        if option not in known:
            raise Mistake(f'{name} has no setting called "{option}". It has: {", ".join(known) or "none"}')
    try:
        parts = make(**options)
    except Exception as e:
        if not options:
            raise
        given = ', '.join(f'{k}: {v}' for k, v in options.items())
        raise Mistake(f'{name} cannot be made with {given}') from e
    places = []
    for kind, default in zip(('points', 'faces'), usual):
        # Places that depend on the settings come from a function: `wall_points` for the points of `wall`.
        where = getattr(module, f'{name}_{kind}', None)
        if where:
            accepted = inspect.signature(where).parameters
            default = where(**{k: v for k, v in options.items() if k in accepted})
        places.append(default)
    turn = rotate('z', getattr(module, 'FACING', {}).get(name, 0))
    thing = Thing(name, parts if isinstance(parts, list) else [parts], *places).moved(turn)
    thing.frame = np.eye(4)
    ways = getattr(module, 'WAYS', {}).get(name, {})
    thing.ways = {k: turn[:3, :3] @ np.asarray(way, float) for k, way in ways.items()}
    return thing


def _named(pieces):
    """The number of every piece that has a name in its file: `leg_1` to `leg_4` when four are called leg."""
    plain = [re.sub(r'[\s_.#(-]+\d+\)?$', '', p.name) for p in pieces]
    plain = [re.sub(r'\W+', '_', s).strip('_').lower() for s in plain]
    count, seen, out = Counter(plain), Counter(), {}
    for i, name in enumerate(plain):
        if name:
            seen[name] += 1
            out[f'{name}_{seen[name]}' if count[name] > 1 else name] = i
    return out


def _surface(part, out):
    """Where a line from the middle of a part along `out` leaves it. If it misses the part, the nearest place on it."""
    middle = (part.v.min(0) + part.v.max(0)) / 2
    a, b, c = (part.v[part.t[:, k]] - middle for k in range(3))
    turns = np.stack([np.cross(u, v) @ out for u, v in ((a, b), (b, c), (c, a))])
    normal = np.cross(b - a, c - a)
    through = ((turns >= 0).all(0) | (turns <= 0).all(0)) & (np.abs(normal @ out) > 1e-9)
    far = (normal * a).sum(1)[through] / (normal @ out)[through]
    if (far >= 0).any():
        return middle + out * far.max()
    centres = (a + b + c) / 3
    return middle + centres[np.argmin(np.linalg.norm(centres, axis=1))]


def changed(file):
    """When a file, or anything in a folder, was last written."""
    return max(f.stat().st_mtime_ns for f in [file, *(file.glob('*') if file.is_dir() else [])])


def from_file(name, file, up='z', points=None, changed=0):
    """A 3D file as an object. Its middle stands at 0, 0, and its pieces are places that a step can point at."""
    code = [(HERE / f).read_text() for f in ('assembly.py', 'lineart.py', 'library.py')]

    def build():
        from . import assembly  # brings in CadQuery, which is slow to load

        try:
            pieces = assembly.load(file, up)
        except ValueError as e:
            raise Mistake(str(e)) from None
        thing = Thing(name, [p.part for p in pieces])
        x, y, _ = (thing.box[0] + thing.box[1]) / 2
        thing = thing.moved(translate(-x, -y, 0))
        thing.frame, thing.pieces = np.eye(4), _named(pieces)
        for label, i in thing.pieces.items():
            part = thing.parts[i]
            thing.points[label] = (part.v.min(0) + part.v.max(0)) / 2
            thing.ways[label] = thing.outward(label)
            thing.points[label] = _surface(part, thing.ways[label])
        return thing

    thing = kept(f'file-{re.sub(r"[^A-Za-z0-9]+", "-", name)}', (str(file), changed, up, code), build)
    thing.points |= {k: np.array(p, float) for k, p in (points or {}).items()}
    return thing


def get(name, **options):
    """An object of the library, where its module puts it."""
    if name not in catalogue():
        raise Mistake(f'there is no object called "{name}". There are: {", ".join(sorted(catalogue()))}')
    engine = [(HERE / f).read_text() for f in ('lineart.py', 'library.py')]
    key = _sources()[catalogue()[name][0]], _sources()['shapes'], engine, sorted(options.items())
    return kept(name, key, functools.partial(_build, name, options))
