"""From a 3D file to a manual: the finished object, its parts with their numbers, and the steps. Nobody writes it."""

import re
from collections import Counter
from pathlib import Path

import numpy as np

from . import layout, library, render
from .library import Mistake
from .lineart import Drawing, translate
from .scene import LENS, LINES, Picture, flat, plane

VIEW = -52, 24
ARROWS = 6  # more than these hide the picture
CLOSE = 0.55  # a step that takes a smaller share of the picture is drawn from near
SMALL = 9  # page mm: a piece drawn smaller than this gets a lens


def plan(file, up='z', most=16):
    """The pieces of a 3D file and the order in which they go together. Kept on disk until the file changes."""
    file = Path(file).resolve()
    if not file.exists():
        raise Mistake(f'there is no file {file}')
    code = [(library.HERE / f).read_text() for f in ('assembly.py', 'lineart.py')]

    def work():
        from . import assembly  # brings in CadQuery, which is slow to load

        try:
            pieces = assembly.load(file, up)
        except ValueError as e:
            raise Mistake(str(e)) from None
        if len(pieces) < 2:
            raise Mistake(f'{file.name} is a single piece, so there is nothing to put together')
        return pieces, assembly.plan(pieces, most)

    return library.kept('plan', (str(file), library.changed(file), up, most, code), work)


def names(pieces):
    """One name for each kind of piece: `leg` for the pieces that the file calls leg 1 to leg 4."""
    out = {}
    for kind in {p.kind for p in pieces}:
        said = [p.name for p in pieces if p.kind == kind and p.name]
        plain = {re.sub(r'[\s_.#(-]*\d+\)?$', '', s) for s in said}
        numbered = len(set(said)) > 1 or len(said) > 1 and re.search(r'[\s_.#(-]0*1\)?$', said[0])
        same = numbered and len(plain) == 1 and next(iter(plain))
        out[kind] = same or min(said, key=lambda s: (-said.count(s), len(s)), default='')
    return out


def shown(steps):
    """The steps that get a picture. The one piece that all the rest goes on needs none of its own."""
    return range(int(len(steps) > 1 and len(steps[0].pieces) == 1), len(steps))


def make(spec, column, tall):
    """The whole object, one kind of part, or a step with its new pieces lifted off."""
    pieces, steps = plan(spec['file'], spec['up'], spec['most'])
    if 'kind' in spec:
        part = next(p.part for p in pieces if p.kind == spec['kind'])
        return Picture(Drawing([part], *VIEW, width=column, height=tall, **LINES))
    if 'step' in spec:
        return _step(pieces, steps, spec['step'], column, tall)
    return Picture(Drawing([p.part for p in pieces], *VIEW, width=2.1 * column, height=1.25 * tall, **LINES), True)


def _step(pieces, steps, n, column, tall):
    """What is there in white, the new pieces in grey beside their places, and the arrows that bring them there."""
    s, view = steps[n], steps[n].view
    there = [pieces[i].part for before in steps[:n] for i in before.pieces]
    out = np.array(s.direction, float)
    way = out * s.distance
    new = [pieces[i].part.moved(translate(*way), 'grey') if there else pieces[i].part for i in s.pieces]
    arrows = []
    if there:
        around = np.concatenate([p.v for p in there])
        arrows = [_arrow(pieces[i].part.v, out, way, around) for i in s.pieces[:: -(-len(s.pieces) // ARROWS)]]
    parts, tips = there + new, np.reshape(arrows, (-1, 3))
    everything = np.concatenate([p.v for p in parts])
    action = flat(np.concatenate([p.v for p in new] + [tips]), *view)
    whole, size = np.ptp(flat(everything, *view), axis=0), np.ptp(action, axis=0)
    near = bool(there) and (size / whole).max() < CLOSE
    kinds = Counter(pieces[i].kind for i in s.pieces)
    small = max(np.ptp(p.v, axis=0).max() for p in new)
    tiny = bool(there) and not near and small * min(column / whole[0], tall / whole[1]) < SMALL
    wide = near or tiny or len(kinds) > 2 or whole[0] > 1.7 * whole[1]
    room = {'width': column * (2.1 if wide else 1), 'height': tall * (1.25 if wide else 1)}
    toward, called, labels = np.cross(*plane(*view)), names(pieces), {}
    for kind, count in kinds.items():
        text = ' '.join([f'{count}x'] * (count > 1) + [called[kind]] * bool(called[kind]))
        if text:  # it stands beside the piece that is nearest to the reader
            same = [k for k, i in enumerate(s.pieces, len(there)) if pieces[i].kind == kind]
            labels[max(same, key=lambda k: (parts[k].v.min(0) + parts[k].v.max(0)) @ toward)] = text
    if near:
        half = np.maximum(0.6 * size, 0.14 * whole.max())
        half = np.array([np.clip(half[0], half[1], 1.6 * half[1]), max(half[1], half[0] / 1.6)])
        middle = (action.min(0) + action.max(0)) / 2
        d = Drawing(
            parts,
            *view,
            width=0.62 * room['width'],
            height=room['height'],
            window=(middle @ plane(*view), *half),
            find=labels,
            **LINES,
        )
        all_of_it = Drawing(parts, *view, width=34, height=50, **LINES)
        a, b = (all_of_it.pt((middle + way * half) @ plane(*view)) for way in ([-1, 1], [1, -1]))
        a, b = np.clip([a, b], 0, [all_of_it.w, all_of_it.h])
        result = Picture(d, wide, whole=(all_of_it, a, b))
    else:
        d = Drawing(parts, *view, extra_points=tips, find=labels, **room, **LINES)
        result = Picture(d, wide)
    result.arrows = [(d.pt(a), d.pt(b)) for a, b in arrows]
    for k, text in labels.items():
        result.names.append((*(d.spots[k] or d.pt((parts[k].v.min(0) + parts[k].v.max(0)) / 2)), text))
    if tiny:
        start, foot = max(arrows, key=lambda m: m[1] @ toward)
        size = np.max([np.ptp(p.v, axis=0) for p in new], axis=0)
        reach = np.linalg.norm(start - foot) + size @ np.abs(out)
        half = 0.62 * max(reach, *size)
        lens = Drawing(parts, *view, width=1.25 * LENS, window=(foot + out * reach / 2, half, half), **LINES)
        result.zooms = [(*d.pt(foot), Picture(lens, arrows=[(lens.pt(start), lens.pt(foot))]), '')]
    return result


def _arrow(v, out, way, around):
    """From a new piece to where it meets the others. A screw goes on from there, but its arrow ends at the hole."""
    low, high = v.min(0), v.max(0)
    deep = v @ out
    foot = v[deep <= deep.min() + 0.03 * np.ptp(deep)].mean(0)  # the end that goes in first
    foot = foot + out * (deep.min() - foot @ out)
    along = (around - foot) @ out
    aside = np.linalg.norm(around - foot - np.outer(along, out), axis=1)
    narrow = min((size for size, o in zip(high - low, np.abs(out)) if o < 0.5), default=0)
    over = along[(aside < 0.75 * narrow) & (along > 0) & (along < 0.7 * np.linalg.norm(way))]
    return foot + way, foot + out * over.max(initial=0)


def pages(file, title=None, up='z', most=16, paper='A4'):
    pieces, steps = plan(file, up, most)
    columns, room = layout.PAPER[paper][2], layout.PAPER[paper][1] - 2 * layout.MARGIN
    base = {'file': str(Path(file).resolve()), 'up': up, 'most': most}
    count = Counter(p.kind for p in pieces)
    called, order = names(pieces), shown(steps)
    jobs = {'cover': ('the cover', base, 84, 100)}
    jobs |= {('kind', k): (f'part {k}', {**base, 'kind': k}, 44, 34) for k in count}
    jobs |= {('step', n): (f'step {n + 1}', {**base, 'step': n}, 84, 78) for n in order}
    drawn = render.pictures(jobs)
    made = [layout.Step(i, picture=drawn['step', n]) for i, n in enumerate(order, 1)]
    title = title or Path(file).stem.replace('_', ' ')
    return [
        title,
        layout.arrange(
            [
                layout.cover(title, '', drawn['cover'], room),
                layout.need([(drawn['kind', k], n, called[k] or str(k + 1)) for k, n in count.most_common()], columns),
                *[layout.row(line, columns) for line in layout.lines(made, columns)],
            ],
            paper,
        ),
    ]
