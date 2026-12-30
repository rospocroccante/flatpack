"""From a 3D file to pages, with a stool made of boxes instead of a file."""

import numpy as np
import pytest

from flatpack import unpack
from flatpack.assembly import Piece, Step
from flatpack.lineart import Part, translate

BOX = [
    (0, 3, 2),
    (0, 2, 1),
    (4, 5, 6),
    (4, 6, 7),
    (0, 1, 5),
    (0, 5, 4),
    (1, 2, 6),
    (1, 6, 5),
    (2, 3, 7),
    (2, 7, 6),
    (3, 0, 4),
    (3, 4, 7),
]


def box(x, y, z, at):
    v = [(a, b, c) for c in (0, z) for a, b in ((0, 0), (x, 0), (x, y), (0, y))]
    return Part.raw(np.array(v, float), np.array(BOX)).moved(translate(*at))


def stool():
    feet = [(x, y) for x in (0, 270) for y in (0, 270)]
    pieces = [Piece(box(300, 300, 20, (0, 0, 400)), 0, 'seat')]
    pieces += [Piece(box(30, 30, 400, (x, y, 0)), 1, f'leg {n}') for n, (x, y) in enumerate(feet, 1)]
    pieces += [Piece(box(6, 6, 50, (x + 12, y + 12, 372)), 2, 'screw 1') for x, y in feet]
    steps = [
        Step([0], (0, 0, 1), 0, (-52, 24), False),
        Step([1, 2, 3, 4], (0, 0, -1), 60, (-52, 24), False),
        Step([5, 6, 7, 8], (0, 0, 1), 60, (-52, 24), False),
    ]
    return pieces, steps


@pytest.fixture
def file(monkeypatch):
    monkeypatch.setattr(unpack, 'plan', lambda *_: stool())
    return {'file': 'stool.step', 'up': 'z', 'most': 16}


@pytest.mark.parametrize(
    'said, name',
    [
        (['leg 1', 'leg 2', 'leg 3'], 'leg'),
        (['screw 10', 'screw 11'], 'screw'),
        (['leg 1', 'leg 1'], 'leg'),
        (['M3x8', 'M3x8'], 'M3x8'),
        (['plate 2'], 'plate 2'),
        (['', ''], ''),
    ],
)
def test_pieces_of_a_kind_share_one_name(said, name):
    assert unpack.names([Piece(None, 5, s) for s in said]) == {5: name}


def test_the_first_piece_alone_gets_no_step():
    _, steps = stool()
    assert list(unpack.shown(steps)) == [1, 2]
    assert list(unpack.shown(steps[1:])) == [0, 1]
    assert list(unpack.shown(steps[:1])) == [0]


def test_a_step_names_each_kind_once(file):
    legs = unpack.make({**file, 'step': 1}, 84, 78)
    assert [n[2] for n in legs.names] == ['4x leg']
    assert len(legs.arrows) == 4 and all(a[1] > b[1] for a, b in legs.arrows)  # they go up into the seat


def test_an_arrow_ends_where_the_screw_goes_in(file):
    pieces, steps = stool()
    seat = pieces[0].part.v
    start, tip = unpack._arrow(pieces[5].part.v, np.array([0, 0, 1.0]), np.array([0, 0, 60.0]), seat)
    assert start[2] == 372 + 60
    assert tip[2] == 372  # no corner of the seat is near: the arrow goes all the way
    rim = np.vstack([seat, [[15, 15, 420]]])
    assert (
        unpack._arrow(pieces[5].part.v, np.array([0, 0, 1.0]), np.array([0, 0, 60.0]), rim)[1][2] == 372
    )  # too short to see
    assert unpack._arrow(pieces[5].part.v, np.array([0, 0, 1.0]), np.array([0, 0, 90.0]), rim)[1][2] == 420


def test_small_pieces_get_a_lens_or_a_picture_from_near(file, monkeypatch):
    apart = unpack.make({**file, 'step': 2}, 84, 78)
    assert apart.wide and len(apart.zooms) == 1 and apart.whole is None
    pieces, steps = stool()
    steps[2].pieces[:] = [5]
    monkeypatch.setattr(unpack, 'plan', lambda *_: (pieces, steps))
    one = unpack.make({**file, 'step': 2}, 84, 78)
    whole, a, b = one.whole
    assert one.wide and not one.zooms
    assert 0 <= a[0] < b[0] <= whole.w and 0 <= a[1] < b[1] <= whole.h
    for (x, y), _ in one.arrows:
        assert 0 < x < one.drawing.w and 0 < y < one.drawing.h


def test_pages(file, monkeypatch):
    here = lambda jobs: {n: unpack.make(spec, column, tall) for n, (_, spec, column, tall) in jobs.items()}  # noqa: E731
    monkeypatch.setattr(unpack.render, 'pictures', here)
    title, pages = unpack.pages('stool.step', 'Stool')
    text = ''.join(p.svg() for p in pages)
    assert title == 'Stool' and len(pages) >= 2
    assert '4x leg' in text and '4x screw' in text and '>seat<' in text
