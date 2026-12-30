"""Every object of the library can be built, stood up and pointed at."""

from pathlib import Path

import numpy as np
import pytest

from flatpack import library


@pytest.mark.parametrize('name', sorted(library.catalogue()))
def test_places_are_on_the_object(name):
    thing = library.get(name)
    low, high = thing.box
    slack = 0.03 * (high - low).max() + 1
    for place in thing.points:
        p = thing.point(place)
        assert (p > low - slack).all() and (p < high + slack).all(), f'{place} is beside the object'
        assert np.linalg.norm(thing.outward(place)) == pytest.approx(1)
    for face, corners in thing.faces.items():
        o, x, opposite, y = np.asarray(corners)
        assert abs((x - o) @ (y - o)) < 0.05 * np.linalg.norm(x - o) * np.linalg.norm(y - o), f'{face} is not square'
        assert opposite == pytest.approx(x + y - o, abs=0.02 * (high - low).max()), f'{face} is not flat'


def test_places_follow_the_settings():
    assert library.get('measure', length=300).point('blade_end')[0] == pytest.approx(300, abs=5)


def test_an_object_is_built_once(monkeypatch):
    first = library.get('card')
    monkeypatch.setattr(library, '_build', lambda *_: pytest.fail('built again'))
    assert np.array_equal(library.get('card').parts[0].v, first.parts[0].v)


STOOL = Path(__file__).parents[1] / 'models' / 'stool.step'


def test_a_file_becomes_an_object():
    stool = library.from_file('stool', str(STOOL), changed=library.changed(STOOL), points={'spot': [10, 0, 5]})
    low, high = stool.box
    assert low[2] == pytest.approx(0) and (low + high)[:2] == pytest.approx([0, 0], abs=0.1)
    assert {'seat', 'leg_1', 'leg_4', 'screw_1', 'bar_2'} <= set(stool.points)
    assert stool.point('seat')[2] == pytest.approx(high[2], abs=1), 'on top of the seat, where a finger can touch it'
    assert stool.outward('screw_1') == pytest.approx([0, 0, 1]) and stool.point('screw_1')[2] > high[2] - 10
    assert stool.point('spot') == pytest.approx([10, 0, 5])


def test_a_file_that_is_no_3d_file(tmp_path):
    f = tmp_path / 'notes.txt'
    f.write_text('hello')
    with pytest.raises(library.Mistake, match='is not a .step'):
        library.from_file('notes', str(f))
