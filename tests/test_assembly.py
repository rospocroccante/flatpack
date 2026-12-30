"""Small assemblies with a known right order, saved to disk, loaded back and planned.

The order is checked twice: against the list written here, and by moving the CadQuery solids along the
plan and measuring with booleans what they cut. The second check shares no code with the planner.
"""

import math
import zipfile

import cadquery as cq
import numpy as np
import pytest

from flatpack import assembly
from flatpack.assembly import load, plan


def block(x, y, z, at=(0, 0, 0)):
    """A box centred on x and y, standing on at[2]."""
    return cq.Workplane().box(x, y, z, centered=(True, True, False)).translate(at)


def rod(r, h, at=(0, 0, 0)):
    return cq.Workplane().circle(r).extrude(h).translate(at)


def screw(at, length=10, r=1.5, down=True):
    """Head on top of `at`, shank below it; the other way round when it goes in from below."""
    s = rod(r, length).translate((0, 0, -length)).union(rod(r * 1.9, r * 1.6))
    return (s if down else s.rotate((0, 0, 0), (1, 0, 0), 180)).translate(at)


CORNERS = [(-40, -25), (40, -25), (40, 25), (-40, 25)]


def holes(plate, r=1.7):
    for x, y in CORNERS:
        plate = plate.cut(rod(r, 400, (x, y, -200)))
    return plate


def sandwich():
    plate = holes(block(100, 70, 4))
    things = [('plate', plate)]
    things += [('spacer', rod(4, 20, (x, y, 4)).cut(rod(1.7, 20, (x, y, 4)))) for x, y in CORNERS]
    things += [('plate', plate.translate((0, 0, 24)))]
    things += [('screw', screw((x, y, 28))) for x, y in CORNERS]
    return things


def closed_box():
    tray = block(80, 50, 30).cut(block(74, 44, 30, (0, 0, 3)))
    return [('tray', tray), ('battery', block(50, 30, 15, (0, 0, 3))), ('lid', block(80, 50, 3, (0, 0, 30)))]


def drawer():
    """The drawer can only leave along -y, and the knob is on the front of it."""
    case = block(80, 60, 40).cut(block(72, 60, 32, (0, -4, 4)))
    knob = cq.Workplane('XZ').circle(4).extrude(8).translate((0, -30, 15))
    return [('case', case), ('drawer', block(70, 54, 22, (0, -3, 4))), ('knob', knob)]


def table():
    """A top with four feet and four screws that go in from below."""
    top = holes(block(100, 70, 12, (0, 0, 40)).cut(block(20, 20, 8, (0, 0, 40))), 1.7)
    legs = [rod(4, 30, (x, y, 10)).cut(rod(1.7, 30, (x, y, 10))) for x, y in CORNERS]
    return (
        [('top', top)]
        + [('leg', leg) for leg in legs]
        + [('screw', screw((x, y, 10), 34, down=False)) for x, y in CORNERS]
    )


def links():
    """Two rings of a chain: neither can leave without cutting the other."""
    ring = cq.Workplane('XZ').center(20, 0).circle(4).revolve(360, (-20, 0, 0), (-20, 1, 0))
    return [('ring', ring), ('ring', ring.rotate((0, 0, 0), (1, 0, 0), 90).translate((20, 0, 0)))]


def save(things, folder, how):
    """Write the assembly as one STEP with names, or as a folder with one STL per piece."""
    if how == 'step':
        out = cq.Assembly(name='object')
        for i, (name, shape) in enumerate(things):
            out.add(shape, name=f'{name}_{i}')
        out.export(str(folder / 'object.step'))
        return folder / 'object.step'
    for i, (name, shape) in enumerate(things):
        cq.exporters.export(shape, str(folder / f'{name}_{i}.stl'), tolerance=0.05, angularTolerance=0.2)
    return folder


def originals(things, pieces):
    """The CadQuery solid of each loaded piece, found by where it sits."""
    solids = [shape.val() for _, shape in things]
    low = min(s.BoundingBox().zmin for s in solids)
    solids = [s.translate(cq.Vector(0, 0, -low)) for s in solids]
    out = []
    for p in pieces:
        lo, hi = p.part.v.min(0), p.part.v.max(0)

        def miss(k, lo=lo, hi=hi):
            b = solids[k].BoundingBox()
            return np.abs(np.r_[lo, hi] - [b.xmin, b.ymin, b.zmin, b.xmax, b.ymax, b.zmax]).max()

        best = min(range(len(solids)), key=miss)
        assert miss(best) < 0.5
        out.append(best)
    assert sorted(out) == list(range(len(solids)))
    return [solids[k] for k in out], [things[k][0] for k in out]


def order(steps, names):
    return [sorted(names[i] for i in s.pieces) for s in steps]


def cuts(steps, solids):
    """The largest volume that a step cuts out of what is in place, on its way in from 6 positions."""
    worst, placed = 0.0, [solids[i] for i in steps[0].pieces]
    for s in steps[1:]:
        for part in (0.02, 0.1, 0.25, 0.5, 0.75, 1.0):
            way = cq.Vector(*s.direction) * (s.distance * part)
            for i in s.pieces:
                for other in placed:
                    worst = max(worst, solids[i].translate(way).intersect(other).Volume())
        placed += [solids[i] for i in s.pieces]
    return worst


@pytest.fixture(params=['step', 'stl'])
def how(request):
    return request.param


CASES = {
    'sandwich': (sandwich, [['plate'], ['spacer'] * 4, ['plate'], ['screw'] * 4]),
    'closed box': (closed_box, [['tray'], ['battery'], ['lid']]),
    'drawer': (drawer, [['case'], ['drawer'], ['knob']]),
    'table': (table, [['top'], ['leg'] * 4, ['screw'] * 4]),
}


@pytest.mark.parametrize('case', CASES)
def test_order_and_free_way(case, how, tmp_path):
    build, right = CASES[case]
    things = build()
    pieces = load(save(things, tmp_path, how))
    solids, names = originals(things, pieces)
    steps = plan(pieces)
    assert order(steps, names) == right
    assert not any(s.forced for s in steps)
    assert cuts(steps, solids) < 1.0


def test_the_boolean_check_can_fail(tmp_path):
    """The proof is worth something only if a wrong order does cut."""
    things = closed_box()
    pieces = load(save(things, tmp_path, 'step'))
    solids, _ = originals(things, pieces)
    steps = plan(pieces)
    assert cuts([steps[0], steps[2], steps[1]], solids) > 100


def test_pieces_stand_on_zero_and_keep_their_names(how, tmp_path):
    pieces = load(save([(n, s.translate((0, 0, -70))) for n, s in sandwich()], tmp_path, how))
    assert min(p.part.v[:, 2].min() for p in pieces) == pytest.approx(0, abs=1e-6)
    assert sorted({p.name for p in pieces}) == ['plate', 'screw', 'spacer']
    assert len({p.kind for p in pieces}) == 3


def test_up_axis(tmp_path):
    things = [(n, s.rotate((0, 0, 0), (1, 0, 0), -90)) for n, s in sandwich()]
    path = save(things, tmp_path, 'step')
    pieces = load(path, up='y')
    size = np.ptp(np.concatenate([p.part.v for p in pieces]), axis=0)
    assert size == pytest.approx([100, 70, 30.4], abs=0.1)
    screws = [p for p in pieces if p.name == 'screw']
    assert min(p.part.v[:, 2].min() for p in screws) > 15  # on top, not mirrored to the bottom
    with pytest.raises(ValueError):
        load(path, up='w')


def crooked():
    """A shape with no symmetry at all, so that its mirror image is another shape."""
    return block(30, 10, 4).union(block(6, 6, 12, (10, 1, 4))).union(block(4, 3, 7, (-12, -3, 4)))


def test_same_kind_however_it_is_turned(how, tmp_path):
    things = [
        ('hook', crooked()),
        ('hook', crooked().rotate((0, 0, 0), (1, 2, 3), 77).translate((60, 0, 0))),
        ('hook', crooked().rotate((0, 0, 0), (0, 1, 0), 180).translate((0, 60, 0))),
        ('kooh', crooked().mirror('YZ').translate((60, 60, 0))),
        ('hook', crooked().union(block(5, 5, 3, (0, 0, 4))).translate((120, 0, 0))),
    ]
    kinds = [p.kind for p in load(save(things, tmp_path, how))]
    solids = load(tmp_path / 'object.step' if how == 'step' else tmp_path)
    where, _ = originals(things, solids)
    volumes = [round(s.Volume()) for s in where]
    full = [k for k, v in zip(kinds, volumes, strict=True) if v == max(volumes)]
    rest = [k for k, v in zip(kinds, volumes, strict=True) if v != max(volumes)]
    assert len(full) == 1 and full[0] not in rest
    assert sorted(rest.count(k) for k in set(rest)) == [1, 3]


def test_turned_pieces_go_on_together(how, tmp_path):
    foot = block(12, 8, 6).cut(block(6, 8, 3, (3, 0, 3)))
    things = [('plate', block(100, 70, 4))]
    things += [
        ('foot', foot.rotate((0, 0, 0), (0, 0, 1), a).translate((x, y, 4)))
        for a, (x, y) in zip((0, 90, 180, 37), CORNERS, strict=True)
    ]
    pieces = load(save(things, tmp_path, how))
    steps = plan(pieces)
    assert [len(s.pieces) for s in steps] == [1, 4]
    assert len({pieces[i].kind for i in steps[1].pieces}) == 1


def test_what_cannot_come_apart_is_forced(how, tmp_path):
    steps = plan(load(save(links(), tmp_path, how)))
    assert [len(s.pieces) for s in steps] == [1, 1]
    assert [s.forced for s in steps] == [False, True]


def test_threads_and_press_fits_are_not_in_the_way(tmp_path):
    plate = holes(block(100, 70, 12), r=1.5)
    things = [('plate', plate)] + [('screw', screw((x, y, 12), r=1.7)) for x, y in CORNERS]
    steps = plan(load(save(things, tmp_path, 'step')))
    assert [len(s.pieces) for s in steps] == [1, 4]
    assert not any(s.forced for s in steps)


def test_hundreds_of_solids_fit_the_steps(tmp_path):
    things = [('board', block(210, 160, 3))]
    for i in range(300):
        h = 4 + i % 25
        things.append((f'peg{h}', block(6, 5, h, (10 * (i % 20) - 95, 10 * (i // 20) - 70, 3))))
    pieces = load(save(things, tmp_path, 'step'))
    assert len(pieces) == 301
    steps = plan(pieces)
    assert len(steps) <= 16
    assert sorted(i for s in steps for i in s.pieces) == list(range(301))
    assert len(steps[0].pieces) == 1
    assert len(plan(pieces, most_steps=3)) <= 3


def test_nested_item_is_one_piece(tmp_path):
    """A board with its chips and a motor of three solids are bought, not built."""
    board = cq.Assembly(name='controller')
    board.add(block(36, 36, 1.6), name='pcb')
    for i in range(6):
        board.add(block(3, 2 + i / 4, 1), name=f'chip{i}', loc=cq.Location((5 * i - 12, 4, 1.6)))
    motor = cq.Assembly(name='motor')
    motor.add(rod(10, 4), name='stator').add(rod(12, 9, (0, 0, 4)), name='bell')
    motor.add(rod(2, 6, (0, 0, 13)), name='shaft')
    whole = cq.Assembly(name='object')
    whole.add(block(150, 100, 4), name='frame')
    whole.add(board, name='controller', loc=cq.Location((0, 0, 4)))
    whole.add(motor, name='motor_l', loc=cq.Location((-55, 0, 4)))
    whole.add(motor, name='motor_r', loc=cq.Location((55, 0, 4), (0, 0, 1), 30))
    whole.export(str(tmp_path / 'object.step'))
    pieces = load(tmp_path / 'object.step')
    assert len(pieces) == 4
    assert len({p.kind for p in pieces}) == 3
    steps = plan(pieces)
    assert sorted(len(s.pieces) for s in steps) == [1, 1, 2]


def test_loose_solids_of_one_product_are_pieces_and_crumbs_are_not(tmp_path):
    """Four studs saved as one product come apart; a dot on the plate stays on the plate."""
    studs = cq.Compound.makeCompound([rod(4, 20, (x, y, 4)).val() for x, y in CORNERS])
    plate = cq.Compound.makeCompound([block(100, 70, 4).val(), block(1, 1, 0.5, (0, 0, 4)).val()])
    whole = cq.Assembly(name='object')
    whole.add(cq.Workplane(plate), name='plate').add(cq.Workplane(studs), name='studs')
    whole.export(str(tmp_path / 'object.step'))
    pieces = load(tmp_path / 'object.step')
    assert sorted(p.name for p in pieces) == ['plate'] + ['studs'] * 4
    assert [len(s.pieces) for s in plan(pieces)] == [1, 4]


def test_view_stays_and_goes_below_when_it_must(tmp_path):
    (tmp_path / 'a').mkdir()
    (tmp_path / 'b').mkdir()
    steps = plan(load(save(sandwich(), tmp_path / 'a', 'step')))
    assert len({s.view for s in steps}) == 1 and steps[0].view[1] > 0
    skirt = block(120, 120, 60).cut(block(112, 112, 55))
    things = [('skirt', skirt), ('chip', block(20, 20, 5, (0, 0, 50)))]
    last = plan(load(save(things, tmp_path / 'b', 'step')))[-1]
    assert last.direction == (0, 0, -1)
    assert last.view[1] < 0


def test_lifted_pieces_clear_the_rest(tmp_path):
    things = sandwich()
    pieces = load(save(things, tmp_path, 'step'))
    for s in plan(pieces)[1:]:
        assert math.dist(s.direction, (0, 0, 0)) == pytest.approx(1)
        assert s.distance > 5
    assert plan(pieces)[-1].distance > 10  # longer than the shank


def test_3mf(tmp_path):
    space = 'http://schemas.microsoft.com/3dmanufacturing/core/2015/02'
    v, t = block(20, 20, 4).val().tessellate(0.1)
    points = ''.join(f'<vertex x="{p.x}" y="{p.y}" z="{p.z}"/>' for p in v)
    faces = ''.join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in t)
    model = (
        f'<model unit="millimeter" xmlns="{space}"><resources><object id="1" name="tile"><mesh>'
        f'<vertices>{points}</vertices><triangles>{faces}</triangles></mesh></object></resources><build>'
        '<item objectid="1"/><item objectid="1" transform="1 0 0 0 1 0 0 0 1 0 0 4"/></build></model>'
    )
    with zipfile.ZipFile(tmp_path / 'object.3mf', 'w') as z:
        z.writestr('3D/3dmodel.model', model)
    pieces = load(tmp_path / 'object.3mf')
    assert [p.name for p in pieces] == ['tile', 'tile']
    assert pieces[0].kind == pieces[1].kind
    assert [s.pieces for s in plan(pieces)] == [[0], [1]]


def nested(objects):
    """A 3MF of objects that are made of other objects. Number 1 is the first of the list."""
    listed = ''.join(
        f'<object id="{n}"><components>{"".join(f"<component objectid='{i}'/>" for i in inside)}</components></object>'
        for n, inside in enumerate(objects, 1)
    )
    return f'<model><resources>{listed}</resources><build><item objectid="{len(objects)}"/></build></model>'


@pytest.mark.parametrize(
    'name, content, said',
    [
        ('3D/3dmodel.model', '<model><resources>', 'cannot read'),
        ('notes.txt', 'hello', 'cannot read'),
        (
            '3D/3dmodel.model',
            '<model xmlns:p="production"><resources/><build><item objectid="1" p:path="/3D/a.model"/></build></model>',
            'keeps its parts in several files',
        ),
        (None, 'hello', 'cannot read'),
        ('3D/3dmodel.model', '<!DOCTYPE model [<!ENTITY a "aaaa">]><model>&a;</model>'.encode('utf-16'), 'not a plain'),
        ('3D/3dmodel.model', nested([(1, 1)]), 'inside itself'),
        ('3D/3dmodel.model', nested([(n - 1, n - 1) for n in range(1, 40)]), 'too large'),
    ],
)
def test_a_3mf_that_cannot_be_read(tmp_path, name, content, said):
    file = tmp_path / 'object.3mf'
    if name:
        with zipfile.ZipFile(file, 'w') as z:
            z.writestr(name, content)
    else:
        file.write_text(content)
    with pytest.raises(ValueError, match=said):
        load(file)


@pytest.mark.parametrize('copies, corners', [(1, 200), (5, 40)])
def test_a_3mf_with_too_many_corners(tmp_path, monkeypatch, copies, corners):
    monkeypatch.setattr(assembly, 'MOST', 100)
    with zipfile.ZipFile(tmp_path / 'object.3mf', 'w') as z:
        z.writestr(
            '3D/3dmodel.model',
            f'<model><resources><object id="1"><mesh><vertices>{"<vertex/>" * corners}</vertices></mesh></object>'
            f'<object id="2"><components>{"<component objectid='1'/>" * copies}</components></object></resources>'
            '<build><item objectid="2"/></build></model>',
        )
    with pytest.raises(ValueError, match='too large'):
        load(tmp_path / 'object.3mf')


def test_a_3mf_packed_in_another_way(tmp_path):
    with zipfile.ZipFile(tmp_path / 'object.3mf', 'w', zipfile.ZIP_BZIP2) as z:
        z.writestr('3D/3dmodel.model', '<model/>')
    with pytest.raises(ValueError, match='not a plain'):
        load(tmp_path / 'object.3mf')


def test_nothing_to_load(tmp_path):
    with pytest.raises(ValueError):
        load(tmp_path)
    with pytest.raises(ValueError):
        load(tmp_path / 'object.obj')
    assert plan([]) == []


def test_parts_that_overlap_leave_as_one_block(tmp_path):
    """Two motors drawn as a body, a propeller and a cone that cut each other: they go on whole, after their plate."""
    things = [('base', block(100, 60, 20)), ('plate', block(100, 60, 4, (0, 0, 20)))]
    for x in (-30, 30):
        things += [
            ('motor', rod(8, 20, (x, 0, 24)).union(rod(2, 12, (x, 0, 44)))),
            ('prop', block(40, 6, 4, (x, 0, 46))),
            ('cone', rod(6, 14, (x, 0, 44))),
        ]
    steps = plan(load(save(things, tmp_path, 'step')))
    names = [n for n, _ in things]
    assert order(steps, names)[:2] == [['base'], ['plate']]
    for s in steps[2:]:
        assert s.direction == (0, 0, 1) and s.forced
        assert {names[i] for i in s.pieces} == {'motor', 'prop', 'cone'}


def test_missing_holes_do_not_stop_a_screw(tmp_path):
    """Long screws through boards that the file draws without holes."""
    things = [('plate', block(60, 60, 4))] + [('board', block(40, 40, 3, (0, 0, z))) for z in (10, 18)]
    things += [('rod', rod(1.5, 26, (x, y, 0))) for x in (-15, 15) for y in (-15, 15)]
    steps = plan(load(save(things, tmp_path, 'step')))
    assert not any(s.forced for s in steps)
    assert [len(s.pieces) for s in steps if 3 in s.pieces] == [4]


def test_clamp_halves_are_two_pieces(tmp_path):
    """Two halves of a clamp in one product: as one piece they could never get around the tube."""
    tube = rod(5, 80, (0, 0, 0))
    ring = rod(9, 10, (0, 0, 35)).cut(rod(5, 80))
    halves = [ring.intersect(block(40, 20, 100, (0, y, 0))).val() for y in (-10, 10)]
    whole = cq.Assembly(name='object')
    whole.add(tube.union(block(60, 60, 5, (0, 0, -5))).union(rod(12, 5, (0, 0, 80))), name='tube')
    whole.add(cq.Workplane(cq.Compound.makeCompound(halves)), name='clamp')
    whole.export(str(tmp_path / 'object.step'))
    pieces = load(tmp_path / 'object.step')
    assert sorted(p.name for p in pieces) == ['clamp', 'clamp', 'tube']
    assert not any(s.forced for s in plan(pieces))
