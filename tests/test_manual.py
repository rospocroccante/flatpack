"""From a manual file to pages."""

import math
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from flatpack import ink, layout, library, manual, scene
from flatpack.library import Mistake
from flatpack.lineart import Drawing, Part, rotate, translate


def block(x=100, y=60, z=40):
    """A box as a mesh, from the origin."""
    v = [(a, b, c) for a in (0, x) for b in (0, y) for c in (0, z)]
    t = [
        (0, 1, 3),
        (0, 3, 2),
        (4, 6, 7),
        (4, 7, 5),
        (0, 4, 5),
        (0, 5, 1),
        (2, 3, 7),
        (2, 7, 6),
        (0, 2, 6),
        (0, 6, 4),
        (1, 5, 7),
        (1, 7, 3),
    ]
    return Part.raw(v, t)


def length(d):
    """All the lines of a drawing together, in page mm."""
    total = 0
    for path in re.findall(r'd="([^"]+)" fill="none"', d.markup):
        for line in path.split('M')[1:]:
            p = np.array([q.split() for q in line.split('L')], float)
            total += np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
    return total


def test_a_box_shows_nine_of_its_twelve_edges():
    d = Drawing([block()], width=80)
    sides = [math.dist(d.pt(0, 0, 0), d.pt(*p)) for p in ((100, 0, 0), (0, 60, 0), (0, 0, 40))]
    assert length(d) == pytest.approx(3 * sum(sides), rel=0.03)


def test_what_is_behind_is_not_drawn():
    front, small = block(), block(20, 20, 20)
    alone = Drawing([front], width=80)
    behind = small.moved(translate(*(front.v.mean(0) - small.v.mean(0) - 200 * alone.basis[2])))
    before = small.moved(translate(*(front.v.mean(0) - small.v.mean(0) + 200 * alone.basis[2])))
    assert length(Drawing([front, behind], width=80)) == pytest.approx(length(alone), rel=0.005)
    assert length(Drawing([front, before], width=80)) > 1.2 * length(alone)


def test_a_mark_goes_where_the_part_can_be_seen():
    behind, before = block(100, 10, 100).moved(translate(0, 50, 0)), block(70, 10, 300).moved(translate(-1, 0, -100))
    d = Drawing([behind, before], -90, 0, width=100, find=[0])
    assert d.pt(69, 0, 0)[0] < d.spots[0][0] < d.pt(100, 0, 0)[0], 'the block before it hides the rest'
    larger = block(300, 10, 300).moved(translate(-100, 0, -100))
    assert Drawing([behind, larger], -90, 0, width=100, find=[0]).spots == {0: None}


def test_a_mark_on_a_bent_part_touches_it():
    a, b = block(100, 10, 10), block(10, 10, 100)
    corner = Part.raw(np.vstack([a.v, b.v]), np.vstack([a.t, b.t + len(a.v)]))
    d = Drawing([corner], -90, 0, width=100, find=[0])
    x, y = d.spots[0]
    assert 0 < x < 10 or 90 < y < 100, 'the middle of the box around it is empty'


def test_a_window_shows_only_what_is_around_its_point():
    d = Drawing([block()], width=30, window=((100, 0, 40), 10, 10))
    assert (d.w, d.h) == pytest.approx((30, 30))
    assert d.pt(100, 0, 40) == pytest.approx((15, 15))
    numbers = [float(v) for path in re.findall(r'd="([^"]+)"', d.markup) for v in re.findall(r'-?\d+\.\d+', path)]
    assert min(numbers) > -1 and max(numbers) < 31


@pytest.fixture
def blocks(monkeypatch):
    """Instead of the library: `b100` is a cube with sides of 100 and a port on its back."""

    def get(name, **settings):
        s = int(name[1:])
        return library.Thing(name, [block(s, s, s)], {'port': (s / 2, s, s / 2)})

    monkeypatch.setattr(library, 'get', get)


def test_objects_stand_where_they_are_told(blocks):
    s = scene.Scene(
        [
            'b100',
            {'b20': {'on': 'b100'}},
            {'b50': {'right_of': 'b100', 'gap': 10}},
            {'b30': {'before': 'b100', 'gap': 5, 'at': [0, 0, 7]}},
            'b40',
        ]
    )
    low, high = ({n: t.box[end] for n, t in s.things.items()} for end in (0, 1))
    assert low['b20'] == pytest.approx((40, 40, 100))
    assert low['b50'] == pytest.approx((110, 25, 0))
    assert high['b30'] == pytest.approx((65, -5, 37))
    assert low['b40'][0] > high['b30'][0], 'without a place it goes right of the last one'


def test_the_name_of_an_object_can_be_a_number(blocks):
    s = scene.Scene([{'b100': {'as': 1}}, {'b20': {'as': 2, 'on': 1}}])
    assert s.place('2.bottom')[2] == pytest.approx(100)
    with pytest.raises(Mistake, match='There are: 1, 2'):
        s.place('3.top')


@pytest.mark.parametrize('turn', [0, 90, 180, 200])
@pytest.mark.parametrize('way', ['into', 'off'])
def test_an_object_on_its_way_is_in_line_with_its_place(blocks, turn, way):
    s = scene.Scene([{'b100': {'turn': turn}}, {'b20': {way: 'b100.port', 'away': 30}}])
    port, out = s.place('b100.port'), rotate('z', turn)[:3, :3] @ [0, 1, 0]
    ((start, end),) = s.moves
    if way == 'off':
        start, end = end, start
    assert end == pytest.approx(port)
    assert start == pytest.approx(port + 30 * out)
    assert ((s.things['b20'].parts[0].v - port) @ out).min() == pytest.approx(30, abs=4)


@pytest.mark.parametrize(
    'looks', [{'pose': 'reach'}, {'pose': 'reach', 'flip': True}, {'pose': 'up'}, {'pose': 'stand'}]
)
def test_a_person_holds_a_thing_in_the_hand(blocks, looks):
    show = [{'person': {**looks, 'grow': 0.8}}, {'b200': {'held_by': 'person'}}]
    picture = scene.make({'show': show, 'view': 'top'})
    low, high = (
        scene.Scene([{n: dict(v)} for item in show for n, v in item.items()], seen_from=scene.VIEWS['top'])
        .things['b200']
        .box
    )
    x, y, tall, _ = picture.people[0]
    body = ink.Page(200, 200).person(x, y, tall, **looks)
    hands = [body(arm[-1]) for arm in ink.ARMS[looks['pose']]][: 2 if looks['pose'] == 'reach' else 1]
    under = picture.drawing.pt([*(low + high)[:2] / 2, low[2]])
    assert under == pytest.approx(np.mean(hands, axis=0) - [0, 0.035 * tall], abs=0.2)


def test_a_cable_joins_two_ports_and_stays_above_the_floor(blocks):
    s = scene.Scene(['b100', {'b50': {'right_of': 'b100', 'gap': 200}}], [['b100.port', 'b50.port']])
    (cable,) = s.cables
    for ref in ('b100.port', 'b50.port'):
        assert np.linalg.norm(cable.v - s.place(ref), axis=1).min() < 0.01
    assert cable.v[:, 2].min() >= 0


def test_on_and_off_are_words(tmp_path):
    f = tmp_path / 'm.yaml'
    f.write_text('title: x\nsteps:\n  - show: [{card: {on: crate, off: "no"}}]\n    wide: true\n')
    step = manual.load(f)['steps'][0]
    assert step['show'] == [{'card': {'on': 'crate', 'off': 'no'}}] and step['wide'] is True


@pytest.mark.parametrize(
    'step, said',
    [
        ({'shoe': ['card']}, 'step 1: "shoe" is not known here. Did you mean "show"?'),
        ({'show': ['cart']}, 'step 1: there is no object called "cart". There are: '),
        ({'show': ['card'], 'names': {'nose': 'x'}}, 'step 1: card has no place called "nose". It has: '),
        ({'show': ['card'], 'names': {'crate.top': 'x'}}, 'step 1: "crate" is not in this picture'),
        ({'show': ['card', 'card']}, 'step 1: two objects are called "card"'),
        ({'show': ['card'], 'view': 'up'}, 'step 1: there is no view called "up"'),
        ({'show': [{'card': {'size': 3}}]}, 'step 1: card has no setting called "size". It has: enlarge'),
        ({'show': ['card'], 'sizes': [{'from': 'card'}]}, 'step 1, sizes: "to" is missing'),
        ({'show': []}, 'step 1: a picture needs at least one object'),
        ({'right': {'show': ['card']}}, 'step 1, right: "say" is missing'),
        ('print it', 'step 1: this should have settings'),
        ({'do': None}, 'step 1: "do" is empty'),
        ({'show': 'card'}, 'step 1: "show" should be a list. This is not: card'),
        ({'show': ['card'], 'names': ['card.label']}, 'step 1: "names" should have a name and a value on each line'),
        ({'show': ['card'], 'view': 45}, 'step 1: "view" should be a list of 2 numbers. This is not: 45'),
        ({'show': ['card'], 'link': ['card.label']}, 'step 1: "link" is a list of pairs'),
        ({'show': ['card'], 'arrows': [{'from': 'card'}]}, 'step 1: an arrow needs "to"'),
        ({'show': ['card', 'crate', {'person': {'right_of': 2}}]}, 'step 1: "2" is not in this picture'),
        ({'show': ['card', {'crate': {'gap': 'wide'}}]}, 'step 1: "gap" should be a number. This is not: wide'),
        ({'show': [{'card': {'at': 5}}]}, 'step 1: "at" should be a list of 3 numbers. This is not: 5'),
        ({'show': [{'card': {'grow': 0}}]}, 'step 1: "grow" should be a number above 0. This is not: 0'),
        ({'show': [{'card': {'tone': 'red'}}]}, 'step 1: there is no tone called "red". There are: grey'),
        ({'show': [{'card': {'enlarge': 'big'}}]}, 'step 1: card cannot be made with enlarge: big'),
        ({'show': [{'person': {'pose': 'dance'}}]}, 'step 1: there is no pose called "dance". There are: stand'),
        ({'show': [{'person': {'name': 'Ann'}}]}, 'step 1: a person has no setting called "name". It has: pose'),
    ],
)
def test_a_mistake_is_told_with_its_step(step, said):
    with pytest.raises(Mistake) as e:
        manual.pages({'title': 'x', 'steps': [step]})
    assert said in str(e.value)


@pytest.mark.parametrize(
    'content, said',
    [(None, 'cannot read'), (b'\x89PNG', 'is not valid YAML'), (b'title: [', 'is not valid YAML')],
)
def test_a_manual_that_cannot_be_read(tmp_path, content, said):
    f = tmp_path / 'm.yaml'
    if content:
        f.write_bytes(content)
    with pytest.raises(Mistake, match=said):
        manual.load(f)


def test_no_pdf_is_never_a_success(tmp_path, monkeypatch):
    pages = [ink.Page(100, 100)]
    with pytest.raises(Mistake, match='cannot write'):
        ink.write(pages, tmp_path / 'no such folder' / 'x.pdf', 'x')
    monkeypatch.setenv('CHROME', shutil.which('false'))
    with pytest.raises(Mistake, match='Chrome did not print the PDF'):
        ink.write(pages, tmp_path / 'x.pdf', 'x')


@pytest.mark.parametrize(
    'top, said',
    [
        ({'steps': [{'do': 'x'}, None]}, 'step 2: this should have settings'),
        ({'need': [{'card': {'scale': 75}}]}, 'a "scale" of 75 is wider than the page'),
        ({'objects': {'chair': '~/no chair.step'}}, f'there is no file {(Path.home() / "no chair.step").resolve()}'),
        (
            {'objects': {'stool': {'file': 'stool.step', 'points': {'knob': [0, 10]}}}},
            '"objects", stool, "knob" should be a list of 3 numbers',
        ),
    ],
)
def test_a_mistake_outside_the_steps_is_told(top, said):
    with pytest.raises(Mistake, match=re.escape(said)):
        manual.pages({'title': 'x', 'steps': [{'do': 'x'}], **top}, folder=Path(__file__).parents[1] / 'models')


def test_wrapped_lines_fit():
    text = 'Connect the phone to the computer with the cable and wait until the screen lights up'
    lines = ink.wrap(text, 4, 50)
    assert ' '.join(lines) == text and len(lines) > 2
    assert all(ink.text_width(s, 4) <= 50 for s in lines)


def test_a_number_stays_with_its_unit():
    for width in range(12, 40):
        lines = ink.wrap('Drill 8 mm holes 1,5 m apart, wait 10 min and use 80 % of 2 Nm', 4, width)
        assert not any(re.search(r'\d$', s) for s in lines), 'a line ends with a bare number'
    assert ink.wrap('Take 4 screws', 4, 13) == ['Take 4', 'screws'], 'only units are held'


def test_a_size_stands_clear_of_its_arrow():
    rng = np.random.default_rng(2)
    for text in ('5 m', '1,5 m', '150 mm'):
        wide, tall = ink.text_width(text, layout.SIZE, True), 0.72 * layout.SIZE
        for a, b in rng.uniform(0, 60, (400, 2, 2)):
            x, y, anchor = layout._beside(a, b, text)
            left = x - wide / 2 if anchor == 'middle' else x
            px, py = (a + (b - a) * np.linspace(0, 1, 200)[:, None]).T
            assert not ((px > left) & (px < left + wide) & (py > y - tall) & (py < y)).any()


@pytest.mark.parametrize(
    'command',
    [
        'echo one two three four five six seven',
        """printf '%s|' 'a  b' "c   'd'" e | tr a-c x-z | sed 's/ /_/g' && echo it\\'s done""",
        '    printf "%s " one two three | grep -v two || echo none of them',
    ],
)
def test_a_long_command_still_runs_when_copied(command):
    def run(text):
        return subprocess.run(['/bin/sh', '-c', text], capture_output=True, text=True, check=True).stdout

    said = run(command)
    for columns in range(12, 90, 6):
        lines = ink.wrap_code(command, columns)
        assert run('\n'.join(lines)) == said, columns
        assert columns > 30 or len(lines) > 1
    assert ink.wrap_code(command, 200) == [command.strip()]


def test_names_beside_a_picture_do_not_overlap():
    rng = np.random.default_rng(1)
    for _ in range(300):
        heights = rng.uniform(3, 9, rng.integers(1, 9))
        high = heights.sum() + 1.2 * (len(heights) - 1) + rng.uniform(0, 40)
        tops = np.array(layout._spread(np.sort(rng.uniform(-10, high + 10, len(heights))), heights, 0, high))
        assert tops[0] > -1e-6 and tops[-1] + heights[-1] < high + 1e-6
        assert (np.diff(tops) > heights[:-1] + 1.2 - 1e-6).all()


def test_a_heading_goes_to_the_next_page_with_its_steps():
    tall = layout.Block(lambda *_: 120)
    first, second = layout.arrange([tall, tall, layout.heading('Next'), tall], 'A4')
    assert 'Next' not in first.svg() and 'Next' in second.svg()


def test_one_sheet_shrinks_the_pictures_or_says_no():
    assert len(layout.arrange([layout.Block(lambda page, x, y, width, k: 300 * k)] * 2, 'A4', sheet=True)) == 1
    with pytest.raises(Mistake, match='does not fit'):
        layout.arrange([layout.Block(lambda *_: 200)] * 2, 'A4', sheet=True)


@pytest.mark.skipif(not shutil.which('pdftotext'), reason='pdftotext reads the PDF back')
def test_a_file_becomes_a_pdf(tmp_path):
    f = tmp_path / 'm.yaml'
    f.write_text("""
title: A box
need: [{card: {text: Cards, count: 2}}, crate]
steps:
  - section: First
  - do: Put the card on the box.
    show: [crate, {card: {on: crate, enlarge: 4}}]
    names: {card.label: the card}
    run: echo done
  - do: Do not turn it 180°.
    right: {show: [crate], say: straight}
    wrong: {show: [{crate: {turn: 180}}], say: turned}
""")
    out = manual.build(f)
    text = subprocess.run(['pdftotext', out, '-'], capture_output=True, text=True, check=True).stdout
    for words in (
        '2x Cards',
        'First',
        'Put the card on the box.',
        'the card',
        'echo done',
        'Do not turn it 180°.',
        'straight',
        'turned',
    ):
        assert words in text


def test_a_screen_can_show_a_number():
    [page] = manual.pages(
        {'title': 'x', 'sheet': True, 'steps': [{'show': ['laptop'], 'screens': {'laptop.screen': 2.5}}]}
    )
    assert '>2.5<' in page.svg()


def test_a_step_can_have_several_warnings():
    [page] = manual.pages(
        {
            'title': 'x',
            'paper': 'A4',
            'sheet': True,
            'steps': [
                {'do': 'Fly.', 'show': ['card'], 'warn': ['Not in the wind.', 'Not at night.'], 'ok': 'It lands.'}
            ],
        }
    )
    assert all(words in page.svg() for words in ('Not in the wind.', 'Not at night.', 'It lands.'))
