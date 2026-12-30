"""From sentences and pictures to pages: what goes where, and how large."""

import math
from collections.abc import Callable
from dataclasses import dataclass, replace

from .ink import INK, Page, text_width, wrap, wrap_code
from .library import Mistake
from .scene import Picture

PAPER = {  # width, height, columns
    'A4': (210, 297, 2),
    'A3': (297, 420, 3),
    'A4 landscape': (297, 210, 3),
    'A3 landscape': (420, 297, 4),
}
MARGIN, GUTTER, ROW = 13, 9, 6
NUMBER, TEXT, NAME, CODE = 15, 4.3, 3.5, 2.9  # letter sizes
SIZE = 4  # letters of a size
NAMES = 30  # widest name beside a picture
RING = 4


class Nowhere:
    """A page that keeps nothing. Drawing on it tells how much room something takes."""

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


NOWHERE = Nowhere()


@dataclass
class Step:
    number: int = 0
    name: object = None  # of its picture
    do: str = ''
    run: str = ''
    wait: tuple = ()  # sentences, as in the two below
    warn: tuple = ()
    ok: tuple = ()
    picture: Picture | None = None
    right: tuple | None = None  # picture, sentence
    wrong: tuple | None = None
    frame: bool = False
    loud: bool = False

    @property
    def wide(self):
        return bool(self.picture and self.picture.wide or self.right and self.wrong)


@dataclass
class Block:
    draw: Callable  # (page, x, y, width, k) -> height it takes. k is the scale of the pictures
    alone: bool = False  # on a page of its own in a booklet
    leads: bool = False  # stays on the page of the block below it


def words(page, x, y, width, text, size=TEXT, **style):
    """Writes text below y, broken to fit the width. Returns the height it takes."""
    lines = wrap(text, size, width, style.get('bold', False))
    page.text(x, y + 0.76 * size, '\n'.join(lines), size, **style)
    return size * (1.36 * len(lines) - 0.36)


def command(page, x, y, width, text):
    lines = wrap_code(text, int((width - 4) / (0.602 * CODE)))
    height = CODE * 1.45 * len(lines) + 2.6
    page.rect(x, y, width, height, 1, '#f1f1f1', 0)
    page.text(x + 2, y + 1.2 + CODE, '\n'.join(lines), CODE, mono=True, lh=1.45)
    return height


def _spread(wanted, heights, low, high):
    """Tops as near as possible to the wanted ones, one below the other, between low and high."""
    tops, floor = [], low
    for w, h in zip(wanted, heights):
        tops.append(max(w, floor))
        floor = tops[-1] + h + 1.2
    for i in reversed(range(len(tops))):
        tops[i] = min(tops[i], high - heights[i])
        high = tops[i] - 1.2
    return tops


def _tall(lines):
    return NAME * (1.36 * len(lines) - 0.36)


def _marks(page, p, x, y, k):
    """Arrows and rings of a picture whose corner is at x, y."""
    for a, b in p.arrows:
        a, b = (x + a[0] * k, y + a[1] * k), (x + b[0] * k, y + b[1] * k)
        page.arrow(a, b, min(2.4, 0.5 + 0.14 * math.dist(a, b)))
    for px, py in p.rings:
        for stroke, color in (1.6, '#fff'), (0.6, INK):
            page.circle(x + px * k, y + py * k, RING, 'none', stroke, color)


def _beside(a, b, text):
    """Where the text of a size goes: above a flat arrow, to the right of a steep one, and clear of both."""
    x, y, run, rise = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2, abs(b[0] - a[0]), abs(b[1] - a[1])
    if run > rise:
        return x, y - 1.8 - rise / run * min(run, text_width(text, SIZE, True)) / 2, 'middle'
    return x + 1.6 + 0.4 * SIZE * run / max(rise, 1e-6), y + 0.36 * SIZE, 'start'


def _from_near(page, x, y, width, k, p):
    """All of the object, small, and beside it the framed picture of the place where the step happens."""
    whole, a, b = p.whole
    small, d = min(k, 1), p.drawing
    left = whole.w * small + 9
    spot = {}
    height = picture(page, x + left, y, width - left, k, replace(p, whole=None, framed=spot))
    top = y + max(0, height - whole.h * small) / 2
    page.drawing(whole, x, top, small)
    a, b = ((x + q[0] * small, top + q[1] * small) for q in (a, b))
    for stroke, color in (1.7, '#fff'), (0.6, INK):
        page.rect(*a, b[0] - a[0], b[1] - a[1], 1.5, 'none', stroke, color)
    fx, fy, fk = spot['x'], spot['y'], spot['k']
    page.line([(b[0], a[1] + 1), (fx, fy + 5)], 0.3)
    page.line([(b[0], b[1] - 1), (fx, fy + d.h * fk - 5)], 0.3)
    return max(height, whole.h * small)


def picture(page, x, y, width, k, p):
    """Draws a picture and its marks in the middle of the width. Returns the height it takes."""
    if p.whole:
        return _from_near(page, x, y, width, k, p)
    d = p.drawing
    # names stand on the left and on the right, all on the left when a lens takes the right
    sides = [
        sorted((n for n in p.names if (n[0] > d.w / 2 and not p.zooms) == right), key=lambda n: n[1])
        for right in (False, True)
    ]
    texts = [[wrap(n[2], NAME, NAMES) for n in names] for names in sides]
    room = [max((text_width(s, NAME) for lines in t for s in lines), default=-5) + 5 for t in texts]
    small = min(k, 1)
    lens = max((z[2].drawing.w for z in p.zooms), default=0) * small
    side = lens + 7 if p.zooms else 0
    k = min(k, (width - sum(room) - side) / d.w)
    under = [2 + _tall(wrap(z[3], NAME, lens)) if z[3] else 0 for z in p.zooms]
    stacks = [sum(_tall(lines) + 1.2 for lines in t) for t in texts]
    height = max(d.h * k, *stacks, sum(lens + u + 3 for u in under))
    top, y = y, y + (height - d.h * k) / 2
    x += (width - sum(room) - side - d.w * k) / 2 + room[0]

    def at(q):
        return x + q[0] * k, y + q[1] * k

    if p.framed is None:
        page.drawing(d, x, y, k)
    else:
        p.framed.update(x=x, y=y, k=k)
        page.drawing(d, x, y, k, clip=(d.w * k, d.h * k, 5))
        page.rect(x, y, d.w * k, d.h * k, 5, 'none', 0.55)
    for (a, b, c, e, f, g), w, h, content in p.screens:
        page.face((a * k, b * k, c * k, e * k, *at((f, g))), w, h, content)
    for a, b, text in p.sizes:
        a, b = at(a), at(b)
        *place, anchor = _beside(a, b, text)
        span = text_width(text, SIZE, True) + 2.4  # kept white: a line that ends at a number looks like a minus
        left = place[0] - (span / 2 if anchor == 'middle' else 1.2)
        page.rect(left, place[1] - 0.8 * SIZE, span, 0.83 * SIZE, 0, '#fff', 0)
        page.curve([a, b], 0.5, start=True)
        page.text(*place, text, SIZE, bold=True, anchor=anchor, halo=True)
    _marks(page, p, x, y, k)
    for px, py, tall, settings in p.people:
        page.person(*at((px, py)), tall * k, **settings)
    edges = (x - 4, 'end', 1), (x + d.w * k + 4, 'start', -1)
    for names, lines, (edge, anchor, toward) in zip(sides, texts, edges):
        heights = [_tall(s) for s in lines]
        wanted = [at(n)[1] - h / 2 for n, h in zip(names, heights)]
        for n, s, h, t in zip(names, lines, heights, _spread(wanted, heights, top, top + height)):
            page.text(edge, t + 0.76 * NAME, '\n'.join(s), NAME, anchor=anchor)
            page.line([(edge + toward, t + h / 2), at(n)], 0.3)
            page.circle(*at(n), 0.55, INK, 0)
    lx, ly = x + d.w * k + room[1] + 7, top
    for (zx, zy, detail, text), u in zip(p.zooms, under):
        page.lens(lx, ly, lens, lens, to=at((zx, zy)))
        page.drawing(detail.drawing, lx, ly, small, clip=(lens, lens, 6))
        _marks(page, detail, lx, ly, small)
        page.rect(lx, ly, lens, lens, 6, 'none', 0.55)
        if text:
            words(page, lx, ly + lens + 2, lens, text, NAME)
        ly += lens + u + 3
    return height


def intro(page, x, y, width, s):
    """Number, sentence and command. Returns the height they take."""
    indent = 0
    if s.number:
        page.text(x - 0.5, y + 0.73 * NUMBER, str(s.number), NUMBER, bold=True)
        indent = text_width(str(s.number), NUMBER, True) + 2.5
    style = {'size': 5.6, 'bold': True} if s.loud else {}
    used = words(page, x + indent, y + 0.4, width - indent, s.do, **style) if s.do else 0
    if s.run:
        used += 2 + command(page, x + indent, y + used + 2, width - indent, s.run)
    return max(used, 0.74 * NUMBER if s.number else 0)


def step(page, x, y, width, k, s, top=0):
    """Draws a step. The picture starts below `top`, so that it lines up with its neighbours."""
    if s.frame:
        inside = replace(s, frame=False, loud=True)
        height = step(NOWHERE, 0, 0, width - 8, k, inside) + 8
        page.rect(x, y, width, height, 3, 'none', 0.9)
        step(page, x + 4, y + 4, width - 8, k, inside)
        return height
    start = y
    y += max(intro(page, x, y, width, s), top) + 3
    if s.picture:
        y += picture(page, x, y, width, k, s.picture) + 2
    pair = [p for p in ((s.right, False), (s.wrong, True)) if p[0]]
    if pair:
        w = (width - GUTTER * (len(pair) - 1)) / len(pair)
        heights = []
        for i, ((p, say), wrong) in enumerate(pair):
            px = x + i * (w + GUTTER)
            h = picture(page, px, y, w, k, p)
            if wrong:
                page.cross(px + 0.1 * w, y, 0.8 * w, h)
            else:
                page.tick(px, y)
            heights.append(h + 1.5 + words(page, px + w / 2, y + h + 1.5, w, say, NAME, anchor='middle'))
        y += max(heights) + 2
    for texts, sign in (s.wait, page.wait), (s.ok, page.tick), (s.warn, page.warning):
        for text in texts:
            sign(x, y, 7)
            y += max(7, words(page, x + 10, y + 1.4, width - 10, text, 3.9, bold=True) + 1.4) + 2
    return y - start


def row(steps, columns):
    """Steps side by side. A wide one takes two columns, and a row that is not full is stretched a little."""
    spans = [min(2 if s.wide else 1, columns) for s in steps]

    def draw(page, x, y, width, k):
        stretch = min(columns / sum(spans), 1.5)
        one = (width - GUTTER * (columns - 1)) / columns
        widths = [(one * n + GUTTER * (n - 1)) * stretch for n in spans]
        top = max(intro(NOWHERE, 0, 0, w, s) for s, w in zip(steps, widths))
        height = 0
        for s, w in zip(steps, widths):
            height = max(height, step(page, x, y, w, k, s, top))
            x += w + GUTTER
        return height

    return Block(draw)


def lines(steps, columns):
    """Which steps stand side by side."""
    out, used = [], columns
    for s in steps:
        n = min(2 if s.wide else 1, columns)
        if used + n > columns:
            out.append([])
            used = 0
        out[-1].append(s)
        used += n
    return out


def heading(title):
    def draw(page, x, y, width, k):
        page.line([(x, y + 0.5), (x + width, y + 0.5)], 0.9)
        page.text(x, y + 8.5, title, 6.5, bold=True)
        return 10

    return Block(draw, leads=True)


def cover(title, subtitle, p, room):
    """Front page of a booklet: the title on top, the picture in the middle of what is left of the room."""

    def draw(page, x, y, width, k):
        size = min(30, 30 * width / text_width(title, 30, True))
        used = words(page, x, y, width + 1, title, size, bold=True) + 5
        if subtitle:
            used += words(page, x, y + used, 0.85 * width, subtitle, 6)
        if p:
            free = room - used - 12
            k = min(2.2, free / p.drawing.h)
            spare = free - picture(NOWHERE, x, y, width, k, p)
            picture(page, x, y + used + 12 + spare / 2, width, k, p)
        return room

    return Block(draw, alone=True)


def banner(title, subtitle, p):
    """Top of a single sheet: the title on the left, the picture on the right."""

    def draw(page, x, y, width, k):
        left = 0.4 * width if p else width
        size = min(19, 19 * left / max(text_width(w, 19, True) for w in title.split()))
        used = words(page, x, y, left, title, size, bold=True) + 5
        if subtitle:
            used += words(page, x, y + used, left, subtitle, 5.2)
        beside = picture(page, x + left + GUTTER, y, width - left - GUTTER, 1.3 * k, p) if p else 0
        return max(used, beside)

    return Block(draw)


def need(items, columns):
    """What to have at hand: (picture, count, name) in rows, standing on the same line."""

    def draw(page, x, y, width, k):
        n = min(range(2, 2 * columns + 2), key=lambda n: (-len(items) % n, math.ceil(len(items) / n)))
        w = (width - GUTTER * (n - 1)) / n
        start = y
        for i in range(0, len(items), n):
            line = items[i : i + n]
            tall = [picture(NOWHERE, 0, 0, w, k, p) for p, _, _ in line]
            below = 0
            for j, ((p, count, name), h) in enumerate(zip(line, tall)):
                px = x + j * (w + GUTTER)
                picture(page, px, y + max(tall) - h, w, k, p)
                text = f'{count}x {name}' if count > 1 else name
                below = max(below, words(page, px + w / 2, y + max(tall) + 2.5, w, text, NAME, anchor='middle'))
            y += max(tall) + below + 2.5 + ROW
        return y - start - ROW

    return Block(draw)


def arrange(blocks, paper, sheet=False):
    """Puts blocks on pages. On one sheet the pictures shrink until all fits, a booklet goes on to a new page."""
    width, height, _ = PAPER[paper]
    inner, room = width - 2 * MARGIN, height - 2 * MARGIN

    def tall(some, k):
        return sum(b.draw(NOWHERE, 0, 0, inner, k) for b in some) + ROW * (len(some) - 1)

    def scale(some, low=0.3, high=1.2):
        """The largest scale at which the blocks fit on a page."""
        if tall(some, low) > room:
            raise Mistake('this does not fit on one page: use larger paper, or a booklet with "sheet: false"')
        if tall(some, high) <= room:
            return high
        for _ in range(10):
            k = (low + high) / 2
            low, high = (k, high) if tall(some, k) <= room else (low, k)
        return low

    groups, page = [], []
    for b in blocks:
        if page and not sheet and (b.alone or page[-1].alone or tall([*page, b], 0.9) > room):
            last = [page.pop()] if page[-1].leads and len(page) > 1 else []
            groups.append(page)
            page = last
        page.append(b)
    groups.append(page)

    out = []
    for number, some in enumerate(groups, 1):
        k, p, y = scale(some), Page(width, height), MARGIN
        loose = max(sum(not b.leads for b in some[:-1]), 1)
        gap = min((room - tall(some, k)) / loose, 22)
        for b in some:  # a heading stays close to what it leads
            y += b.draw(p, MARGIN, y, inner, k) + ROW + (0 if b.leads else gap)
        if len(groups) > 1 and not some[0].alone:
            p.text(width / 2, height - 6, str(number), 4, anchor='middle')
        out.append(p)
    return out
