"""A page of line art in millimetres: lines, arrows, signs, people and text. Chrome prints it to PDF."""

import functools
import html
import math
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .library import Mistake

INK, GREY = '#111', '#dcdcdc'
FONT = "'Helvetica Neue', Helvetica, Arial, sans-serif"
PIPES = '|', '||', '&&'
MONO = "Menlo, 'Courier New', monospace"
# The space between a number and its unit, where a line never ends.
UNIT = re.compile(r'(?<=\d) (?=(?:[munpk]?[mgsVAWN]|cm|kg|km|Nm|mAh|min|h|°C?|%|[kMGT]B)(?!\w))')

# Joints of the figure, in hundredths of its height, y upwards from the ground.
ARMS = {
    'stand': ([(11, 62), (17, 51), (16, 39)], [(-11, 62), (-17, 51), (-16, 39)]),
    'point': ([(11, 62), (24, 60), (38, 62)], [(-11, 62), (-17, 51), (-16, 39)]),
    'up': ([(11, 63), (21, 74), (23, 91)], [(-11, 63), (-21, 74), (-23, 91)]),
    'hold': ([(11, 61), (19, 49), (8, 46)], [(-11, 61), (-19, 49), (-8, 46)]),
    'think': ([(11, 61), (23, 64), (12, 77)], [(-11, 62), (-17, 51), (-16, 39)]),
    'stop': ([(11, 61), (24, 60), (27, 76)], [(-11, 62), (-17, 51), (-16, 39)]),
    'reach': ([(11, 60), (23, 54), (36, 58)], [(-9, 60), (3, 48), (22, 51)]),
    'phone': ([(11, 61), (24, 65), (13.5, 79)], [(-11, 62), (-17, 51), (-16, 39)]),
}
# Its mouth: how high the ends and the middle are, and half the width.
FACES = {'smile': (74.6, 71.8, 4.2), 'flat': (73.6, 73.6, 3.6), 'sad': (72.4, 75.4, 4)}
ITEMS = 'pendant', 'laptop'


def trim(pts, length):
    """Shortens a polyline at its end."""
    pts = [np.array(p, float) for p in pts]
    while len(pts) > 2 and np.hypot(*(pts[-1] - pts[-2])) < length:
        length -= np.hypot(*(pts[-1] - pts[-2]))
        pts.pop()
    d = pts[-1] - pts[-2]
    pts[-1] = pts[-1] - d / (np.hypot(*d) or 1) * length
    return pts


class Page:
    def __init__(self, width, height):
        self.width, self.height, self.out = width, height, []

    def drawing(self, d, x, y, k=1.0, clip=None):
        """Puts a drawing with its top left corner at x, y. `clip` is the width, height and corner of a window."""
        window = ''
        if clip:
            name = f'clip{id(self)}-{len(self.out)}'
            w, h, r = clip
            self.out.append(
                f'<clipPath id="{name}"><rect x="{x:.2f}" y="{y:.2f}" width="{w}" height="{h}" rx="{r}"/></clipPath>'
            )
            window = f' clip-path="url(#{name})"'
        self.out.append(
            f'<g{window}><g transform="translate({x:.2f} {y:.2f}) scale({k:.4f})" stroke-linecap="round" '
            f'stroke-linejoin="round">{d.markup}</g></g>'
        )

    def face(self, matrix, w, h, content):
        """Writes on a flat face of an object. `qr` draws a code, a line that starts with `$ ` is a command."""
        inside = Page(w, h)
        if content == 'qr':
            inside.code(w / 2, h / 2, 0.8 * min(w, h))
        else:
            mono = content.startswith('$ ')
            lines = content.removeprefix('$ ').split('\n')
            widest = max(0.602 * len(s) if mono else text_width(s, 1, True) for s in lines)
            size = min(h / (1.3 * len(lines) + 0.5), 0.88 * w / max(widest, 0.1))
            y = h / 2 - (len(lines) - 1) * 0.65 * size + 0.36 * size
            inside.text(w / 2, y, '\n'.join(lines), size, bold=not mono, anchor='middle', lh=1.3, mono=mono)
        m = ' '.join(f'{v:.4f}' for v in matrix)
        self.out.append(f'<g transform="matrix({m})">{"".join(inside.out)}</g>')

    def code(self, x, y, size, n=21):
        """A pattern that looks like a QR code and says nothing."""
        s, x, y = size / n, x - size / 2, y - size / 2
        on = np.random.default_rng(7).random((n, n)) < 0.5
        for r, c in ((0, 0), (0, n - 7), (n - 7, 0)):
            on[max(r - 1, 0) : r + 8, max(c - 1, 0) : c + 8] = False
            on[r : r + 7, c : c + 7] = True
            on[r + 1 : r + 6, c + 1 : c + 6] = False
            on[r + 2 : r + 5, c + 2 : c + 5] = True
        d = ''.join(f'M{x + c * s:.3f} {y + r * s:.3f}h{s:.3f}v{s:.3f}h{-s:.3f}z' for r, c in np.argwhere(on))
        self.out.append(f'<path d="{d}" fill="{INK}" stroke="{INK}" stroke-width="{s / 20:.3f}"/>')

    def wait(self, x, y, s):
        """Clock, s wide."""
        self.clock(x + s / 2, y + s / 2, s / 2, 12, 10)

    def warning(self, x, y, s):
        """Triangle with an exclamation mark, s wide."""
        self.line([(x + s / 2, y + 0.4), (x + s - 0.4, y + 0.88 * s), (x + 0.4, y + 0.88 * s)], 0.09 * s, close=True)
        self.line([(x + s / 2, y + 0.33 * s), (x + s / 2, y + 0.58 * s)], 0.1 * s)
        self.circle(x + s / 2, y + 0.73 * s, 0.06 * s, INK, 0)

    def line(self, pts, w=0.5, color=INK, fill='none', dash=None, close=False, cap='round'):
        d = 'M' + 'L'.join(f'{a:.2f} {b:.2f}' for a, b in pts) + ('Z' if close else '')
        extra = f' stroke-dasharray="{dash}"' if dash else ''
        self.out.append(
            f'<path d="{d}" fill="{fill}" stroke="{color}" stroke-width="{w}" stroke-linejoin="round" '
            f'stroke-linecap="{cap}"{extra}/>'
        )

    def rect(self, x, y, w, h, r=0, fill='none', stroke=0.5, color=INK, dash=None):
        extra = f' stroke-dasharray="{dash}"' if dash else ''
        self.out.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="{r}" fill="{fill}" '
            f'stroke="{color}" stroke-width="{stroke}"{extra}/>'
        )

    def circle(self, x, y, r, fill='none', stroke=0.5, color=INK):
        self.out.append(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{fill}" stroke="{color}" stroke-width="{stroke}"/>'
        )

    def arrow(self, p, q, w=2.4):
        """Solid straight arrow with a white edge."""
        p, q = np.array(p, float), np.array(q, float)
        size = np.hypot(*(q - p))
        u = (q - p) / size
        n, neck = np.array([-u[1], u[0]]), q - u * min(w * 2.2, size * 0.62)
        pts = [
            p + n * w / 2,
            neck + n * w / 2,
            neck + n * w * 1.3,
            q,
            neck - n * w * 1.3,
            neck - n * w / 2,
            p - n * w / 2,
        ]
        self.line(pts, 1.5, '#fff', '#fff', close=True)
        self.line(pts, 0.2, INK, INK, close=True)

    def curve(self, pts, w=0.9, start=False, end=True, dash=None, halo=True, color=INK):
        """Polyline with solid heads."""
        size, body = w * 4.4, [np.array(p, float) for p in pts]
        heads = []
        for on, flip in ((end, False), (start, True)):
            if not on:
                continue
            seq = body[::-1] if flip else body
            cut = trim(seq, size * 0.85)
            tip, u = np.array(seq[-1]), np.array(seq[-1]) - np.array(cut[-1])
            u = u / (np.hypot(*u) or 1)
            n = np.array([-u[1], u[0]])
            heads.append([tip, tip - u * size + n * size * 0.46, tip - u * size - n * size * 0.46])
            body = cut[::-1] if flip else cut
        if halo:
            self.line(body, w + 1.3, '#fff')
            for h in heads:
                self.line(h, 1.3, '#fff', '#fff', close=True)
        self.line(body, w, color, dash=dash)
        for h in heads:
            self.line(h, 0.1, color, color, close=True)

    def text(self, x, y, s, size=4.2, bold=False, anchor='start', color=INK, lh=1.36, mono=False, halo=False):
        spans = ''.join(
            f'<tspan x="{x:.2f}" y="{y + i * size * lh:.2f}">{html.escape(t) or " "}</tspan>'
            for i, t in enumerate(s.split('\n'))
        )
        edge = ' stroke="#fff" stroke-width="1.6" stroke-linejoin="round" paint-order="stroke"' if halo else ''
        self.out.append(
            f'<text xml:space="preserve" font-family="{MONO if mono else FONT}" font-size="{size}" '
            f'font-weight="{700 if bold else 400}" text-anchor="{anchor}" fill="{color}"{edge}>{spans}</text>'
        )

    def lens(self, x, y, w, h, to=None, r=6):
        """Rounded box for a detail, with a pointer to the place it shows."""
        self.rect(x, y, w, h, r, '#fff', 0.55)
        if to is None:
            return
        cx, cy = x + w / 2, y + h / 2
        dx, dy = to[0] - cx, to[1] - cy
        if abs(dx) / w > abs(dy) / h:
            ex, a, b = (x + w if dx > 0 else x), (0, -3.2), (0, 3.2)
            ey = min(max(to[1], y + r + 4), y + h - r - 4)
        else:
            ey, a, b = (y + h if dy > 0 else y), (-3.2, 0), (3.2, 0)
            ex = min(max(to[0], x + r + 4), x + w - r - 4)
        p, q = (ex + a[0], ey + a[1]), (ex + b[0], ey + b[1])
        self.line([p, q], 0.9, '#fff', cap='butt')
        self.line([p, to, q], 0.55, fill='#fff')
        self.circle(*to, 0.9, INK, 0)

    def cross(self, x, y, w, h, t=2.6):
        for a, b in (((x, y), (x + w, y + h)), ((x + w, y), (x, y + h))):
            self.line([a, b], t + 1.6, '#fff', cap='butt')
        for a, b in (((x, y), (x + w, y + h)), ((x + w, y), (x, y + h))):
            self.line([a, b], t, cap='butt')

    def tick(self, x, y, s=8, t=2.2):
        self.line([(x, y + s * 0.5), (x + s * 0.36, y + s * 0.86), (x + s, y)], t, cap='butt')

    def clock(self, x, y, r, hour, minute=0):
        self.circle(x, y, r, '#fff', 0.7)
        for i in range(12):
            a = math.radians(i * 30)
            self.line(
                [
                    (x + r * 0.82 * math.sin(a), y - r * 0.82 * math.cos(a)),
                    (x + r * 0.92 * math.sin(a), y - r * 0.92 * math.cos(a)),
                ],
                0.35,
            )
        for a, length, w in ((hour * 30 + minute / 2, 0.48, 1), (minute * 6, 0.72, 0.7)):
            a = math.radians(a)
            self.line([(x, y), (x + r * length * math.sin(a), y - r * length * math.cos(a))], w)

    def person(self, x, y, h, pose='stand', flip=False, face='smile', vest=False, item=None, hat=False):
        """Figure standing at x, y, with a safety vest or a hard hat if asked. Returns a function from body to page."""
        s, f, t = h / 100, -1 if flip else 1, 0.5

        def at(p):
            return x + f * p[0] * s, y - p[1] * s

        def limbs(items):
            for pts, w, _ in items:
                self.line([at(p) for p in pts], w * s + 2 * t)
            for pts, w, c in items:
                self.line([at(p) for p in pts], w * s, c)

        right, left = ARMS[pose]
        front = pose in ('hold', 'reach')
        arms = [([*right], 7, '#fff'), ([*left], 7, '#fff')]
        legs = [([(k * 6, 42), (k * 7, 21), (k * 8, 4)], 9.5, '#fff') for k in (-1, 1)]
        limbs([([(k * 8, 3.4), (k * 13, 3.4)], 6, INK) for k in (-1, 1)])
        limbs(legs)
        if not front:
            limbs(arms if pose not in ('think', 'phone') else arms[1:])
        limbs([([(0, 62), (0, 44)], 25, GREY if vest else '#fff')])
        if vest:
            self.line([at((-12, 50)), at((12, 50))], 2.6 * s, '#fff', cap='butt')
        self.circle(*at((0, 80)), 11.5 * s, '#fff', t)
        for k in (-1, 1):
            self.circle(*at((k * 4, 79)), 1.25 * s, INK, 0)
        ends, middle, half = FACES[face]
        (ax, ay), (bx, by), (cx, cy) = at((-half, ends)), at((0, middle)), at((half, ends))
        self.out.append(
            f'<path d="M{ax:.2f} {ay:.2f}Q{bx:.2f} {by:.2f} {cx:.2f} {cy:.2f}" fill="none" stroke="{INK}" '
            f'stroke-width="{t}" stroke-linecap="round"/>'
        )
        if hat:
            l, r, top = at((-12, 84)), at((12, 84)), 12 * s
            self.out.append(
                f'<path d="M{l[0]:.2f} {l[1]:.2f}A{top:.2f} {top * 1.05:.2f} 0 0 {int(f > 0)} {r[0]:.2f} '
                f'{r[1]:.2f}Z" fill="#fff" stroke="{INK}" stroke-width="{t}"/>'
            )
            limbs([([(-13.5, 84.5), (13.5, 84.5)], 2.2, '#fff')])
            self.line([at((-3, 96)), at((-3, 87))], t * 0.8)
            self.line([at((3, 96)), at((3, 87))], t * 0.8)
        if item == 'pendant':
            q = at((-9 * f, 53))
            self.rect(q[0], q[1], 18 * s, 13 * s, 2 * s, '#fff', t)
            self.rect(q[0] + 4 * s, q[1] + 2.4 * s, 10 * s, 8 * s, 0.5 * s, GREY, t * 0.6)
        if item == 'laptop':
            q = at((-10 * f, 60))
            self.rect(q[0], q[1], 20 * s, 14 * s, 1.2 * s, '#fff', t)
            self.line([(q[0] - 3 * s, q[1] + 15 * s), (q[0] + 23 * s, q[1] + 15 * s)], 2.2 * s)
        if front:
            limbs(arms)
        if pose in ('think', 'phone'):
            limbs(arms[:1])
        if pose == 'phone':
            self.line([at((12, 73)), at((12, 84))], 3.6 * s)
        return at

    def svg(self):
        size = f'viewBox="0 0 {self.width} {self.height}"'
        return f'<svg xmlns="http://www.w3.org/2000/svg" {size}>{"".join(self.out)}</svg>'


def _font(bold):
    """The font that Chrome will take from FONT: Helvetica Neue on a Mac, what stands in for Arial on Linux."""
    from fontTools.ttLib import TTCollection, TTFont, TTLibError

    mac, wanted = Path('/System/Library/Fonts/HelveticaNeue.ttc'), 'Helvetica Neue Bold' if bold else 'Helvetica Neue'
    if mac.exists():
        return next((f for f in TTCollection(str(mac), lazy=True).fonts if f['name'].getDebugName(4) == wanted), None)
    if not shutil.which('fc-match'):
        return None
    ask = ['fc-match', '--format=%{file}', 'Arial:bold' if bold else 'Arial']
    try:
        return TTFont(subprocess.run(ask, capture_output=True, text=True).stdout, fontNumber=0, lazy=True)
    except (OSError, TTLibError):  # no fonts at all, or one in an old format
        return None


@functools.cache
def _advances(bold):
    """Width of each character in ems. Empty when the font is not known."""
    font = _font(bold)
    if font is None:
        return {}
    advance, em = font['hmtx'].metrics, font['head'].unitsPerEm
    return {code: advance[glyph][0] / em for code, glyph in font.getBestCmap().items()}


def text_width(text, size, bold=False):
    known = _advances(bold)
    return size * sum(known.get(ord(c), 0.56) for c in text)


def wrap(text, size, width, bold=False):
    """The lines of a text that fit the width. A line break in the text stays."""
    out = []
    for paragraph in str(text).strip().split('\n'):
        line = ''
        for word in UNIT.sub('\xa0', ' '.join(paragraph.split())).split(' '):
            longer = f'{line} {word}' if line else word
            if line and text_width(longer, size, bold) > width:
                out.append(line)
                line = word
            else:
                line = longer
        out.append(line)
    return out


def wrap_code(text, columns):
    """The lines of a command. A long one goes on below, after a pipe or a backslash and never inside quotes."""
    out = []
    for line in str(text).strip().splitlines():
        if len(line) <= columns:
            out.append(line)
            continue
        first = line[: len(line) - len(line.lstrip())]
        words = re.findall(r"""(?:[^\s'"]|'[^']*'|"[^"]*"|['"])+""", line)
        row, indent = [], first
        for i, word in enumerate(words):
            room = columns if i == len(words) - 1 or word in PIPES else columns - 2
            while row and len(indent + ' '.join([*row, word])) > room:
                pipes = [k for k, w in enumerate(row, 1) if w in PIPES]
                cut = pipes[-1] if pipes else len(row)
                out.append(indent + ' '.join(row[:cut]) + ('' if pipes else ' \\'))
                row, indent = row[cut:], first + '  '
            row.append(word)
        out.append(indent + ' '.join(row))
    return out


def _chrome():
    mac = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
    for name in (os.environ.get('CHROME'), mac, 'google-chrome', 'chromium', 'chrome'):
        if name and (found := shutil.which(name)):
            return found
    raise Mistake('Chrome prints the PDF, and it is not on this computer. Set CHROME to its path.')


def write(pages, file, title, language='en'):
    """Prints the pages to a PDF."""
    w, h = pages[0].width, pages[0].height
    style = (
        f'@page{{size:{w}mm {h}mm;margin:0}}html,body{{margin:0;padding:0}}'
        f'svg{{display:block;width:{w}mm;height:{h - 0.1}mm;break-after:page}}svg:last-child{{break-after:auto}}'
    )
    body = ''.join(p.svg() for p in pages)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        page, printed = Path(folder) / 'manual.html', Path(folder) / 'manual.pdf'
        page.write_text(
            f'<!doctype html><html lang="{html.escape(language)}"><meta charset="utf-8"><style>{style}</style>'
            f'<title>{html.escape(title)}</title>{body}</html>',
            encoding='utf-8',
        )
        options = ['--headless', '--disable-gpu', '--no-pdf-header-footer', f'--user-data-dir={folder}/chrome']
        command = [_chrome(), *options, f'--print-to-pdf={printed}', page.as_uri()]
        try:
            run = subprocess.run(command, capture_output=True, text=True, errors='replace', timeout=90)
            failed, said = run.returncode or not printed.exists(), run.stderr.strip()
        except subprocess.TimeoutExpired:
            failed, said = True, 'nothing for 90 seconds'
        if failed:
            raise Mistake(f'Chrome did not print the PDF. It said: {said}')
        try:
            shutil.copyfile(printed, file)
        except OSError as e:
            raise Mistake(f'cannot write {file}: {e.strerror}') from None
