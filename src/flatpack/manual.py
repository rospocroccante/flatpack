"""A manual file: what it may say, and the pages it becomes."""

import difflib
import re
from pathlib import Path

import yaml

from . import ink, layout, library, render
from .library import Mistake
from .scene import numbers, split

PICTURE = {'show', 'link', 'view', 'wide', 'names', 'arrows', 'sizes', 'screens', 'rings', 'zooms'}
STEP = {'do', 'remember', 'run', 'wait', 'ok', 'warn', 'right', 'wrong', *PICTURE}
MANUAL = {'title', 'subtitle', 'language', 'paper', 'sheet', 'objects', 'cover', 'need', 'steps'}
KINDS = {
    **dict.fromkeys(('need', 'steps', 'show', 'link', 'arrows', 'sizes', 'rings', 'zooms'), (list, 'be a list')),
    **dict.fromkeys(('objects', 'points', 'names', 'screens'), (dict, 'have a name and a value on each line')),
}
LISTS = {  # what the entries of these lists may and must say
    'arrows': ({'from', 'to', 'go'}, ('from',)),
    'sizes': ({'from', 'to', 'text'}, ('from', 'to', 'text')),
    'zooms': ({'at', 'size', 'view', 'text', 'rings'}, ('at',)),
}


class _Loader(yaml.SafeLoader):
    """YAML in which only `true` and `false` are yes and no, so that `on` and `off` can be settings."""


_BOOL = 'tag:yaml.org,2002:bool'
_Loader.yaml_implicit_resolvers = {
    first: [(tag, pattern) for tag, pattern in rules if tag != _BOOL]
    for first, rules in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
_Loader.add_implicit_resolver(_BOOL, re.compile(r'^(?:true|false)$'), list('tf'))


def _check(item, known, where, needed=()):
    if not isinstance(item, dict):
        raise Mistake(f'{where}: this should have settings, one per line: {item}')
    for key in item:
        if key not in known:
            near = difflib.get_close_matches(str(key), known, 1)
            hint = f'Did you mean "{near[0]}"?' if near else f'It can have: {", ".join(sorted(known))}'
            raise Mistake(f'{where}: "{key}" is not known here. {hint}')
        kind, said = KINDS.get(key, (object, ''))
        if item[key] is None:
            raise Mistake(f'{where}: "{key}" is empty')
        if not isinstance(item[key], kind):
            raise Mistake(f'{where}: "{key}" should {said}. This is not: {item[key]}')
    for key in needed:
        if key not in item:
            raise Mistake(f'{where}: "{key}" is missing')


def _picture(item, where):
    """The part of a step that says what to draw."""
    for name, (known, needed) in LISTS.items():
        for entry in item.get(name, []):
            _check(entry, known, f'{where}, {name}', needed)
    return {k: v for k, v in item.items() if k in PICTURE}


def load(file):
    try:
        m = yaml.load(Path(file).read_text(encoding='utf-8'), _Loader)  # a SafeLoader: it builds plain values only
    except OSError as e:
        raise Mistake(f'cannot read {file}: {e.strerror}') from None
    except (UnicodeDecodeError, yaml.YAMLError) as e:
        raise Mistake(f'{file} is not valid YAML: {e}') from None
    _check(m, MANUAL, 'the manual', ('title', 'steps'))
    return m


def _objects(m, folder):
    """The 3D files that a manual brings along as objects."""
    out = {}
    for name, entry in m.get('objects', {}).items():
        where = f'"objects", {name}'
        entry = {'file': entry} if isinstance(entry, str) else entry
        _check(entry, {'file', 'up', 'points'}, where, ('file',))
        file = (Path(folder) / Path(str(entry['file'])).expanduser()).resolve()
        if not file.exists():
            raise Mistake(f'{where}: there is no file {file}')
        points = {k: numbers(p, f'{where}, "{k}"', 3).tolist() for k, p in entry.get('points', {}).items()}
        up = str(entry.get('up', 'z'))
        out[name] = {'file': str(file), 'up': up, 'points': points, 'changed': library.changed(file)}
    return out


def pages(m, paper=None, folder='.'):
    """The pages of a manual, from what its file says. The folder is where its 3D files are looked for."""
    paper = str(paper or m.get('paper', 'A4'))
    if paper not in layout.PAPER:
        raise Mistake(f'the manual: there is no paper called "{paper}". There are: {", ".join(layout.PAPER)}')
    columns, sheet = layout.PAPER[paper][2], bool(m.get('sheet'))
    jobs, sections, items, number = {}, [(None, [])], [], 0

    if 'cover' in m:
        _check(m['cover'], PICTURE, 'the cover')
        jobs['cover'] = 'the cover', _picture({'wide': True, **m['cover']}, 'the cover'), 84, 100
    for i, item in enumerate(m.get('need', [])):
        name, settings = split(
            item
            if not isinstance(item, dict)
            else {k: v if isinstance(v, dict) else {'text': v} for k, v in item.items()}
        )
        text = str(settings.pop('text', name))
        count = int(numbers(settings.pop('count', 1), f'"need", {name}: "count"', positive=True))
        scale = numbers(settings.pop('scale', 1), f'"need", {name}: "scale"', positive=True)
        if 44 * scale > layout.PAPER[paper][0]:
            raise Mistake(f'"need", {name}: a "scale" of {scale:g} is wider than the page. The usual size is 1')
        spec = {'show': [{name: settings}], 'view': settings.pop('view', 'front'), 'wide': False}
        jobs['need', i] = f'"need", {name}', spec, 44 * scale, 34 * scale
        items.append((i, count, text))
    for i, item in enumerate(m['steps']):
        if isinstance(item, dict) and set(item) == {'section'}:
            sections.append((str(item['section']), []))
            continue
        remember = isinstance(item, dict) and 'remember' in item
        number += not remember
        where = f'"remember" after step {number}' if remember else f'step {number}'
        _check(item, STEP, where)
        if 'show' in item:
            jobs['step', i] = where, _picture(item, where), 84, 70
        for side in ('right', 'wrong'):
            if side in item:
                _check(item[side], {*PICTURE, 'say'}, f'{where}, {side}', ('show', 'say'))
                jobs[side, i] = f'{where}, {side}', {'wide': False, **_picture(item[side], where)}, 84, 62
        sections[-1][1].append((i, 0 if remember else number, item))

    own = _objects(m, folder)
    for _, spec, _, _ in jobs.values():
        spec |= {'objects': own} if own else {}
    drawn = render.pictures(jobs)

    def made(part):
        """The steps of a section with the pictures drawn so far."""
        for i, n, item in part:
            pair = {side: (drawn[side, i], str(item[side]['say'])) for side in ('right', 'wrong') if side in item}
            notes = {
                k: tuple(map(str, v if isinstance(v := item[k], list) else [v]))
                for k in ('wait', 'ok', 'warn')
                if k in item
            }
            yield layout.Step(
                n,
                i,
                str(item.get('do', item.get('remember', ''))),
                str(item.get('run', '')),
                picture=drawn.get(('step', i)),
                frame='remember' in item,
                **notes,
                **pair,
            )

    alone = [line[0] for _, part in sections for line in layout.lines(made(part), columns) if len(line) == 1]
    alone = [s.name for s in alone if s.picture and 'wide' not in jobs['step', s.name][1] and not s.wide]
    if alone:  # a step that has the line for itself gets a larger picture
        for i in alone:
            where, spec, column, tall = jobs['step', i]
            jobs['step', i] = where, {**spec, 'wide': True}, column, tall
        drawn = render.pictures(jobs)

    blocks = []
    if sheet or 'cover' in m:
        front = str(m['title']), str(m.get('subtitle', '')), drawn.get('cover')
        room = layout.PAPER[paper][1] - 2 * layout.MARGIN
        blocks.append(layout.banner(*front) if sheet else layout.cover(*front, room))
    if items:
        blocks.append(layout.need([(drawn['need', i], count, text) for i, count, text in items], columns))
    for title, part in sections:
        blocks += [layout.heading(title)] if title else []
        blocks += [layout.row(line, columns) for line in layout.lines(made(part), columns)]
    return layout.arrange(blocks, paper, sheet)


def build(file, out=None, paper=None):
    """Makes the PDF of a manual file and returns its path."""
    m = load(file)
    out = Path(out or Path(file).with_suffix('.pdf'))
    ink.write(pages(m, paper, Path(file).parent), out, str(m['title']), str(m.get('language', 'en')))
    library.forget()
    return out
