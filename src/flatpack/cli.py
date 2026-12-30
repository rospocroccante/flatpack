"""The `flatpack` command."""

import argparse
import sys
import time
from pathlib import Path

from . import ink, library, manual, unpack
from .layout import PAPER
from .library import Mistake


def objects(pdf, file=None, up='z'):
    """Lists the library, or a 3D file, with every place that a step can point at. Draws them when a PDF is wanted."""
    found, own = sorted(library.catalogue().items()), {}
    if file:
        if not file.exists():
            raise Mistake(f'there is no file {file}')
        thing = library.from_file(file.stem, str(file.resolve()), up, changed=library.changed(file.resolve()))
        found, own = [(file.stem, (None, thing.points, {}))], {file.stem: {'file': str(file.resolve()), 'up': up}}
    if pdf is None:
        for name, (_, points, faces) in found:
            print(
                f'{name}\n    places: {", ".join(points) or "none"}'
                + (f'\n    faces: {", ".join(faces)}' if faces else '')
            )
        return
    steps = [{'do': name, 'show': [name], 'names': {p: p for p in points}} for name, (_, points, _) in found]
    ink.write(manual.pages({'title': 'Objects', 'objects': own, 'steps': steps}), pdf, 'Objects')
    print(pdf)


def main():
    parser = argparse.ArgumentParser(prog='flatpack', description='Draws step-by-step manuals as PDF.')
    commands = parser.add_subparsers(dest='command', required=True)
    make = commands.add_parser('build', help='make the PDF of a manual file')
    make.add_argument('file', type=Path)
    make.add_argument('-o', '--out', type=Path, help='the PDF, by default beside the manual file')
    make.add_argument('--paper', choices=PAPER, help='instead of the paper the file asks for')
    take = commands.add_parser('assemble', help='make an assembly manual from a 3D file, without writing anything')
    take.add_argument('file', type=Path, help='.step, .stp, .3mf, or a folder with one .stl for each part')
    take.add_argument('-o', '--out', type=Path, help='the PDF, by default in this folder')
    take.add_argument('--title')
    take.add_argument('--up', choices=('x', 'y', 'z'), default='z', help='the axis of the file that points up')
    take.add_argument('--steps', type=int, default=16, help='at most this many')
    take.add_argument('--paper', choices=PAPER, default='A4')
    show = commands.add_parser('objects', help='list the objects a manual can show, and the places on them')
    show.add_argument('file', type=Path, nargs='?', help='a 3D file, to see its pieces instead of the library')
    show.add_argument('--up', choices=('x', 'y', 'z'), default='z', help='the axis of the file that points up')
    show.add_argument('--pdf', type=Path, help='draw them instead')
    args = parser.parse_args()
    start = time.time()
    try:
        if args.command == 'objects':
            objects(args.pdf, args.file, args.up)
        elif args.command == 'assemble':
            title, made = unpack.pages(args.file, args.title, args.up, args.steps, args.paper)
            out = args.out or Path(f'{args.file.stem}.pdf')
            ink.write(made, out, title)
            print(f'{out}  {time.time() - start:.0f} s')
        else:
            print(f'{manual.build(args.file, args.out, args.paper)}  {time.time() - start:.0f} s')
    except Mistake as e:
        print(f'flatpack: {e}', file=sys.stderr)
        return 1
    return 0
