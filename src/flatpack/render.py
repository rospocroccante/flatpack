"""Draws the pictures of a manual side by side. One that has not changed comes from disk."""

import functools
import json
import multiprocessing
from concurrent.futures import Future, ProcessPoolExecutor

import numpy as np

from . import library, lineart, scene
from .library import HERE, Mistake


def _draw(spec, column, tall, key):
    from . import unpack  # it needs this module too

    make = scene.make if 'show' in spec else unpack.make
    return library.kept('picture', key, functools.partial(make, spec, column, tall))


def _warm():
    """Compiles the engine once, before the workers need it."""
    depth, ids = np.full((2, 2), -1e18), np.full((2, 2), -1, np.int64)
    lineart._fill(np.zeros((1, 9)), np.zeros(1, np.int64), depth, ids)


def _now(f, *args):
    """Like `submit`, in this process: for a single picture another one would only cost time."""
    done = Future()
    try:
        done.set_result(f(*args))
    except Exception as e:
        done.set_exception(e)
    return done


def pictures(jobs, workers=4):
    """From {name: (where in the manual, spec, column, tall)} to {name: picture}."""
    files = [
        HERE / 'scene.py',
        HERE / 'library.py',
        HERE / 'lineart.py',
        HERE / 'unpack.py',
        *sorted((HERE / 'things').glob('*.py')),
    ]
    engine = [f.read_text() for f in files]
    keys = {n: (json.dumps(spec, sort_keys=True), column, tall, engine) for n, (_, spec, column, tall) in jobs.items()}
    new = [n for n in jobs if not library.shelf('picture', keys[n]).exists()]
    if new:
        _warm()
    pool = ProcessPoolExecutor(min(workers, len(new)), multiprocessing.get_context('spawn')) if len(new) > 1 else None
    run = pool.submit if pool else _now
    try:
        for n, picture in [(n, run(_draw, *jobs[n][1:], keys[n])) for n in new]:
            try:
                picture.result()
            except Mistake as e:
                raise Mistake(f'{jobs[n][0]}: {e}') from None
    finally:
        if pool:
            pool.shutdown(cancel_futures=True)
    return {n: _draw(*jobs[n][1:], keys[n]) for n in jobs}
