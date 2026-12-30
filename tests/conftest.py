"""The tests keep their meshes and pictures in a folder of their own."""

import os
import tempfile

_folder = tempfile.TemporaryDirectory(prefix='flatpack-')
os.environ['FLATPACK_CACHE'] = _folder.name
