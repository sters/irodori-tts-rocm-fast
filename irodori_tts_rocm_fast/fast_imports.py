"""Makes the imports of a new process fast. What importing works out is kept in one file in the venv:

- The compiled code of every module, so that thousands of .pyc files are not opened one by one.
  Like a .pyc, an entry counts only while the source has the same time and size.
- Which names each model of transformers exports, for which it reads the source of all of them.

Without the file everything is imported the usual way, and save() writes it. This changes how the
whole process imports, so only the command line uses it.
"""

import contextlib
import gc
import importlib.util
import inspect
import marshal
import os
import pickle
import sys
from importlib.machinery import SourceFileLoader

# As with .pyc files, other versions and -O have other code.
CACHE = os.path.join(
    sys.prefix, f"irodori-tts-rocm-fast-{importlib.util.MAGIC_NUMBER.hex()}-{sys.flags.optimize}.pickle"
)

cache = {}
changed = False
usual_get_code = SourceFileLoader.get_code
usual_exec_module = SourceFileLoader.exec_module
usual_getmodule = inspect.getmodule


def remembered(key, stamp, make):
    global changed
    entry = cache.get(key)
    if entry is None or entry[0] != stamp:
        entry = cache[key] = (stamp, marshal.dumps(make()))
        changed = True
    return marshal.loads(entry[1])


def get_code(loader, name):
    stats = loader.path_stats(loader.path)
    return remembered(loader.path, (stats["mtime"], stats["size"]), lambda: usual_get_code(loader, name))


def exec_module(loader, module):
    usual_exec_module(loader, module)
    if module.__name__ == "transformers.utils.import_utils" and hasattr(module, "create_import_structure_from_path"):
        scan = module.create_import_structure_from_path
        version = sys.modules["transformers"].__version__
        module.create_import_structure_from_path = lambda path: remembered(f"exports of {path}", version, lambda: scan(path))


# torch asks for the module of a frame at each operator it registers, and inspect resolves the paths
# of all loaded modules to find it.
def getmodule(thing, _filename=None):
    if inspect.isframe(thing) and (module := sys.modules.get(thing.f_globals.get("__name__"))):
        return module
    return usual_getmodule(thing, _filename)


def install():
    # Any failure to read it only means a slow start.
    with contextlib.suppress(Exception), open(CACHE, "rb") as file:
        cache.update(pickle.load(file))
    SourceFileLoader.get_code = get_code
    SourceFileLoader.exec_module = exec_module
    inspect.getmodule = getmodule


@contextlib.contextmanager
def without_gc():
    """For a block of imports: the collector would go again and again through the millions of objects they make."""
    gc.disable()
    try:
        yield
    finally:
        gc.freeze()
        gc.enable()


def save():
    if not changed:
        return
    # Two processes may write at once. A folder that cannot be written to only means slow starts.
    new = f"{CACHE}.{os.getpid()}"
    with contextlib.suppress(OSError):
        with open(new, "wb") as file:
            pickle.dump(cache, file, protocol=5)
        os.replace(new, CACHE)
