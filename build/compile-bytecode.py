"""Compile an unpacked bundle's Python to bytecode once, in place: python3 -B -I compile-bytecode.py BUNDLE.

The bundle's tarball carries no bytecode (it would add about a quarter to every download), and bin/'s launchers run
this at the first command after an unpack. Each module of BUNDLE/python/lib/python3.13 gets a hash-checked .pyc (valid
wherever the folder is moved, as long as the source beside it is unchanged) that names its source relative to BUNDLE.
The files are split into a fixed number of slices by their sorted order, and each slice is compiled in order by a
process of its own, so the bytes do not depend on which process took which file: compileall's -j hands files to
whichever worker is free, and a .pyc's bytes follow what its process compiled before. The launcher runs this under -B,
so the modules the compiling processes import are compiled here like any other, not written by import.
"""

import multiprocessing
import os
import py_compile
import sys

SLICES = 16


def compile_slice(bundle, files):
    for path in files:
        py_compile.compile(
            path,
            dfile=os.path.relpath(path, bundle),
            quiet=2,
            invalidation_mode=py_compile.PycInvalidationMode.CHECKED_HASH,
        )


def main(bundle):
    library = os.path.join(bundle, "python", "lib", "python3.13")
    files = sorted(
        os.path.join(folder, name)
        for folder, _, names in os.walk(library)
        for name in names
        if name.endswith(".py")
    )
    workers = [
        multiprocessing.get_context("spawn").Process(
            target=compile_slice, args=(bundle, files[k::SLICES])
        )
        for k in range(SLICES)
    ]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()


if __name__ == "__main__":
    main(os.path.realpath(sys.argv[1]))
