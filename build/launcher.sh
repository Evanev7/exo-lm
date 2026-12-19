#!/bin/sh
# @command@, from the bundle this file is in (bin/ beside python/), through any symlink to it. No user site-packages.
# The tarball carries no bytecode: the first command run from an unpacked folder compiles the bundle's Python once
# (python/compile-bytecode.py). The marker is made first, so a folder this user cannot write is served as it is, and a
# command started meanwhile does not compile again.
export PYTHONNOUSERSITE=1
root=$(CDPATH= cd -- "$(dirname "$(readlink -f "$0")")/.." && pwd -P)
if [ ! -e "$root/python/.bytecode" ] && : >"$root/python/.bytecode" 2>/dev/null; then
	PYTHONHASHSEED=0 "$root/python/bin/python3" -B -I "$root/python/compile-bytecode.py" "$root" >/dev/null 2>&1
fi
exec "$root/python/bin/python3" -m @module@ "$@"
