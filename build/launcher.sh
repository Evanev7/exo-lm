#!/bin/sh
# @command@, from the bundle this file is in (bin/ beside python/), through any symlink to it. No user site-packages.
export PYTHONNOUSERSITE=1
root=$(cd -- "$(dirname "$(readlink -f "$0")")/.." && pwd -P)
exec "$root/python/bin/python3" -m @module@ "$@"
