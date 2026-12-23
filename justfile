export NIX_CONFIG := "extra-experimental-features = nix-command flakes"

# This checkout's own recipes, untracked: where its machines are
import? 'local.just'

fmt:
    treefmt || nix fmt

# What a change must pass: formatted, linted, typed, tested. Every step runs, and it fails if any did.
check:
    #!/usr/bin/env bash
    failed=0
    uv run ruff format --check . || failed=1
    uv run ruff check . || failed=1
    uv run zuban check || failed=1
    uv run pytest -q -n 8 --dist worksteal || failed=1
    exit $failed

# The tests that start exo-lm on a real model (tests/server.py). EXO_LM_TEST_MODELS names it, or several with commas between.
test-server *args:
    uv run pytest -m server -v {{ args }}

# Python's bytecode caches under src/ and build/
clean:
    find src build \( -name __pycache__ -o -name '*.pyc' \) -prune -exec rm -rf {} +
