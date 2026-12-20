export NIX_CONFIG := "extra-experimental-features = nix-command flakes"

fmt:
    treefmt || nix fmt

# What a change must pass: formatted, linted, typed, tested. Every step runs, and it fails if any did.
check:
    #!/usr/bin/env bash
    failed=0
    uv run ruff format --check . || failed=1
    uv run ruff check . || failed=1
    uv run zuban mypy || failed=1
    uv run pytest -q || failed=1
    exit $failed

# Python's bytecode caches under src/ and build/
clean:
    find src build \( -name __pycache__ -o -name '*.pyc' \) -prune -exec rm -rf {} +
