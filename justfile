export NIX_CONFIG := "extra-experimental-features = nix-command flakes"

fmt:
    treefmt || nix fmt

# Python's bytecode caches under src/ and build/
clean:
    find src build \( -name __pycache__ -o -name '*.pyc' \) -prune -exec rm -rf {} +
