# The bundle's Python: python-build-standalone's relocatable CPython (install_only_stripped, a python/ tree) for
# macOS arm64. The version is what pyproject.toml's requires-python allows.
{ fetchurl }:
fetchurl {
  url = "https://github.com/astral-sh/python-build-standalone/releases/download/20261215/cpython-3.13.18+20261215-aarch64-apple-darwin-install_only_stripped.tar.gz";
  sha256 = "d48c41b0e03bb060c3a87e18b00e4b1947671fb0286fa6c9066e1637f40c82c8";
}
