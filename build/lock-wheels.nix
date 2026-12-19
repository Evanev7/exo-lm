# The third-party wheels uv.lock holds that a macOS arm64 CPython 3.13 can install, each fetched by the lock's URL
# and sha256, in one folder (a find-links folder for bundle.nix). Every candidate of every package is fetched: which
# one installs is uv's choice from the constraints bundle.nix exports, not this file's.
{ lib
, fetchurl
, linkFarm
,
}:
lock:
let
  # A wheel file name's last three fields are its tags, each possibly a '.'-joined set (PEP 425).
  installable =
    filename:
    let
      fields = lib.splitString "-" (lib.removeSuffix ".whl" filename);
      tags = n: lib.splitString "." (builtins.elemAt fields (builtins.length fields - n));
      pythons = tags 3;
      abis = tags 2;
      platforms = tags 1;
      # py3N runs on any Python 3.M with M >= N, and cp3N with abi3 on any CPython 3.M with M >= N.
      upTo313 =
        pattern: tag:
        let
          minor = builtins.match pattern tag;
        in
        minor != null && lib.toInt (builtins.head minor) <= 13;
    in
    lib.any
      (
        tag:
        lib.elem tag [
          "py3"
          "cp313"
        ]
        || upTo313 "py3([0-9]+)" tag
        || (lib.elem "abi3" abis && upTo313 "cp3([0-9]+)" tag)
      )
      pythons
    && lib.any
      (
        abi:
        lib.elem abi [
          "none"
          "abi3"
          "cp313"
        ]
      )
      abis
    && lib.any
      (
        platform:
        platform == "any" || builtins.match "macosx_[0-9]+_[0-9]+_(arm64|universal2)" platform != null
      )
      platforms;

  # Registry packages only: the editable and git sources (this tree, mlx-lm) are wheels flake.nix builds.
  wheels = lib.concatMap
    (
      package:
      lib.optionals (package.source ? registry) (
        map
          (wheel: {
            name = builtins.replaceStrings [ "%2B" ] [ "+" ] (baseNameOf wheel.url);
            inherit (wheel) url;
            sha256 = lib.removePrefix "sha256:" wheel.hash;
          })
          (package.wheels or [ ])
      )
    )
    lock.package;
in
linkFarm "uv-lock-wheels" (
  map
    (wheel: {
      inherit (wheel) name;
      path = fetchurl wheel;
    })
    (builtins.filter (wheel: installable wheel.name) wheels)
)
