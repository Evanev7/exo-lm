# The third-party wheels uv.lock holds that exo-lm runs with and a macOS arm64 CPython 3.13 can install, each fetched
# by the lock's URL and sha256, in one folder (a find-links folder for bundle.nix). Every candidate of every such
# package is fetched: which one installs is uv's choice from the constraints bundle.nix exports, not this file's.
# What only a dependency group needs (the tests' torch, the linters) is not fetched: bundle.nix installs no group.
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

  # The names of the packages exo-lm runs with: this tree's dependencies, and theirs. A dependency's marker is not
  # read, so one for another platform is among them; it has no wheel that installs here.
  byName = lib.groupBy (package: package.name) lock.package;
  runsWith = map (item: item.key) (
    builtins.genericClosure {
      startSet = map (package: { key = package.name; }) (
        builtins.filter (package: package.source ? editable || package.source ? virtual) lock.package
      );
      operator =
        item:
        map (dependency: { key = dependency.name; }) (
          lib.concatMap (package: package.dependencies or [ ]) (byName.${item.key} or [ ])
        );
    }
  );

  # Registry packages only: the editable and git sources (this tree, mlx-lm) are wheels flake.nix builds.
  wheels = lib.concatMap
    (
      package:
      lib.optionals (package.source ? registry && lib.elem package.name runsWith) (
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
