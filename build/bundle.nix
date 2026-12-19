# A relocatable exo-lm for macOS arm64, as one .tar.gz of the folder `name`: python-build-standalone's CPython
# (python/) with uv.lock's environment in its site-packages (the third-party wheels at the lock's versions, and this
# tree's and mlx-lm's wheels), and an sh launcher in bin/. Nothing runs the target Python: uv installs for
# aarch64-apple-darwin from wheels alone, so any system builds it. The folder is built in the sandbox and only the
# tarball is kept.
{ lib
, stdenvNoCC
, uv
, python313
, python-standalone
, lock-wheels
, wheels
, project
, name
, rev
,
}:
stdenvNoCC.mkDerivation {
  name = "${name}-${rev}";
  # pyproject.toml and uv.lock, for `uv export`.
  src = project;

  nativeBuildInputs = [ uv ];

  buildPhase = ''
    runHook preBuild
    # Everything is made in a folder of a name nothing else holds, and that is the path the check below looks for.
    # The build directory itself will not do: in Nix's Linux sandbox it is /build, which third-party files hold by
    # chance (CPython's own library, say).
    work=$NIX_BUILD_TOP/exo-lm-bundle-build
    cp -r . "$work"
    cd "$work"
    mkdir tmp
    export HOME=$work TMPDIR=$work/tmp UV_CACHE_DIR=$work/uv-cache UV_NO_CONFIG=1 UV_PYTHON_DOWNLOADS=never UV_OFFLINE=1

    # The lock's environment as constraints: every third-party package at its locked version, with its markers.
    # This tree and mlx-lm (a git source in the lock) are the wheels built beside this, not the lock's sources.
    uv export --frozen --format requirements.txt --no-hashes --no-header --no-annotate --no-dev --no-default-groups \
      --no-emit-project --no-emit-package mlx-lm --output-file constraints.txt

    mkdir -p bundle/${name}
    tar -xzf ${python-standalone} -C bundle/${name}
    site=bundle/${name}/python/lib/python3.13/site-packages

    # For macOS 15 on arm64, resolved from the two folders alone and held to the lock's versions: a requirement the
    # lock does not satisfy fails here. ${python313.interpreter} is only asked about itself; the target's tags and
    # markers are the flags'.
    MACOSX_DEPLOYMENT_TARGET=15.0 uv pip install --offline --no-index --no-compile \
      --find-links ${lock-wheels} ${lib.concatMapStringsSep " " (wheel: "--find-links ${wheel}") wheels} \
      --python ${python313.interpreter} --python-platform aarch64-apple-darwin --python-version 3.13 \
      --target "$site" --constraints constraints.txt exo

    # No bytecode in the tarball (it would add about a quarter to every download): the launcher compiles the
    # bundle's Python once, at the first command after an unpack, with this script (launcher.sh).
    cp ${./compile-bytecode.py} bundle/${name}/python/compile-bytecode.py

    # Console scripts name the build's Python; bin/ holds the bundle's own launcher instead.
    rm -rf "$site/bin"
    mkdir bundle/${name}/bin
    substitute ${./launcher.sh} bundle/${name}/bin/exo-lm --subst-var-by command exo-lm --subst-var-by module exo.cli
    chmod +x bundle/${name}/bin/exo-lm

    if grep -rlF "$work/" bundle; then
      echo "the bundle names this build's directory (above): it would name it wherever it is unpacked"
      exit 1
    fi
    if grep -rlF "$NIX_STORE/" bundle; then
      echo "the bundle names the Nix store (above): it would not run outside Nix"
      exit 1
    fi
    runHook postBuild
  '';

  installPhase = ''
    runHook preInstall
    mkdir $out
    tar --sort=name --format=gnu --owner=0 --group=0 --numeric-owner --mtime=@1 --mode=u+w -C bundle -cf - ${name} |
      gzip -9n > $out/${name}-${rev}.tar.gz
    runHook postInstall
  '';

  allowedReferences = [ ];
}
