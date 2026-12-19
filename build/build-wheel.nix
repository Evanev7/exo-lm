# A pure-Python wheel built from a source tree with its own build backend, with no build isolation: Nix supplies
# the backend (`backend`, a function from the Python package set to the packages it needs). The wheel must not name
# the Nix store, or it would not install outside Nix.
{ stdenvNoCC
, python313
, unzip
,
}:
{ pname
, src
, backend
, env ? { }
,
}:
stdenvNoCC.mkDerivation {
  name = "${pname}-wheel";
  inherit src env;

  nativeBuildInputs = [
    (python313.withPackages (ps: [ ps.build ] ++ backend ps))
    unzip
  ];

  buildPhase = ''
    runHook preBuild
    python -m build --wheel --no-isolation --outdir dist .
    runHook postBuild
  '';

  doCheck = true;
  checkPhase = ''
    runHook preCheck
    unzip -q dist/*.whl -d unpacked
    if grep -rlF "$NIX_STORE/" unpacked; then
      echo "the wheel names the Nix store (above): it would not install outside Nix"
      exit 1
    fi
    runHook postCheck
  '';

  installPhase = ''
    runHook preInstall
    mkdir -p $out
    cp dist/*.whl $out/
    runHook postInstall
  '';

  allowedReferences = [ ];
}
