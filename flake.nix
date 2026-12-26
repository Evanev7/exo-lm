{
  description = "The development environment for Exo";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

    treefmt-nix = {
      url = "github:numtide/treefmt-nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs = { self, nixpkgs, treefmt-nix }:
    let
      systems = [ "x86_64-linux" "aarch64-darwin" "aarch64-linux" ];
      forAllSystems = nixpkgs.lib.genAttrs systems;
      pkgsFor = system: nixpkgs.legacyPackages.${system};
      treefmtFor = system:
        treefmt-nix.lib.evalModule (pkgsFor system) {
          projectRootFile = "flake.nix";
          programs = {
            nixpkgs-fmt.enable = true;
            ruff-format.enable = true;
            shfmt.enable = true;
            taplo.enable = true;
          };
        };
    in
    {
      formatter = forAllSystems (system: (treefmtFor system).config.build.wrapper);

      # `nix build`: exo-lm as one relocatable tarball for macOS arm64 (build/bundle.nix). Any system builds it.
      packages = forAllSystems (system:
        let
          pkgs = pkgsFor system;
          inherit (pkgs) lib callPackage;
          buildWheel = callPackage ./build/build-wheel.nix { };

          lock = builtins.fromTOML (builtins.readFile ./uv.lock);
          # mlx-lm is a git source in the lock: its wheel is built from that revision, as that version.
          mlxLm = lib.findFirst (package: package.name == "mlx-lm") (throw "uv.lock has no mlx-lm") lock.package;
          mlxLmGit = builtins.match "(.+)\\?rev=([0-9a-f]+)#.*" mlxLm.source.git;
        in
        rec {
          exo-wheel = buildWheel {
            pname = "exo-lm";
            # Only these reach the build, so an edit elsewhere in the repository rebuilds nothing.
            src = lib.fileset.toSource {
              root = ./.;
              fileset = lib.fileset.unions [ ./pyproject.toml ./README.md ./src ];
            };
            backend = ps: [ ps.uv-build ];
          };
          mlx-lm-wheel = buildWheel {
            pname = "mlx-lm";
            src = builtins.fetchGit {
              url = builtins.elemAt mlxLmGit 0;
              rev = builtins.elemAt mlxLmGit 1;
              allRefs = true;
            };
            backend = ps: [ ps.setuptools ps.setuptools-scm ];
            # The source has no .git for setuptools-scm to read the version from
            env.SETUPTOOLS_SCM_PRETEND_VERSION = mlxLm.version;
          };
          python-standalone = callPackage ./build/python-standalone.nix { };
          lock-wheels = callPackage ./build/lock-wheels.nix { } lock;
          bundle = callPackage ./build/bundle.nix {
            inherit python-standalone lock-wheels;
            wheels = [ exo-wheel mlx-lm-wheel ];
            # pyproject.toml and uv.lock: the bundle installs the lock's environment.
            project = lib.fileset.toSource {
              root = ./.;
              fileset = lib.fileset.unions [ ./pyproject.toml ./uv.lock ];
            };
            name = "exo-lm-macos-arm64";
            rev = self.shortRev or self.dirtyShortRev or "unknown";
          };
          default = bundle;
        });

      devShells = forAllSystems (system:
        let
          pkgs = pkgsFor system;
        in
        {
          default = pkgs.mkShell {
            packages = with pkgs; [
              uv
              python313
            ];
            UV_PYTHON_DOWNLOADS = "never";
          };
        });
    };
}
