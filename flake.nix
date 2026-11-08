{
  description = "Capyslop: a capybara pet Discord bot";
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  inputs.goose = { url = "github:aardappel/goose"; flake = false; };
  inputs.goosemarklint = { url = "github:yujieteo/goosemarklint"; flake = false; };
  outputs = { self, nixpkgs, goose, goosemarklint }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" "x86_64-darwin" "aarch64-darwin" ];
      forAll = f: nixpkgs.lib.genAttrs systems (s: f nixpkgs.legacyPackages.${s});
      lint = pkgs: pkgs.stdenv.mkDerivation {
        pname = "goosemarklint";
        version = "git";
        src = goose;
        nativeBuildInputs = [ pkgs.cmake pkgs.python3 ];
        dontUseCmakeBuildDir = true;
        configurePhase = "cmake -S . -B build -DCMAKE_BUILD_TYPE=Release";
        buildPhase = ''
          cmake --build build -j $NIX_BUILD_CORES --target goose
          export GOOSE_HOME=$TMPDIR/goose-home
          build/goose build ${goosemarklint}/src/main.goose -o goosemarklint
        '';
        installPhase = "install -D goosemarklint $out/bin/goosemarklint";
      };
    in {
      packages = forAll (pkgs: {
        goosemarklint = lint pkgs;
        stable-diffusion-cpp = pkgs.stable-diffusion-cpp;
      });
      devShells = forAll (pkgs: {
        speech = pkgs.mkShell {
          packages = [ pkgs.python312 pkgs.uv pkgs.curl pkgs.coreutils ];
          LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [ pkgs.stdenv.cc.cc.lib ];
          UV_PYTHON_DOWNLOADS = "never";
        };
        default = pkgs.mkShell {
          packages = [
            (pkgs.python3.withPackages (ps: [ ps.discordpy ps.psutil ps.types-psutil ps.pytest ]))
            pkgs.ffmpeg-headless
            pkgs.cmake
            pkgs.ruff
            pkgs.basedpyright
            pkgs.uv
            (lint pkgs)
          ];
        };
      });
    };
}
