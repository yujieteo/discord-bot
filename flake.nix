{
  description = "Capyslop: a capybara pet Discord bot";
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  outputs = { self, nixpkgs }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" "x86_64-darwin" "aarch64-darwin" ];
      forAll = f: nixpkgs.lib.genAttrs systems (s: f nixpkgs.legacyPackages.${s});
    in {
      packages = forAll (pkgs: {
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
            (pkgs.python3.withPackages (ps: [ ps.discordpy ps.psutil ]))
            pkgs.ffmpeg-headless
          ];
        };
      });
    };
}
