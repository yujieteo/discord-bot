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
      devShells = forAll (pkgs:
        let
          daveySources = {
            x86_64-linux = {
              url = "https://files.pythonhosted.org/packages/74/06/058b62333a7fd80363b1187300878852a27b24b9851be16af0c770e6b66d/davey-0.2.0-cp314-cp314-manylinux2014_x86_64.manylinux_2_17_x86_64.whl";
              sha256 = "a517e3841a8023432c3a675748599b102ff7da7b111afa7e3dd7acfafb8a7a3e";
            };
            aarch64-linux = {
              url = "https://files.pythonhosted.org/packages/46/ac/3dedbe9d228327f047573d0ad68b3b6e5a70142942e6af25204a1eb74736/davey-0.2.0-cp314-cp314-manylinux2014_aarch64.manylinux_2_17_aarch64.whl";
              sha256 = "b1d15cda7f12411a579c4f9dab130368d30e48bed7a5a31e21ee7979de8a9c1a";
            };
            aarch64-darwin = {
              url = "https://files.pythonhosted.org/packages/c0/ed/2329d84501d7a671fd4dbdb357a74cc7d99264a5c3e975b5f6c920e06721/davey-0.2.0-cp314-cp314-macosx_11_0_arm64.whl";
              sha256 = "cafc233db9193103f659f5d951f97351fcc513c6ae056a09916da00988a5c798";
            };
            x86_64-darwin = {
              url = "https://files.pythonhosted.org/packages/2e/bb/704df18cce811040e3192a66758d389a0872cddad1ac28c5be59dd0c8adc/davey-0.2.0-cp314-cp314-macosx_10_12_x86_64.whl";
              sha256 = "e625fd35a8b47ed0fe46b25dd5b626e09b1d7f56648eda23919f100724124061";
            };
          };
          python = pkgs.python3.withPackages (ps:
            let
              davey = ps.buildPythonPackage {
                pname = "davey";
                version = "0.2.0";
                format = "wheel";
                src = pkgs.fetchurl daveySources.${pkgs.stdenv.hostPlatform.system};
                nativeBuildInputs = pkgs.lib.optionals pkgs.stdenv.hostPlatform.isLinux [ pkgs.autoPatchelfHook ];
                buildInputs = pkgs.lib.optionals pkgs.stdenv.hostPlatform.isLinux [ pkgs.stdenv.cc.cc.lib ];
                pythonImportsCheck = [ "davey" ];
              };
              discordpy = ps.discordpy.overridePythonAttrs (old: {
                version = "2.7.1";
                src = pkgs.fetchFromGitHub {
                  owner = "Rapptz";
                  repo = "discord.py";
                  tag = "v2.7.1";
                  hash = "sha256-WH1HgzJ2pVyxX0/6j8XsBQcEeR88bBrNrOtQOC8ZCWE=";
                };
                dependencies = (old.dependencies or [ ]) ++ [ davey ];
              });
            in [ discordpy ps.psutil ]
          );
        in {
          speech = pkgs.mkShell {
            packages = [ pkgs.python312 pkgs.uv pkgs.curl pkgs.coreutils ];
            LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [ pkgs.stdenv.cc.cc.lib ];
            UV_PYTHON_DOWNLOADS = "never";
          };
          default = pkgs.mkShell {
            packages = [
              python
              pkgs.ffmpeg-headless
            ];
          };
        });
    };
}
