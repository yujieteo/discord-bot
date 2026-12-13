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
              url = "https://files.pythonhosted.org/packages/43/61/27b063474f8649fef948ac88149d700e9e5ab3af99e81ff462e350876d79/davey-0.1.7-cp314-cp314-manylinux_2_17_x86_64.manylinux2014_x86_64.whl";
              sha256 = "51e374db5bb2176edd15c1bc160019259b0f08f01bf843d1e51062493fc37035";
            };
            aarch64-linux = {
              url = "https://files.pythonhosted.org/packages/92/39/a97cd6999e6491634c7e89328237944d2415a0e03615ffcef6c6c5998641/davey-0.1.7-cp314-cp314-manylinux_2_17_aarch64.manylinux2014_aarch64.whl";
              sha256 = "1df503b9c56598e3a1c21c0575048fb11afcc9b05401a6f5e8487f25c80c91a7";
            };
            aarch64-darwin = {
              url = "https://files.pythonhosted.org/packages/e8/18/ab559c086911bd01d9ca61593becaf104e537effc9d26af33c80dc245e37/davey-0.1.7-cp314-cp314-macosx_11_0_arm64.whl";
              sha256 = "d9ded029b1104aacd528abdd8c3c6dec3da589d6397a8ff7d3272305d20f3e5e";
            };
            x86_64-darwin = {
              url = "https://files.pythonhosted.org/packages/7d/8b/eb491fa9f19432bf6d8c63c6c55b05887f59355a9bc6932975e95b328f0c/davey-0.1.7-cp314-cp314-macosx_10_12_x86_64.whl";
              sha256 = "6158dabcc522f4ded189f8c518230704251252a5ecaede7eb3a42f4f3efb4b81";
            };
          };
          python = pkgs.python3.withPackages (ps:
            let
              davey = ps.buildPythonPackage {
                pname = "davey";
                version = "0.1.7";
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
            in [ discordpy ps.psutil ps.sympy ]
          );
          typstWithPkgs = pkgs.typst.withPackages (p: [
            p.mitex
            p.fletcher
            p.curryst
            p.cetz
          ]);
          texLiveMath = pkgs.texliveSmall.withPackages (ps: with ps; [
            xetex
            amsmath
            amsfonts
            amscls
            mathtools
            stmaryrd
            tikz-cd
            pgf
            standalone
            geometry
            booktabs
            enumitem
            jknapltx
            rsfs
            doublestroke
            tools
            xcolor
            ebproof
            bussproofs
            cancel
            unicode-math
            fontspec
            preview
            varwidth
            lm
            etoolbox
            environ
            xypic
            l3kernel
            l3packages
          ]);
          capyfast = pkgs.stdenv.mkDerivation {
            pname = "capyfast";
            version = "0.1.0";
            src = ./friendbot/_fast.c;
            dontUnpack = true;
            buildPhase = let
              ext = if pkgs.stdenv.hostPlatform.isDarwin then "dylib" else "so";
              archFlags =
                if pkgs.stdenv.hostPlatform.isx86_64 && pkgs.stdenv.hostPlatform.isLinux
                then "-mavx2 -mfma -mbmi -mbmi2 -mpopcnt"
                else "";
            in ''
              $CC -O3 ${archFlags} -funroll-loops -fno-math-errno -shared -fPIC -o libcapyfast.${ext} $src -lm -lpthread
            '';
            installPhase = let
              ext = if pkgs.stdenv.hostPlatform.isDarwin then "dylib" else "so";
            in ''
              mkdir -p $out/lib
              cp libcapyfast.${ext} $out/lib/
            '';
          };
          capywordle = pkgs.stdenv.mkDerivation {
            pname = "capywordle";
            version = "0.1.0";
            src = ./friendbot/_wordle_exact.cpp;
            dontUnpack = true;
            buildPhase = let
              ext = if pkgs.stdenv.hostPlatform.isDarwin then "dylib" else "so";
              archFlags =
                if pkgs.stdenv.hostPlatform.isx86_64 && pkgs.stdenv.hostPlatform.isLinux
                then "-mavx2 -mpopcnt"
                else "";
            in ''
              $CXX -O3 -std=c++20 ${archFlags} -shared -fPIC -o libcapywordle.${ext} $src -lpthread
            '';
            installPhase = let
              ext = if pkgs.stdenv.hostPlatform.isDarwin then "dylib" else "so";
            in ''
              mkdir -p $out/lib
              cp libcapywordle.${ext} $out/lib/
            '';
          };
          typstFonts = pkgs.symlinkJoin {
            name = "capybot-typst-fonts";
            paths = [
              pkgs.newcomputermodern
              pkgs.stix-two
              pkgs.libertinus
              pkgs.fira-math
              pkgs.inter
              pkgs.eb-garamond
              pkgs.ibm-plex
              pkgs.jetbrains-mono
            ];
          };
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
              pkgs.poppler-utils
              texLiveMath
              typstWithPkgs
              pkgs.yt-dlp
            ];
            CAPY_TYPST_FONTS = "${typstFonts}/share/fonts";
            CAPY_FAST_LIB =
              let ext = if pkgs.stdenv.hostPlatform.isDarwin then "dylib" else "so";
              in "${capyfast}/lib/libcapyfast.${ext}";
            CAPY_WORDLE_EXACT_LIB =
              let ext = if pkgs.stdenv.hostPlatform.isDarwin then "dylib" else "so";
              in "${capywordle}/lib/libcapywordle.${ext}";
          };
        });
    };
}
