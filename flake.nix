{
  description = "DAGS reimplementation: Python research code with optional Rust performance crates";

  # Same pin as sibling projects, so the Nix store is shared.
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/c555305170f8bdcc9d420912c04cdf3d6d61d08c";

  outputs = { self, nixpkgs }:
    let
      systems = [ "aarch64-darwin" "x86_64-linux" ];
      forSystems = nixpkgs.lib.genAttrs systems;
    in {
      devShells = forSystems (system:
        let
          pkgs = import nixpkgs { inherit system; };
          # Python packages come from uv (.venv, uv.lock); Nix supplies only the interpreter and tools.
          # PyTorch CUDA/ROCm wheels on training machines also come from uv indexes, not Nix.
          # Blender is not taken from Nix (unsupported on Darwin); producers find it on PATH or via DAGS_BLENDER.
          packages = with pkgs; [
            git
            mise
            uv
            python312
            cargo
            rustc
            rustfmt
            clippy
            maturin
            openexr
            jq
          ];
          hostLinker = pkgs.lib.optionalAttrs pkgs.stdenv.hostPlatform.isDarwin {
            CARGO_TARGET_AARCH64_APPLE_DARWIN_LINKER = "/usr/bin/cc";
          };
        in {
          default = pkgs.mkShell (hostLinker // {
            inherit packages;
            UV_PYTHON = "${pkgs.python312}/bin/python3.12";
            UV_PYTHON_DOWNLOADS = "never";
          });
        });
    };
}
