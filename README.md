# dags

A from-scratch reimplementation of **DAGS: Disentangled Appearance-and-Geometry Steering of a Frozen
Image DiT for Temporally Stabilized Generative Rendering** (Mohan Kumar et al., AMD, SIGGRAPH Asia 2026
Technical Communications, [arXiv:2610.02567](https://arxiv.org/abs/2610.02567)). No official code or weights
have been released.

DAGS turns a 1-spp path-traced frame plus G-buffers into a converged render. It steers a **frozen
FLUX.2-Klein-Base-4B** with under 10 M trainable parameters:

- two small CNN encoders, one for geometry (depth, normals) and one for appearance (albedo, 1-spp, relit
  prior), whose outputs are added to the image tokens of all 25 DiT layers with learned per-layer scalars
- a flow-matching source equal to a **relit prior `R`**, not Gaussian noise
- a small **recurrent lighting stabilizer** that produces `R`, and **training-free temporal guidance** toward
  the warped previous frame

## Docs
- [`docs/paper-notes.md`](docs/paper-notes.md): what the paper says, with equations, numbers and section refs
- [`docs/reimplementation-plan.md`](docs/reimplementation-plan.md): how we will rebuild it (Python for the paper, Rust via PyO3 for performance work, nix + mise for the environment): decisions for
  everything the paper leaves out, data pipeline (Blender Cycles + Infinigen), components, phased milestones
  with go/no-go checks, evaluation protocol and risks
- [`docs/integration.md`](docs/integration.md): how DAGS plugs into render backends (Blender Cycles, Vork,
  tet-cage Cycles) and agent-driven shot pipelines through a versioned frame-bundle contract and a
  `dags finish` CLI

## Status
Planning. Implementation follows the phases in the plan.

## License
Code and documentation in this repository are released under the [MIT License](LICENSE).
The paper PDF in [`pdfs/`](pdfs/) is © its authors and redistributed under CC-BY 4.0; see
[`pdfs/README.md`](pdfs/README.md).

## Implementation prompt
[`prompts/implement-all-milestones.md`](prompts/implement-all-milestones.md) is a resumable goal prompt
that walks an agent through every phase, with go/no-go checks and progress tracked in `docs/progress.md`.
