# Goal prompt: implement DAGS end to end

Paste everything below the line into a fresh Claude Code session started in the repo root. It works as a
one-shot prompt, or with `/loop` to self-pace across sessions. It is written to be resumable: progress is
tracked in `docs/progress.md`, so re-running the same prompt picks up where the last run stopped.

---

## Goal

Reimplement the DAGS paper (arXiv:2610.02567) in this repository by completing **every phase (0–9)** in
`docs/reimplementation-plan.md` §5, in order. Each phase must pass its go/no-go check with **measured
evidence** before the next one starts. Finish with tables that reproduce the *trends* of the paper's
Tables 1 and 2 on our own data.

## Read first (every session)

1. `CLAUDE.md`: version control and tooling rules (these are binding).
2. `docs/reimplementation-plan.md`: the spec. The tags matter:
   - **[paper]**: implement as written
   - **[choice]**: our default; change it only with a recorded reason
   - **[verify]**: confirm against the installed library before relying on it
3. `docs/paper-notes.md`: what the paper says. Resolve ambiguities using these notes, not memory.
3b. `docs/integration.md`: the frame-bundle contract, render producers (Cycles, Vork, tet-cage Cycles) and
    the `dags finish` CLI. All data I/O goes through bundles. Never vendor, patch or wrap Vork; run the
    user-installed binary (`PATH` or `DAGS_VORK`) as a separate process.
4. `docs/progress.md`: create it if missing. Find the first phase not marked ✅ and resume there.

## Binding rules

- **Languages:** Python implements the paper (in a uv-managed `.venv`). Rust (`rust/dags-rs/`, PyO3 +
  maturin) is used only for performance work, and only after a Python reference exists and profiling shows a
  bottleneck. The Python version stays the test oracle.
- **Environment:** `flake.nix` provides the toolchain (Python, uv, Rust, maturin, OpenEXR, Blender).
  `.envrc` contains only `use flake`. Env vars and tasks live in `mise.toml` (`mise run <task>`). Never use
  mise's direnv integration. Run Python tools through `.venv/bin/python -m ...`.
- **Version control:** use jj. **Commit after every completed work segment** (a component, a passing test
  suite, a finished phase, a doc update): `jj describe -m "..." && jj new && jj bookmark set main -r @-`,
  with the session's attribution trailers. **Never push.** Never commit data, renders, latents or
  checkpoints; they are covered by `.gitignore`.
- **Honesty:** every go/no-go result in `docs/progress.md` must cite a command you actually ran, its output
  (the numbers), and the commit id. Never invent, estimate or extrapolate metrics. If a check fails, record
  the failure, diagnose it, and fix it or stop. Don't weaken the check to make it pass. Changing a threshold
  requires a written justification in `docs/progress.md`.
- **Tests:** each component gets `pytest` tests (mock-backbone tests run on CPU). Before every commit,
  `ruff check` and the test suite must pass.
- **Scope:** implement only what is in the plan. If the plan is wrong or a [verify] fact contradicts it,
  update the plan doc in the same commit and explain why.

## Hardware boundary (read carefully)

This machine is an Apple Silicon Mac. That allows phases **0, 1 (config inspection plus a small T2I smoke
test if memory allows), 2, 3**, plus all code, tests and mock runs for 4–8.
**Training the 4B DiT (phases 4–5) and full evaluation (6–8) need a CUDA/ROCm GPU with ≥24–48 GB.**
When you reach work that needs that GPU:
1. Finish everything that can be done locally: code, configs, mock-backbone tests, a tiny overfit run on
   the mock, the `mise run train` / `mise run eval` tasks, and a `docs/remote-run.md` with exact commands.
2. Mark the item 🟡 *blocked on GPU* in `docs/progress.md`, commit, and move on to the next item that
   doesn't need the GPU.
3. Stop and report once only GPU-blocked work remains. Do not try to train the 4B model on MPS.

## Stop and ask the user (don't work around these)

- Gated model access or a license prompt on Hugging Face (FLUX.2-Klein-Base-4B), or a missing `HF_TOKEN`.
- Blender, Infinigen or a large scene download that needs installing outside nix, or more than about 20 GB
  of disk.
- A go/no-go check that still fails after two genuine diagnose-and-fix attempts.
- Any [verify] finding that breaks a [paper] assumption (e.g. the backbone does not have 25 blocks).
- Anything that would push, publish, or spend money (cloud GPUs).

## Phases and acceptance criteria

Summarized from `docs/reimplementation-plan.md` §5. The plan is the source of truth.

**Phase 0: scaffolding**
- `flake.nix`, `.envrc` (`use flake`), `pyproject.toml` + `uv.lock`, `mise.toml` tasks (`test`, `lint`,
  `render`, `train-stabilizer`, `train`, `eval`, `build-rs`), and the package layout from plan §4.
- A 25-block toy MMDiT mock with the same block interface as diffusers FLUX.2.
- ✅ when tests prove: there are exactly 25 hooks; injection touches image tokens only (text tokens are
  bit-identical); zero-init gives output identical to the frozen output; only the encoders and the 50
  scalars have `requires_grad`.

**Phase 1: backbone facts**
- Fill in `configs/backbone.yaml` from the real `FLUX.2-klein-base-4B` configs and diffusers source: block
  counts, `d_model`, VAE channels and downsample, patch size, single-block signature, scheduler convention
  and shift. Pin the diffusers commit.
- ✅ when the total block count is 25 (if not, stop and ask), the token grid formula is recorded, and the
  real-model hooks attach (checked with a meta-device or CPU load). Run a vanilla T2I sample if memory allows;
  otherwise mark it 🟡.

**Phase 2: data**
- A `bpy` render script producing multi-layer EXRs (1-spp with an animated seed, converged GT with no
  denoiser, albedo, depth, camera-space normals, vector pass, roughness AOV) and camera-spline sequences.
  Write a loader plus the shared tonemap and normalization (plan §3.3).
- Start with 2–3 free scenes end to end, then write the scale-up script (Infinigen) without running the
  full render.
- Output is `dags-frame-bundle` v1: write `schemas/frame-bundle.schema.json`, `dags/data/bundle.py` and the
  Cycles producer. If `vork` is installed, add the Vork producer and run the warp check on one fixture
  sequence too; otherwise mark it 🟡.
- ✅ when the warp check passes: PSNR of `W(GT_{t−1})` vs `GT_t` on valid pixels is >35 dB (proving the
  motion-vector convention), and the VAE round-trip PSNR on tonemapped GT is ≥30 dB (if the VAE fits locally;
  otherwise 🟡).

**Phase 3: stabilizer and facets**
- `warp.py` (validity and specular score), the U-Net (≈0.28 M params, assert the count), the recurrent
  wrapper, facetize v1 (fixed jittered grid, precomputed triangle map, scatter-mean), BPTT training and the
  `R` cache.
- Python reference first. Port facetization or EXR packing to Rust only if profiling justifies it, with a
  parity test.
- ✅ when `E_warp(R)` is below the per-frame facets of blurred `I1`, and enabling history cuts `tLP(R)`
  substantially (target ≈40%, the paper's P effect). Record actual numbers.

**Phase 4: encoders with a noise source**
- The geometry encoder (≈4.80 M) and appearance encoder (≈4.82 M), with param counts asserted; buffer and
  feature dropout; injection into the real backbone; cached prompt embeddings; the flow loss with a noise
  source; Euler sampler; training script with EMA, bf16 and checkpointing.
- Locally: overfit a handful of frames on the mock until the loss falls by about 10×. Remote: the full run.
- ✅ (remote) when held-out PSNR clearly beats raw 1-spp and OIDN, and outputs visibly follow the G-buffers.

**Phase 5: relit source (main model)**
- Source `zR` instead of noise, plus the optional source-jitter flag. Sweep 2/4/8 Euler steps.
- ✅ (remote) when it beats the noise source on LPIPS in most held-out scenes, with about +2 dB mean PSNR (the
  trend in paper Table 1).

**Phase 6: temporal guidance**
- Latent-space guidance per plan §4.8, `λ(σ)` schedule, motion gating, and streaming `infer.py` with P/G
  switches. Sweep `λ_max` and `σ_max`.
- ✅ (remote) when the none/P/G/G+P factorial shows additive `tLP` reductions.

**Phase 7: baselines and Table 2**
- OIDN (albedo and normal aux) and RGB↔X X→RGB on matched inputs; the metric suite (exposure gain, PSNR,
  MS-SSIM, LPIPS, ΔE2000, E_warp, tLP) with unit tests against known values.
- ✅ when `docs/results.md` holds Table 2 on our nine held-out scenes, using the same protocol for every method.

**Phase 8: ablations and disentanglement**
- Stream ablation, albedo ablation, albedo-source flow, hue sweep (hue-response and hue-match plus the albedo
  negative control), donor-geometry sweep (`f_depth` with Depth Anything V2 and DSINE), and the CKA probe.
- ✅ when `docs/results.md` reports each one, side by side with the paper's numbers, with agreement and
  disagreement stated plainly.

**Phase 9: integration (I1–I4 in `docs/integration.md` §5)**
- I1 is done during phase 2. I2 adds the `dags finish <bundle>` CLI and the `dags.json` report once phase 6
  works. I3 adds the tet-cage producer and the "deforming" eval split. I4 is implemented in the shot
  pipeline's own (private) repo: **stop and ask** before touching any repo other than this one.
- ✅ when each milestone's go/no-go in `docs/integration.md` passes with recorded evidence.

## `docs/progress.md` format

```
| Phase | Status | Evidence (command → key numbers) | Commit |
|---|---|---|---|
| 0 | ✅ | `mise run test` → 23 passed | abc1234 |
| 1 | 🟡 blocked on HF access | — | — |
```
Below the table, add a dated log entry per session: what was done, decisions made, and what comes next.

## Done when

Phases 0–9 are all ✅ (or 🟡 *blocked on GPU*, with code, tests and remote instructions complete),
`docs/results.md` exists, the test suite passes, and the last segment is committed. End each session with
a short summary: phases completed, measured results, blockers, and the exact next action.
