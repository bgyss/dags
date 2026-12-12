# Progress

Tracks phases from [`reimplementation-plan.md`](reimplementation-plan.md) §5 and
[`integration.md`](integration.md) §5. Commits are jj change ids, which stay stable when a commit is rewritten.

| Phase | Status | Evidence (command → key numbers) | Commit |
|---|---|---|---|
| 0 Scaffolding | ✅ | `mise run check` → ruff clean; `27 passed` (10 of them against the real diffusers `Flux2Transformer2DModel` code, tiny random config) | `nrkkqspq` |
| 1 Backbone facts | ⬜ | — | — |
| 2 Data | ⬜ | — | — |
| 3 Stabilizer + facets | ⬜ | — | — |
| 4 Encoders, noise source | ⬜ | — | — |
| 5 Relit source | ⬜ | — | — |
| 6 Temporal guidance | ⬜ | — | — |
| 7 Baselines + Table 2 | ⬜ | — | — |
| 8 Ablations + disentanglement | ⬜ | — | — |
| 9 Integration (I1–I4) | ⬜ | — | — |

## Log

### 2026-12-12: phase 0

**Built**
- `flake.nix` (same nixpkgs pin as sibling projects): Python 3.12, uv, Rust (cargo, rustc, clippy,
  rustfmt), maturin, OpenEXR, jq. `.envrc` = `use flake`. Blender is not taken from Nix (unsupported on
  Darwin); producers will use `PATH` or `DAGS_BLENDER`.
- `pyproject.toml` + `uv.lock`: torch 2.15, `backbone` extra with diffusers pinned to main
  `c09288269fc9aa6902686dc29c38ef6af77c8d65` (0.44.0.dev0, which has `Flux2KleinPipeline`).
- `mise.toml` tasks: `setup`, `test`, `lint`, `format`, `check`, plus `render`, `train-stabilizer`,
  `train`, `eval` and `build-rs`, which exit non-zero until their phase lands.
- `dags/inject.py`: `ConditionInjector` (2 × 25 scalars, forward pre-hooks, `conditioning()` context),
  `freeze`, `trainable_parameter_names`.
- `dags/encoders.py`: `ConditionEncoder` (per-buffer stems, fused strided trunk, zero-init 1×1
  projection, whole-buffer dropout, feature dropout), plus `GeometryEncoder` and `AppearanceEncoder`.
  Widths are placeholders until phase 4 tunes them for the real `d_model`.
- `dags/backbone/mock.py`: 5 + 20 block toy MMDiT copying the diffusers FLUX.2 block and model interface.
- Empty, documented subpackages for later phases: `data`, `producers`, `stabilizer`, `metrics`, `baselines`.

**Acceptance (all tested on the mock and on a tiny real `Flux2Transformer2DModel`)**
- Exactly one hook per block (25 on the mock). A block-count mismatch and a double attach are refused.
- Text tokens are bit-identical before and after the injector at every block. Image tokens move by exactly
  `s_g[l]·c_g + s_a[l]·c_a` (checked with spy hooks on both sides of the injector).
- With fresh (zero-init) encoders, the output equals the frozen output bit for bit. After detach, the
  original output comes back.
- The trainable set is exactly the encoder parameters plus `s_g` and `s_a` (50 scalars on the mock). The
  frozen backbone gets no gradients, while the zero-initialized projections do. Checked with and without
  gradient checkpointing.
- Encoder token order equals diffusers' `Flux2KleinPipeline._pack_latents` (checked on a non-square grid).

**Facts from the pinned diffusers source (feed into phase 1)**
- Double-stream blocks take image tokens as `hidden_states` and text as `encoder_hidden_states`, by
  keyword normally but **positionally under gradient checkpointing**.
- Single-stream blocks take `hidden_states = cat([text, image])` with `encoder_hidden_states=None`.
- The pipeline patchifies VAE latents 2×2 and flattens tokens row-major, so the token stride is
  2 × the VAE downsample factor (16 if the VAE is 8×). Still to confirm from the real configs.
- `Flux2KleinPipeline` disables CFG when `is_distilled`; the Base model is not distilled, so CFG is off
  only if `guidance_scale ≤ 1`.

**Decision recorded**
- Under gradient checkpointing, backward re-runs block forwards, and therefore the hooks. So
  `loss.backward()` **must run inside `injector.conditioning(...)`**. A test enforces the loud error when
  it doesn't. The phase 4 training loop must follow this.

**Next:** phase 1. Read `transformer/config.json` and `vae/config.json` of
`black-forest-labs/FLUX.2-klein-base-4B`: block split, `d_model`, VAE factor and channels, scheduler shift.
Confirm 25 blocks and attach the real hooks on a meta-device load. Needs Hugging Face access to the
model; check that it's not gated first.
