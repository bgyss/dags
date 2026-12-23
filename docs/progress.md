# Progress

Tracks phases from [`reimplementation-plan.md`](reimplementation-plan.md) §5 and
[`integration.md`](integration.md) §5. Commits are jj change ids, which stay stable when a commit is rewritten.

| Phase | Status | Evidence (command → key numbers) | Commit |
|---|---|---|---|
| 0 Scaffolding | ✅ | `mise run check` → ruff clean; `27 passed` (10 of them against the real diffusers `Flux2Transformer2DModel` code, tiny random config) | `nrkkqspq` |
| 1 Backbone facts | ✅ | `mise run check` → `33 passed` (25 blocks confirmed from the HF config, meta forward of the full 4B model with injection); `mise run smoke-t2i` → coherent 512² image, VAE round trip 38.61 dB, 4.86 s/step on M1 Max (MPS, bf16, CFG) | `rpmvtyyl`, `oktrlvsn` |
| 2 Data | ✅ (Vork 🟡) | `mise run check-bundle -- <bundle> --vae` → warp check passes on all 4 bundles: 38.85 / 39.88 / 39.10 / 38.69 dB (bar 35), motion vs camera EPE ≤ 0.0012 px; VAE round trip on tonemapped GT 38.8–42.0 dB (bar 30). Vork producer not built (no binary) | `xtypqnup`, `yvzxyosp`, `ntuunwrv` |
| 3 Stabilizer + facets | ✅ | `mise run train-stabilizer` (4000 steps, 8.4 min on M1 Max) → `mise run eval-stabilizer`: on the held-out fireplace room E_warp(R) 0.518 vs 0.723 for facets(blur(I1)); history cuts tLP(R) by 59 % (0.0075 → 0.0031); mean cut over 4 bundles 50 % (target ≈40 %). U-Net 287,127 params | `ruzxooyk` |
| 4 Encoders, noise source | 🟡 blocked on GPU (local ✅) | Encoders 4,795,008 / 4,821,312 params (paper 4.80 / 4.82 M, asserted). `mise run overfit-mock` → loss 5.657 → 0.0199 (284×, bar ≈10×). Real FLUX.2 backbone trains on M1 Max at 9.2 s/step (batch 1, 512², 11 GB); held-out eval runs end to end. The full run needs a remote GPU and more data | see log |
| 5 Relit source | 🟡 blocked on GPU (code + tests ✅) | `source: relit` (+ jitter τ) trains on the mock; relit starts at a lower loss than noise; `mise run eval` sweeps Euler 2/4/8 and compares checkpoints per scene (LPIPS/PSNR wins, mean ΔPSNR); end-to-end CLI test on a real bundle | `vupxlntu` |
| 6 Temporal guidance | 🟡 blocked on GPU (code + tests ✅) | Latent guidance with λ(σ) schedule, min-pooled mask and motion gate; exactly Euler at λ = 0 (tested); streaming renderer with P/G switches; `mise run infer -- factorial / sweep` | `vupxlntu` |
| 7 Baselines + Table 2 | 🟡 partial: DAGS and RGB↔X rows need GPU | Metrics match Sharma 2005 CIEDE2000 values and scikit-image (SSIM, Lab, ΔE). OIDN via Blender's compositor. `mise run table2` on held-out fireplace (gain-corrected): 1 spp 14.45 dB / LPIPS .744, **OIDN 35.86 / .036**, R 21.11 / .351 (tLP .0036). In `docs/results.md` | `yonxnzop` |
| 8 Ablations + disentanglement | 🟡 blocked on GPU (code + tests ✅) | Stream, albedo (retrained and inference-only), albedo-source config, hue sweep (+ albedo control), donor f_depth (Depth Anything V2), CKA/RBF-CKA/Gaussian MI with positional removal. Measured: f_depth on GT is only 0.52–0.71 with plain R² vs 0.71–1.0 with partial R² | see log |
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

### 2026-12-12: phase 1

**Model:** `black-forest-labs/FLUX.2-klein-base-4B`. Not gated, Apache-2.0. Downloaded the diffusers
subfolders only (about 16 GB; the duplicate single-file checkpoint was skipped). All facts are in
`configs/backbone.yaml`.

**Confirmed (tests compare the yaml against the HF configs and the pinned diffusers code)**
- 5 double-stream + 20 single-stream = **25 blocks**, matching the paper. `d_model` = 24 × 128 = **3072**.
- VAE (`AutoencoderKLFlux2`): 32 latent channels, 8× downsample. The pipeline patchifies 2×2 to 128
  channels, so the **token stride is 16** (512² gives 1024 tokens).
- **The latent space is BN-normalized:** `z = (patchify(vae.encode(x).mode()) − bn.running_mean) /
  sqrt(bn.running_var + eps)`. The smoke run measured latent mean −0.08 and std 1.02, so the normalization
  is right. DAGS training targets `z1` and `zR` must use `dags.backbone.flux2.encode_image`, never raw VAE latents.
- Text: Qwen3 (2560 hidden). Layers 9/18/27 are stacked to 7680 (`joint_attention_dim`). Max 512 tokens.
- Scheduler: flow matching with `x_σ = (1−σ)x + σ·noise`, `v = noise − x`. The transformer gets σ (it
  multiplies by 1000 internally). Default sigmas `linspace(1, 1/N, N)` with exponential dynamic shift
  `mu = compute_empirical_mu(seq_len, N)`. `flux2.shifted_sigmas` reproduces the scheduler (tested).
- No guidance embedding. The pipeline default is 50 steps with CFG 4.0, which costs two transformer passes
  per step. DAGS keeps CFG off (plan §4.6).
- The injector attaches 25 hooks to the full-size architecture. A meta-device forward at 512² with
  conditioning gives the expected (1, 1024, 128) output.

**Smoke run** (`mise run smoke-t2i`, M1 Max 64 GB, MPS, bf16, torch 2.15, seed 0, 512², 50 steps, CFG 4.0)
- A coherent, on-prompt interior image. Load 22 s, generate 243 s (**4.86 s/step**, i.e. about 2.4 s per
  transformer pass), 19.5 GB of MPS memory.
- VAE round trip through the normalized latent space: **38.61 dB PSNR** on the generated image. The
  phase 2 check repeats this on tonemapped GT renders.
- Outputs are in `outputs/phase1/` (gitignored).

**What this means for later phases**
- DAGS inference on this Mac: about 4 Euler steps × 2.4 s ≈ 10 s per 512² frame, plus encoders and VAE.
  That's fine for qualitative checks, not for evaluating nine full sequences.
- Training on MPS is out (plan §1), but a **few-frame overfit of the real 4B backbone** (bf16, gradient
  checkpointing, batch 1) may be feasible here as a phase 4 smoke test before the remote run. Not yet tried.

**Next:** phase 2 (data). Blender 5.3.0 is at `/Applications/Blender.app`, which is not on `PATH`, so
`DAGS_BLENDER` should point at it. A tet-cage Blender build (5.3.0 Alpha) also exists for the later
tet-cage producer. `vork` is not on `PATH`: the Vork producer needs the pinned binary (e.g. cuisinart's
Nix preview package) or `DAGS_VORK`.

### 2026-12-12: phase 2

**Built**
- `schemas/frame-bundle.schema.json` + `dags/data/bundle.py`: the `dags-frame-bundle` v1 contract.
  Conventions are fixed in the schema (scene-linear Rec.709, planar view-z depth in metres with +inf
  background, OpenCV camera-space unit normals, motion `p_t − p_{t−1}` in pixels with +Y down, OpenCV
  world→camera). The reader validates `bundle.json`/`camera.json` and checks each frame's layers.
- `dags/data/exr_io.py` (OpenEXR 3.5; note that it ignores numpy strides, so channels are made
  contiguous), `transforms.py` (exposure → Reinhard → sRGB → [−1, 1], exact inverse, firefly clamp,
  depth/albedo/normal normalization), `dags/warp.py` (backward warp, reprojection, validity).
- Cycles producer: `dags/producers/cycles_bpy.py` runs inside Blender and writes raw multilayer EXRs
  (1 spp with a fresh seed per frame; converged GT with no denoiser plus Depth, Normal, Vector, Denoising
  Albedo, Object Index and a `roughness` AOV wired into every Principled BSDF). Then
  `dags/producers/cycles.py` normalizes them into a bundle. It has a procedural test room, OBJ import with
  texture relinking, a per-scene camera/sun/sky/emission setup and smooth random camera paths (static /
  slow / fast).
- `dags/data/checks.py` (warp check, VAE check, GT noise ceiling), `preview.py` (contact sheet),
  `fetch_scenes.py` (checksummed downloads, zip-slip guard), `infinigen.py` (scale-up driver; dry run by
  default, **not run**).
- `configs/scenes.yaml`: the procedural room plus three interiors from Morgan McGuire's archive.
  download.blender.org refuses scripted downloads (403). The breakfast room is CC-BY-3.0 by its bundled
  license.txt. **The living-room and fireplace-room licenses are unverified** (no license file in the zip,
  and the archive index is JS-rendered); check them before publishing any renders.
- mise tasks: `fetch-scenes`, `render`, `check-bundle`, `preview`. `DAGS_BLENDER` is set in `mise.toml`.

**Blender facts verified (Blender 5.3.0, Metal)**
- `Vector.XY` = `p_{t−1} − p_t` in pixels with +Y **up**, so bundle motion = (−X, +Y). Out of the four
  sign/channel combinations, this one matched depth + camera reprojection at 0.002 px EPE on the probe;
  the fixture bundles show 0.0003–0.0012 px.
- `Depth` is planar view-z (not ray length), and misses are 1e10. `Normal` is world space and averaged
  over samples (norm down to 0.3 at silhouettes), so it's renormalized. Object Index is not averaged.
- Blender 5.x selects multilayer EXR through `image_settings.media_type = "MULTI_LAYER_IMAGE"`.
- A camera placed by script needs `view_layer.update()` before `matrix_world` is read. Without it the
  camera silently stayed at the origin.

**Acceptance** (512², 1024-spp GT unless noted; `outputs/phase2/*_check.json`)

| Bundle | Frames | Mean motion | EPE vs camera | Valid | Albedo warp | GT warp (min) | VAE round trip |
|---|---|---|---|---|---|---|---|
| procedural, slow | 8 | 1.26 px | 0.0003 px | 0.996 | 33.83 dB | **38.85** (38.06) ✅ | 40.83 dB |
| living_room, slow | 12 | 1.30 px | 0.0007 px | 0.988 | 40.47 dB | **39.88** (39.21) ✅ | 40.56 dB |
| fireplace_room, slow | 12 | 1.27 px | 0.0012 px | 0.984 | 38.93 dB | **39.10** (38.31) ✅ | 42.02 dB |
| breakfast_room, slow | 12 | 1.06 px | 0.0003 px | 0.910 | 36.86 dB | 31.94 (30.74) ❌ | 32.48 dB |
| breakfast_room, slow, **8192 spp** | 12 | 1.06 px | 0.0003 px | 0.910 | 36.87 dB | **38.69** (37.91) ✅ | 38.77 dB |

- The breakfast-room failure is GT noise, not the warp. Two GT renders of the same frames with
  different seeds agree to only **29.95 dB**, below the 31.94 dB the warp reaches. The room is lit through
  one window and 1024 spp is not converged. Fix: per-scene `gt_spp` in `configs/scenes.yaml` (8192 for
  this room). Re-rendered at 8192 spp: GT warp **38.69 dB**, VAE 38.77 dB, both passing (about 2.5 min/frame locally).
- Rule adopted: a scene's GT is accepted only if two GT seeds agree well above 35 dB. A noisy target would
  also cap training PSNR.
- Render cost on the M1 Max (Metal), 1 + 1024 spp at 512²: 16–31 s/frame. At this rate the plan's 20–30k
  training frames are about 10 GPU-days locally, so the full set must render remotely.
- Tests: `mise run check` → 62 passed, including a real tiny Blender render that checks motion against
  the camera-derived flow (< 0.02 px) and that normals face the camera.

**Not done / 🟡**
- Vork producer: no `vork` binary on this machine. Needs `DAGS_VORK` (e.g. the pinned binary in
  cuisinart's Nix preview shell). The goal prompt requires asking before touching that repo.
- Moving objects: all sequences so far are camera-only motion. The "moving objects" regime needs animated
  objects (Infinigen, or keyframed props); the motion layer already carries object motion.
- Infinigen scale-up: driver written, not run.

**Status:** ✅ for the Cycles path (the phase's go/no-go: warp check > 35 dB and VAE ≥ 30 dB on every
bundle). The Vork half of integration milestone I1 is 🟡.

**Next:** phase 3 (stabilizer and facets). It trains on these bundles: `warp.py` already provides the
warp and validity, and phase 3 adds the specular-motion score. Before training at scale it needs more
sequences (more seeds and motions per scene), which is cheap for the three 1024-spp scenes.

### 2026-12-12: phase 3 (stabilizer and facets)

**Built**
- `dags/warp.py`: `frame_validity` (depth reprojection + normals + inside, shared with the phase 2 checks)
  and `specular_score = (1 − roughness)² · clamp(|motion| / 2 px, 0, 1)`.
- `dags/stabilizer/unet.py`: 3-level U-Net at widths 16/32/64 plus a 56-wide bottleneck, **287,127
  parameters** (paper ≈0.28 M; the test asserts ±5 %). Zero-initialized head, so it starts as the identity on
  the illumination key.
- `dags/stabilizer/recurrent.py`: demodulate → fixed Gaussian blur (σ = 1.5 px) → log key → U-Net →
  `L̂_t = L^s + h·σ(g)·(W(L̂_{t−1}) − L^s) + δ`, with `h = v·(1 − s_spec)·inside`. `use_history=False` is the
  "no P" arm.
- `dags/stabilizer/facetize.py`: v1 fixed jittered grid (10 px spacing, the same for every frame), one Delaunay
  triangulation, a pixel→triangle map, then scatter-mean.
- `dags/stabilizer/train_stabilizer.py`: `train` (8-frame windows, 128² crops, horizontal flips, full BPTT,
  L1 in log space plus the temporal term, history dropped for 20 % of batches), `evaluate` (the go/no-go) and
  `cache` (writes R into `relit_cache/<bundle>/NNNNNN.exr`, layers `relit` and `stabilized`).
- `dags/metrics/temporal.py`: `ewarp` (masked MSE against the warped previous frame, ×10³) and `tlp` (LPIPS
  AlexNet, unwarped consecutive frames, referenced to GT).
- New dependencies: scipy (Delaunay) and lpips (pulls in torchvision and downloads the AlexNet weights on
  first use).
- Tests: `tests/test_stabilizer.py`, 19 tests covering the parameter count, identity at init, the recurrence
  algebra, facet coverage, piecewise-constant facets that preserve the mean, the metrics on known cases, and a
  toy training run that cuts the loss.

**Decisions [choice]**
- The blur runs on demodulated *linear* radiance before the log. At 1 spp most pixels are 0, so blurring
  after the log would average log(1e-3) floor values into a biased key.
- The U-Net also sees the warped history and its weight `h`, not just the current frame. A gate that cannot
  see the history cannot tell whether the history agrees with the current frame.
- Albedo ε = 0.02 in demodulation; ratio clamp [1e-3, 1e3].

**Results**: `mise run eval-stabilizer` → `runs/stabilizer/eval.json`. Trained on proc, breakfast (8k) and
living; **fireplace is held out**. E_warp ×10³ on tonemapped [0, 1] output.

| Bundle | E_warp facets(blur I1) | E_warp R no-hist | E_warp **R** | tLP R no-hist | tLP **R** | tLP cut | facets(GT) tLP floor |
|---|---|---|---|---|---|---|---|
| fireplace (held out) | 0.723 | 0.543 | **0.518** | 0.0075 | **0.0031** | **59 %** | 0.0027 |
| living | 1.089 | 0.468 | **0.422** | 0.0051 | **0.0040** | 22 % | 0.0037 |
| breakfast 8k | 12.956 | 0.715 | **0.384** | 0.0963 | **0.0036** | 96 % | 0.0062 |
| procedural | 0.712 | 0.516 | **0.480** | 0.0219 | **0.0169** | 23 % | 0.0171 |

- Both go/no-go conditions hold on every bundle: E_warp(R) is below facets(blur(I1)), and history cuts tLP
  by 50 % on average (target ≈40 %; the paper's P arm gives 41 %).
- The cut is smaller on living and procedural because R is already at the **facet floor**. Facetizing the
  converged GT gives the same tLP (0.0037 and 0.0171), since screen-fixed facets flicker as content moves
  under them. To get lower, facets have to follow the geometry (v2, edge-aligned points) or the spacing has
  to shrink.
- Facets cap PSNR. R scores 23–26 dB against GT, about the same as facets of GT itself (24–26 dB). Before
  facetization the stabilized radiance scores 27–41 dB. This is by design: R is meant to be a coarse prior.
- Profiling: facetization takes about 1 ms/frame and EXR reading about 25 ms/frame, so neither is ported
  to Rust.
- R cache: 44 frames, 163 MB in `relit_cache/` (gitignored), recording the checkpoint's sha256 prefix.

**Caveats**
- There is very little training data: 3 bundles of 8–12 frames. Only fireplace is a true held-out number. More
  seeds and motions per scene, or the Infinigen scale-up, should come before phase 4/5 rely on R.
- All camera motion is slow; the specular score and validity are untested under fast motion and moving
  objects.

**Next:** phase 4 (geometry/appearance encoders with a noise source). The appearance encoder reads R from
`relit_cache/`.

### 2026-12-12: phase 4 (encoders with a noise source)

**Built**
- `dags/encoders.py`: default trunk widths set to (96, 280), giving **4,795,008** (geometry) and **4,821,312**
  (appearance) parameters at d_model 3072. Both round to the paper's 4.80 / 4.82 M, and
  `test_encoder_param_counts_match_paper` checks this. The extra stem accounts for the 26 k difference.
- `dags/flow.py`: σ sampling (logit-normal or uniform, optional exponential shift), sources (`noise`, `relit`,
  `albedo`, optional jitter τ), `interpolate`, the `Steered` model (frozen transformer, two encoders, 50 scales,
  cached prompt), `flow_loss` and the Euler sampler.
- `dags/backbone/prompt.py`: encodes the static prompt once with Qwen3 into `cache/prompt_embeds.pt`
  ((1, 512, 7680) bf16, 7.9 MB). The text encoder never loads during training.
- `dags/data/latents.py`: caches `z_gt`, `z_relit` and `z_albedo` for each frame (44 frames in 34 s, 67 MB,
  in `latents/`). `dags/data/dataset.py` builds model-ready buffers plus R from `relit_cache/`.
- `dags/train.py`: YAML config with `--set` overrides; AdamW (encoders 1e-4 with weight decay, scales 1e-3
  without); EMA of all trainables; bf16 autocast; gradient checkpointing (backward runs inside the
  conditioning context); auto-resume from `<out>/last.pt`; periodic held-out Euler evaluation at 2/4/8 steps
  with VAE decode and PSNR, alongside the raw 1-spp PSNR.
- Configs: `configs/train_noise.yaml` (the real run) and `configs/train_mock_overfit.yaml` (local
  go/no-go). Mise tasks: `cache-prompt`, `cache-latents`, `train`, `overfit-mock`.
- Tests: `tests/test_flow.py`, 13 tests. They cover the σ and source maths, interpolation endpoints, Euler
  landing exactly on the target with the exact velocity, that only encoders and scales train, that zero-init
  equals the frozen backbone, that gradients reach only trainables under checkpointing, an overfit train step,
  the EMA round trip and checkpoint resume.

**The mock backbone needed two fixes before it could be steered at all.** At first the overfit loss did not move,
even when free per-token residuals were optimized directly. There were two causes:
1. The timestep went in as `Linear(σ·1000)`, so the modulation was in the hundreds and the gradient norm about
   4e5. Now σ goes in directly and the modulation init is small (std 0.02).
2. A random `proj_out` after LayerNorm capped the output std at about 0.6, while velocity targets have std
   about 1.4. Now it is orthogonal with gain 2.

After both fixes, with dim ≥ 128, free residuals reach zero loss. Neither fix changes the interface the
injection tests check. The real FLUX.2 has neither problem, since it is pretrained.

**Results**
- `mise run overfit-mock` (4 frames, fixed noise and σ per frame, 600 steps, 6 min): loss **5.657 → 0.0199
  (284×)**. ✅ local go/no-go.
- Real backbone on M1 Max (MPS, bf16, checkpointing, 512², batch 1): **9.2 s/step, 11.0 GB**. Loss is finite
  and the scales move.
- Held-out evaluation, untrained (step 1, fireplace room): Euler 2 steps gives 7.8 dB and 4 steps 7.4 dB. The
  raw 1-spp scores 14.5 dB. This only shows the path works: with zero-init encoders the model is the
  unconditioned prior.

**Why 🟡 (blocked on GPU)**
- The configured run (40k steps at batch 8) is about 320k sample-steps. At 9.2 s per sample locally that is
  about 34 days.
- Data is also too small: 32 training frames from 3 scenes. The plan targets 20–30k frames (Infinigen plus
  more Cycles sequences).

**Remote run instructions**
1. On a CUDA box (one 80 GB GPU should fit batch 8 at 512² with checkpointing; estimated, not measured), run
   `uv sync --extra backbone`.
2. Render data: `mise run render` for more seeds and motions per scene, and the Infinigen driver
   (`python -m dags.data.infinigen --run ...`).
3. Freeze the stabilizer and cache R: `mise run train-stabilizer`, then `mise run cache-relit` over every
   bundle.
4. `mise run cache-prompt`, then `python -m dags.data.latents <all bundles>`.
5. `mise run train -- configs/train_noise.yaml --set train_bundles=[...] eval_bundles=[...]`. The run resumes
   on restart, logs to `runs/train_noise/log.json`, and evaluates held-out PSNR every 2000 steps.
6. ✅ when held-out PSNR clearly beats raw 1-spp (14.5 dB on fireplace) and OIDN (phase 7 baseline), and the
   decoded outputs visibly follow the G-buffers.

**Next:** phase 5 (relit source). The code path is already in place (`source: relit`, `z_relit` cached, linear σ
schedule at sampling). It needs the same remote run with `source: relit`.

### 2026-12-12: phases 5–8 as code and tests (full runs pending a GPU)

**Built**
- **Phase 5:** `configs/train_relit.yaml`. `dags/evaluate.py` runs non-temporal held-out evaluation (G off,
  each checkpoint with its own training source), the Euler 2/4/8 sweep, and `compare` (per-scene LPIPS/PSNR
  wins, mean/max/min ΔPSNR, pass = majority of LPIPS wins and ≥ +2 dB).
- **Phase 6:** `dags/guidance.py` provides λ(σ) = λ_max·max(0, 1 − σ/σ_max), the latent mask (validity
  min-pooled to the token grid), the motion gate, and guided Euler. Guided Euler is the Euler step plus
  (1 − σ')·λ·M ⊙ (z_prev − x̂), so λ = 0 is exactly Euler. `dags/infer.py` holds the streaming `Renderer`:
  per frame it runs the stabilizer step, R, the conditions, the source, the warped/encoded previous output and
  guided sampling. Fast motion disables P and G. It also has `factorial` (none/P/G/G+P), `sweep` (λ_max ×
  σ_max, selected by tLP with PSNR within 0.5 dB) and EXR output.
- **Phase 7:**
  - `dags/metrics/image.py` and `suite.py`: exposure gain, PSNR, SSIM/MS-SSIM, sRGB→Lab, CIEDE2000; the
    Table 2 protocol (raw and gain-corrected).
  - `dags/baselines/oidn.py` and `oidn_bpy.py`: OIDN through Blender 5's compositor Denoise node (HDR, Accurate
    prefilter, albedo and normal auxiliaries). No unvetted native wheel is needed.
  - `dags/baselines/rgbx.py`: the RGB↔X X→RGB adapter, following the authors' demo conventions (read from
    their repo). It needs `DAGS_RGBX_REPO` and a GPU.
  - `dags/table2.py`: scores every method identically and writes `docs/results.md`.
- **Phase 8:**
  - `dags/metrics/cka.py`: linear/RBF CKA, Gaussian MI from canonical correlations, and positional subspace
    removal (top-k PCs of the per-token mean over frames, [choice]).
  - `dags/metrics/disentangle.py`: HSV hue rotation, hue-response (slope), hue-match (cosine), f_depth and
    f_normal, and lazy Depth Anything V2 and DSINE adapters.
  - `dags/ablations.py`: stream, albedo, hue (lit and the albedo control), donor and cka drivers.
  - `configs/train_albedo_source.yaml` and `configs/train_no_albedo.yaml` (`drop_buffers` is now honoured in
    training).
- Shared pieces: `MockVAE` (8× box-blur round trip) lets the full renderer run on CPU in tests.
- Tests: `test_metrics.py` (14), `test_infer.py` (15), `test_evaluate.py` (5), `test_baselines.py` (8, including
  a real Blender OIDN run that checks the image isn't flipped), `test_ablations.py` (13). **150 passed** in total.

**Measured locally**
- **Table 2 on the held-out fireplace room:** see `docs/results.md`. OIDN reaches 35.86 dB, a hard bar on easy,
  slow-motion data with converged auxiliaries.
- **f_depth calibration on GT** (Depth Anything V2): plain R² gives only 0.52–0.71, because donor interiors
  explain 40–80 % of the variance. Partial R² gives 0.71/0.998/0.95. Both are reported.
- The Blender Denoise prefilter is a menu socket (`None | Fast | Accurate`). It is now set without a silent
  fallback.

**Blocked (GPU):** every row that needs a trained DAGS checkpoint (phases 4–6, the DAGS row of Table 2, and the
phase 8 model results), plus RGB↔X. The remote order is in the phase 4 entry. After training, run `mise run eval`,
`mise run infer -- sweep`, then `factorial`, `mise run infer -- render` for every held-out bundle,
`mise run table2 -- --ours outputs/infer`, and `mise run ablations -- ...`.

**Next:** data scale-up (more held-out scenes, including fast motion and glossy materials), then the remote runs.
Phase 9 (integration) waits on phase 6 as planned.

### 2026-12-13: harder held-out set, RunPod runbook

**Built**
- **Four eval-split scenes** in `configs/scenes.yaml`: Sibenik cathedral, Greg Ward's conference room and
  the "salle de bain" bathroom (checksummed downloads), plus a gloss variant of the fireplace room. A test
  enforces that no eval scene reuses training geometry.
- **New render-script setup keys:**
  - `scale`, `lights`;
  - `opaque_materials` (Blender's OBJ importer made Sibenik's stone see-through);
  - `transparent_materials` (window glass);
  - `gloss` (roughness, specular, metallic and colour overrides that keep the roughness AOV consistent);
  - `--motion-scale`.
  The material overrides are tested inside Blender.
- **Table 2:** a per-scene grid. `DAGS_HELDOUT` in `mise.toml` drives `table2`, `oidn-heldout` and
  `cache-relit`.
- **RunPod:** `docs/runpod.md` and `scripts/runpod/` (pack, about one hour of smoke and timing runs on one
  H100, cost summary). `docs/compute.md` compares GPU rental and purchase prices.

**Measured**
- **Seven held-out bundles.** Motion, convergence and warp checks are in the `docs/results.md` protocol
  table. Two GT seeds agree to 41–48 dB at the chosen spp.
- **Cathedral warp check:** it sits at 34 dB because even the noise-free albedo warps at only 34.8 dB (texture
  resampling). The motion vectors match the camera to 0.0008 px.
- **Table 2 on all seven bundles:**
  - OIDN averages 35.2 dB (33.4–36.8); harder scenes cost it only about 2 dB.
  - R's tLP rises tenfold on fast motion (0.048–0.054 against 0.004–0.010 when slow). The stabilizer, trained
    only on slow bundles, needs fast-motion training data.

**Next:** run the RunPod timing run (`docs/runpod.md`). Render fast-motion training bundles and retrain the
stabilizer on them. Then, if the timing run looks good, start the small local 256² noise-vs-relit runs or the
remote runs.

## 2026-12-13: fast-motion training bundles, stabilizer retrain

**Built**
- **Three fast-motion training bundles** (16 frames, `--motion fast`, scale 1.0, seeds 21–23):

  | Bundle | Mean motion (min–max) | EPE vs camera | GT warp (min) | Render |
  |---|---|---|---|---|
  | proc_fast | 12.1 px (4.6–17.2) | 0.0020 px | 38.79 dB (38.00) | 7 min |
  | living_room_fast | 14.1 px (7.2–18.4) | 0.0044 px | 38.83 dB (38.08) | 8 min |
  | breakfast_room_fast | 7.0 px (1.8–12.0) | 0.0024 px | 37.80 dB (37.44) | 43 min (8192 spp) |

  All pass the 35 dB warp check.
- **Stabilizer v2:** the same 4000-step recipe on all six training bundles (3 slow + 3 fast), 8.4 min on the
  M1 Max, saved to `checkpoints/stabilizer_v2.pt`. v1 (`checkpoints/stabilizer/stabilizer.pt`) is unchanged
  and is still what `cache-relit`, Table 2 and the RunPod pack use.

**Measured** (`train_stabilizer evaluate` on the seven held-out bundles, `runs/stabilizer_v2/`)

| Bundle | E_warp(R)×10³ v1 → v2 | tLP(R) v1 → v2 | tLP of facets(GT) | PSNR(R) v1 → v2 |
|---|---|---|---|---|
| fireplace_room_slow | 0.518 → 0.487 | 0.0031 → 0.0036 | 0.0027 | 23.31 → 23.30 |
| fireplace_room_fast | 1.180 → 1.142 | 0.0449 → 0.0467 | 0.0304 | 22.97 → 22.95 |
| fireplace_room_glossy_slow | 0.738 → 0.675 | 0.0083 → 0.0085 | 0.0035 | 24.66 → 24.23 |
| conference_fast | 1.242 → 1.187 | 0.0489 → 0.0514 | 0.0207 | 24.22 → 24.33 |
| salle_de_bain_slow | 0.622 → 0.571 | 0.0312 → 0.0256 | 0.0055 | 26.49 → 26.58 |
| sibenik_slow | 1.435 → 1.433 | 0.0095 → 0.0096 | 0.0109 | 19.99 → 19.94 |
| sibenik_fast | 2.649 → 2.639 | 0.0547 → 0.0547 | 0.0614 | 20.14 → 20.08 |
| **mean** | **1.198 → 1.162** | **0.0287 → 0.0286** | | **23.11 → 23.06** |

- **Fast-motion data did not fix fast-motion tLP.** v2 lowers E_warp by 3 % everywhere and passes the
  phase 3 go/no-go on the held-out set (v1 missed E_warp(R) < facets(blur(I1)) on the glossy fireplace, 0.738
  vs 0.713), but tLP is unchanged.
- **Most of the fast-motion tLP belongs to the target, not the stabilizer.** facets(GT), the representation R
  is trained to reproduce, already has tLP 0.02–0.06 on the fast bundles against 0.003–0.011 when slow; on
  Sibenik R is below it. The previous entry's reading ("needs fast-motion training data") was wrong. Remaining
  headroom is on conference_fast (R 0.051 vs target 0.021) and fireplace_room_fast, where history *raises*
  tLP (−37 % "reduction"): the recurrent blend lags at 9 px/frame past mirror reflections.
- Lowering fast-motion tLP would need a change to the facet representation (or to how it is quantized under
  motion), not more data. DAGS consumes R only as a flow source, so this mainly limits the relit arm.

**Next:** unchanged: RunPod timing run, then local 256² or remote runs. Switching the default to v2 (re-run
`cache-relit` and Table 2, re-pack) is cheap but optional given the small difference.

## 2026-12-13: local 256² noise run (M1 Max)

**Built**
- `crop` in `dags.train`: per-sample random 256×256 crops aligned to the 16-pixel latent grid, cut from the
  cached 512² latents and pixel buffers together (tested for registration), so nothing is re-encoded.
- `prompt_tokens`: keeps only a prefix of the 512 right-padded prompt tokens. The pipeline attends to all 512,
  so this slightly changes the frozen text conditioning; local runs only. Inference picks it up from the
  checkpoint's config.
- Relit cache (stabilizer v1) and VAE latents for the three fast training bundles.
- `configs/train_noise_256_local.yaml`: noise source, 6 training bundles (80 frames), batch 4, 8000 steps, no
  gradient checkpointing, 64 prompt tokens, eval on full 512² fireplace_room_slow at 4 and 8 Euler steps
  every 2000 steps.

**Measured (timing, M1 Max 64 GB)**

| Setup | s/step (batch 4) | MPS memory |
|---|---|---|
| 256² crops, 512 prompt tokens | 13.4 | 30.7 GB |
| 256² crops, 64 prompt tokens | 5.2 | 16.4 GB |

At 256² there are 256 image tokens, so the 512 padded text tokens were two-thirds of the sequence. 8000 steps
≈ 12 h plus four evals.

**Running:** `nohup caffeinate -i .venv/bin/python -m dags.train configs/train_noise_256_local.yaml`, log in
`runs/train_noise_256_local/train.out`; re-running the same command resumes from `last.pt` (saved every 250
steps).

**Result (finished 2026-12-14 00:34).** One crash at step ~2650 (macOS GPU watchdog, "Impacting Interactivity",
while the Mac was in use), which exposed a resume bug on MPS (EMA shadow left on the CPU; fixed and tested).
After the fix the run resumed from step 2500 and finished without further restarts: about 13.5 h of training
in total, at 4.3–4.6 s/step.

| Step | Train loss (mean of the 1000 steps before) | s_g / s_a mean | PSNR Euler 4 | PSNR Euler 8 |
|---|---|---|---|---|
| 2000 | 0.557 | 0.67 / 0.69 | 17.08 | 17.56 |
| 4000 | 0.521 | 0.52 / 0.70 | 19.54 | 20.16 |
| 6000 | 0.499 | 0.41 / 0.73 | 19.61 | 20.34 |
| 8000 | 0.472 | 0.36 / 0.75 | 19.49 | 20.14 |

PSNR is on the 12 full-512² fireplace_room_slow frames, tonemapped, without the Table 2 exposure-gain
correction; the 1-spp input scores 14.46 dB on the same measure.
- The pipeline trains end to end on real data: +5.7 dB over the 1-spp input at 8 Euler steps.
- Held-out PSNR plateaus after step 4000 while the training loss keeps falling: with 80 frames from three
  scenes the run is data-bound, not step-bound. More steps at this data size won't help.
- The geometry scales fall steadily (0.36) while the appearance scales rise (0.75): the model leans on the
  1-spp and albedo buffers more than on depth and normals.

## 2026-12-14: more training clips (scene variants)

**Built**
- Five training variants in `configs/scenes.yaml`, chosen from preview renders:
  - `procedural_b`, `procedural_c`: new views, plus a cool fill light and a warm area light;
  - `living_room_b`, `living_room_c`: from the far end, and a high corner view with dimmer lamps and a warm
    point light;
  - `breakfast_room_b`: the original pose with a lower, more oblique sun. The window is this room's only bright
    source, and the views tried away from it came out nearly black at 1 spp.
- Ten 16-frame clips, a slow and a fast clip per variant (seeds 31–40), with relit cache (stabilizer v1) and
  latents. Training data: 13 clips' worth of setups, 240 frames (was 80).

**Measured**

| Bundle | Mean motion (min–max) | GT warp (min) | Render |
|---|---|---|---|
| procedural_b_slow / fast | 1.7 / 14.7 px | 38.57 (37.81) / 39.41 (38.32) dB | 7 / 7 min |
| procedural_c_slow / fast | 1.8 / 13.2 px | 39.33 (37.92) / 38.54 (37.89) dB | 7 / 8 min |
| living_room_b_slow / fast | 1.1 / 9.7 px | 39.28 (38.49) / 37.89 (36.58) dB | 9 / 9 min |
| living_room_c_slow / fast | 1.1 / 7.2 px | 39.86 (39.36) / 37.85 (37.35) dB | 9 / 9 min |
| breakfast_room_b_slow / fast | 1.3 / 13.2 px | 38.80 (38.11) / 38.41 (37.98) dB | 45 / 45 min |

All ten pass the 35 dB warp check; the motion vectors match the camera to ≤ 0.012 px.

**Next:** a second local 256² run on all 16 training clips, to see whether three times the data lifts the
~20 dB held-out plateau of the first run.

## 2026-12-15: second local 256² run (240 frames)

Same recipe as the first run, on all 16 training clips. Finished 2026-12-15 04:55, about 10 h, no restarts.
PSNR as before (12 fireplace_room_slow frames at 512², no gain correction; 1 spp scores 14.46 dB).

| Step | Run 1 (80 frames): Euler 4 / 8 | Run 2 (240 frames): Euler 4 / 8 | Latent MSE (Euler 8), run 1 → run 2 |
|---|---|---|---|
| 2000 | 17.08 / 17.56 | 16.36 / 16.94 | 0.928 → 0.912 |
| 4000 | 19.54 / 20.16 | 18.00 / 18.33 | 0.737 → 0.722 |
| 6000 | 19.61 / 20.34 | 19.65 / 19.90 | 0.672 → 0.649 |
| 8000 | 19.49 / 20.14 | **19.95 / 20.15** | 0.651 → **0.630** |

- Run 2 starts slower (more varied data) but has not plateaued: +0.3 dB from step 6000 to 8000 and still
  falling latent MSE, where run 1 was flat after step 4000. At step 8000 it ties run 1 at 8 Euler steps, leads
  by 0.5 dB at 4 steps, and has the lower latent error at both.
- The training loss is noisier to compare (different data); both end near 0.47–0.48.
- The appearance scales settle very differently: s_a 0.30 (run 1: 0.75), s_g 0.39 (0.36). With more scenes the
  model leans less on the appearance buffers.
- Reading: more data removed the early plateau but 8000 steps at 256² is too short to show a clear gain in
  PSNR. Extending run 2 (it resumes from `last.pt`) is the cheap way to find out.

**Extension to 16000 steps** (resumed from step 8000; finished 2026-12-16, about 10 h, no restarts):

| Step | Euler 4 / 8 PSNR | Latent MSE (Euler 8) | Train loss |
|---|---|---|---|
| 8000 | 19.95 / 20.15 | 0.630 | 0.48 |
| 10000 | 19.81 / 19.95 | 0.594 | |
| 12000 | 19.42 / 19.60 | 0.591 | |
| 14000 | 19.83 / 20.03 | 0.587 | |
| 16000 | 19.99 / **20.19** | 0.596 | 0.41 |

- Held-out PSNR stays at 19.4–20.2 dB for twice the steps. Latent MSE improves until step 10000 and then
  holds, while the training loss keeps falling (0.48 → 0.41): the extra steps go into fitting the training set.
- Both local runs top out at about 20.2 dB, with 80 or 240 frames. Neither data nor steps is the limit of this
  setup; the likely causes are what the local recipe changed: 256² crops against 512² evaluation, the
  64-token prompt, and the noise source at 4–8 Euler steps (the paper's relit source starts much closer to
  the target).
- Both scales keep falling (s_g 0.28, s_a 0.27).

**Next:** stop local noise-source runs. The informative next experiments are a local relit-source run (same
recipe, `source: relit`) or the GPU runs at 512² with the full prompt.

## Local 256² relit-source run (2026-12-23)

Config `configs/train_relit_256_local.yaml`: run 2's recipe (16 clips, 240 frames, 256² crops, 64 prompt
tokens, batch 4, 8000 steps) with `source: relit`, so x0 is the encoded relit prior R from stabilizer v1.
Ran 2026-12-22 22:58 to about 09:30 EST, 4.5–5.0 s/step, 17.6 GB, no restarts.

| Step | Euler 2 / 4 / 8 PSNR | Latent MSE (Euler 2 / 8) |
|---|---|---|
| 2000 | 19.62 / 22.00 / 22.25 | 0.521 / 0.716 |
| 4000 | 19.38 / 21.88 / 22.62 | 0.522 / 0.704 |
| 6000 | 19.92 / 22.17 / **22.76** | 0.520 / 0.727 |
| 8000 | 19.98 / 22.12 / 22.68 | 0.520 / 0.745 |

Final train loss 0.24, s_g 0.79, s_a 1.14.

Reference points on the same 12 eval frames, from `score_relit_prior.py` in the session scratchpad:

| Input | PSNR |
|---|---|
| 1-spp input | 14.46 |
| Noise runs 1–2 (best) | 20.19 |
| Relit prior R, raw | **23.31** |
| decode(encode(R)) | 23.30 |
| decode(encode(GT)) (VAE ceiling) | 41.96 |

- The relit source beats the noise runs by about 2.5 dB (22.7 vs 20.2) and plateaus by step 6000.
- The model still ends **0.6 dB below R itself**: the flow makes the prior slightly worse instead of refining
  it. The VAE costs nothing here (the round trip of R is 23.30 dB), so the loss is in the sampled flow.
- More Euler steps help (2 → 8: +2.7 dB), but latent MSE rises with steps while PSNR rises too. Latent MSE
  is not a reliable proxy across step counts on this measure.
- Unlike the noise runs, the scales grow (s_a 1.14, s_g 0.79): with R as the start, the model leans on the
  appearance buffers.
- Reading: a refiner that loses to its own input is not yet useful. Plausible causes are the same local cuts as
  before (256² crops, 64 prompt tokens). Next checks: evaluate from a later start (sigma < 1, a partial path
  from R) to see whether a smaller correction keeps R's quality, and the 512² GPU run.
