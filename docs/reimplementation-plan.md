# DAGS: reimplementation plan

This is the plan for reproducing DAGS (arXiv:2610.02567) from the paper alone, since no code or weights are
released. What the paper itself says is summarized in [`paper-notes.md`](paper-notes.md). Each decision
below is tagged:

- **[paper]**: stated in the paper
- **[choice]**: our decision where the paper is silent, with the reason
- **[verify]**: a fact about third-party software to confirm against the installed version before relying on it

---

## 0. Strategy in one paragraph

Build the system **bottom-up and in the order the paper trains it**: first the data, then the lighting
stabilizer and facetizer that produce `R`, then the two encoders injecting into a frozen
FLUX.2-Klein-Base-4B, trained first from a **noise source** (sanity baseline) and then from the **relit-prior
source** (the paper's best model), then inference-time temporal guidance, and finally the evaluation and
ablations of Tables 1–2. Every stage has a go/no-go check, so a failure is caught in the stage that caused
it. The largest risk is the **dataset**: the paper's data (Anand et al. 2026) is private, so we render our own
with **Blender Cycles** plus procedural indoor scenes (Infinigen Indoors). The second-largest risk is
**backbone plumbing**, meaning hooking the injection into the diffusers FLUX.2 transformer correctly, so a
tiny mock backbone is built first to test against.

---

## 1. Environment and hardware

| Need | Recommendation |
|---|---|
| Training | One GPU with ≥48 GB (A6000/L40S/MI210 or better). 24 GB is possible at 512² with gradient checkpointing and an 8-bit or offloaded text encoder. The authors are at AMD, so ROCm should work. |
| Data generation | Blender 4.x / Cycles. This can run on the Mac (Metal) or on a render box. |
| Dev and unit tests | The Mac (MPS/CPU) with the mock backbone (§4.5). Do not train the 4B model on MPS. |
| Python | 3.11+, `torch`, `diffusers` (main branch: `Flux2KleinPipeline`) [verify], `transformers`, `accelerate`, `scipy`, `kornia`, `lpips`, `pytorch-msssim`, `colour-science` or `scikit-image` (ΔE2000), `OpenEXR`/`imageio` |
| Tooling | **nix + mise** (see §1.1) |

### 1.1 Languages and tooling

**Python for the paper; Rust for performance work.**

- **Python** covers everything that models the paper: encoders, injection hooks, stabilizer U-Net, flow
  objective and sampler, temporal guidance, training and inference loops, metrics glue, and the Blender
  render scripts (`bpy`).
- **Rust** covers CPU-bound, data-heavy work outside the autograd graph. It is exposed to Python as one
  extension crate (`dags-rs`, built with PyO3 + maturin, numpy arrays in and out). Candidates, in priority
  order:
  1. **EXR ingest and dataset packing:** read multi-layer EXRs (`exr` crate), apply the clamp, tonemap and
     depth normalization, and write packed training shards. Parallel with `rayon`.
  2. **Facetization:** Delaunay triangulation (`spade` or `delaunator`), the pixel→triangle map, and
     per-facet means. This matters for v2 edge-adaptive points, which re-triangulate every frame.
  3. **Offline sequence metrics:** batch `E_warp`, validity masks and exposure gains over thousands of frames
     (LPIPS stays in Python/torch).
  4. **Motion-vector validation and warping** for the phase 2 data checks.

  Rule: write a Python reference version first, then port to Rust only when profiling shows it is a
  bottleneck. Keep the Python version as the test oracle (`pytest` compares the two).
- **nix** (`flake.nix`) provides the system toolchain: Python 3.11+, `uv`, a Rust toolchain (via
  `rust-overlay` or fenix), `maturin`, OpenEXR, and Blender for data generation. The `.envrc` contains only
  `use flake` (nix-direnv). **Do not** use mise's direnv integration.
- **mise** (`mise.toml`) holds environment variables in `[env]` (e.g. `HF_HOME`, `DAGS_DATA_ROOT`,
  `PYTORCH_ENABLE_MPS_FALLBACK`) and the task runner (`mise run render`, `train-stabilizer`, `train`,
  `eval`, `build-rs`, `test`).
- Python dependencies are in a `uv`-managed project `.venv` (`pyproject.toml` + `uv.lock`). Always run tools
  through it (`.venv/bin/python -m pytest`, `ruff`). The Rust crate lives in `rust/dags-rs/` and is built into
  the same venv with `maturin develop --release`.
- CUDA/ROCm PyTorch wheels on the training box come from uv indexes, not nix. Nix covers the dev shell and
  the data tooling.

## 2. Backbone facts to pin down first [verified in phase 1: see `configs/backbone.yaml`]

Read these from `black-forest-labs/FLUX.2-klein-base-4B` (`transformer/config.json`, `vae/config.json`, and
the diffusers source) and record them in `configs/backbone.yaml`:

1. **Block counts:** double-stream (`num_layers`) plus single-stream (`num_single_layers`). The total must
   be **25** [paper]. If it is not, the paper may count differently: stop and resolve this first.
2. **Hidden size** `d_model`: the encoders' output width.
3. **Latent geometry:** VAE latent channels, VAE downsample factor, and transformer patch size. Together these
   give the token grid `H/k × W/k`. The encoders must output exactly that grid.
4. **Block forward signatures:** whether single-stream blocks receive image and text tokens separately or
   concatenated, and in which order (text first, then image, in FLUX-1). This decides how image tokens are
   sliced for injection.
5. **Scheduler convention:** in diffusers FLUX, `x_σ = (1−σ)·x_data + σ·noise` and the model predicts
   `v = noise − x_data`, with σ=1 as the source. Also check the timestep scaling and whether the base model
   applies resolution-dependent shift (`mu`).
6. Use the **Base** (non-distilled) checkpoint, not the step-distilled `FLUX.2-klein-4B` [paper, Fig. 2].

## 3. Data (largest risk)

### 3.1 What each frame needs
| Buffer | Blender Cycles source | Used by |
|---|---|---|
| `I1`: 1-spp RGB (HDR) | render with `samples=1`, **seed varied per frame** (`use_animated_seed`), denoising off | E_a, stabilizer |
| `GT`: converged RGB | same frame at ~2–4k spp, **no denoiser** (keeps the OIDN baseline fair) | loss, metrics |
| `A`: albedo | Denoising Albedo pass (what OIDN uses) [verified phase 2] | E_a, demodulation, facets |
| `D`: depth | `Depth` pass: planar view-z, 1e10 on misses (bundle: +inf) [verified phase 2] | E_g, warp validity |
| `N`: normals | `Normal` pass: world space, averaged over samples; rotated to OpenCV camera space, renormalized | E_g, warp validity |
| Motion | `Vector` pass, motion blur off. **Verified phase 2:** `XY` = `p_{t−1} − p_t` in pixels with +Y up, so bundle motion = (−X, +Y); matches camera reprojection to <0.001 px | W(·) |
| Roughness | VALUE AOV `roughness` wired from each Principled BSDF's roughness input (or its link); 1.0 for non-Principled materials | specular-motion score |

Auxiliary buffers come from the converged render (anti-aliased, noise-free), not from the 1-spp one.
In Blender 5.x, multilayer EXR output is selected with `image_settings.media_type = 'MULTI_LAYER_IMAGE'`.

Write every sequence as a **`dags-frame-bundle` v1** (multi-layer EXR per frame plus `bundle.json` and `camera.json`, with normalized conventions). See [`integration.md`](integration.md) §1.1. The same contract is used by the Vork and tet-cage producers, so every loader in this repo reads bundles only.

### 3.2 Scenes and motion
- **Training:** indoor only, matching the paper. Infinigen Indoors (procedural, Blender-native, any number
  of scenes) plus freely licensed interiors (Blender demo files, Bistro interior, Sponza, BlendSwap CC-0/CC-BY).
- **Evaluation:** **nine held-out scenes** to mirror the paper. Include some out-of-distribution ones and cover
  the motion regimes the paper separates: static, slow camera, moving objects in an interior, fast camera.
- **Sequences:** 16–64 frames each, with procedurally animated camera splines. Stabilizer training needs
  sequences; DiT training can sample single frames.
- **Size target [choice]:** about 50–100 training scenes × 10 sequences × 32 frames, roughly 20–30k frames at
  512². Scale up if PSNR on held-out scenes plateaus too early.

### 3.3 Normalization [choice]
- **HDR → model space:** apply one fixed tonemap to `GT`, `I1` and `R` before the VAE: exposure, then
  `x/(1+x)` or a fixed ACES-like curve, then sRGB OETF, then [−1, 1]. The paper's per-frame exposure gain at
  evaluation suggests the targets are LDR. Keep the transform invertible and identical for all inputs.
- Depth: `log(D)`, normalized per frame to [−1, 1]. Normals: camera-space, already in [−1, 1]. Albedo: sRGB, [−1, 1].
- `I1` gets heavy fireflies at 1 spp, so clamp it before tonemapping (e.g. at the 99.9th percentile per frame).

## 4. Components

Proposed package layout:
```
dags/
  data/        bundle.py (frame-bundle reader/writer), exr_io.py, dataset.py (frames, sequences, cached latents)
  producers/   cycles.py (bpy), vork.py (CLI adapter); tetcage.py later (see integration.md)
  warp.py      backward warp, validity mask (depth/normal consistency), specular score
  stabilizer/  unet.py (≈0.28M), recurrent.py, facetize.py, train_stabilizer.py
  encoders.py  GeometryEncoder (≈4.80M), AppearanceEncoder (≈4.82M)
  inject.py    per-layer scales + hooks into the FLUX.2 transformer
  flow.py      source construction, training loss, few-step sampler, temporal guidance
  metrics/     psnr, msssim, lpips, deltaE2000, ewarp, tlp, exposure_gain, f_depth, hue metrics, cka
  baselines/   oidn.py, rgbx.py
  train.py     encoder training
  infer.py     streaming inference (stabilizer state + guidance)
tests/         mock-backbone tests, warp/facet tests, metric tests against known values
configs/       backbone.yaml, data.yaml, train_*.yaml
schemas/       frame-bundle.schema.json
rust/dags-rs/  PyO3 extension: EXR packing, facetization, batch temporal metrics (see §1.1)
flake.nix      dev shell (python, uv, rust, maturin, openexr, blender); .envrc = `use flake`
mise.toml      [env] vars + tasks
pyproject.toml uv-managed Python project
```

### 4.1 Warping and validity (`warp.py`)
- `W(x)`: backward warp `x_{t−1}` into frame `t` with the motion vectors (`grid_sample`, bilinear, border clamp).
- `v` / `M`: valid if the warped depth matches the current depth (relative tolerance of about 1–2%) **and**
  the warped normal agrees with the current one (cosine > 0.9), and the sample lies inside the frame. [choice]
- Specular-motion score [choice]: `s_spec = (1 − roughness)^p · clamp(|motion|/m0, 0, 1)`. History weight
  becomes `v·g·(1 − s_spec)`.

### 4.2 Recurrent lighting stabilizer (`stabilizer/`) [paper structure, choice details]
- `L = log(clamp(I1/(a+ε), 1e-3, 1e3))`, computed per channel.
- Fixed blur: a Gaussian with σ≈1.5 px, not learned.
- U-Net with about 0.28 M parameters: 3 levels at widths 16/32/64. Input: blurred `L` plus albedo, normal and
  depth as guides. Output: `L^s_t`, gate logits `g` (sigmoid), and residual `δ` (tanh-scaled, small).
- Recurrence follows the paper's equation, with `v` and `s_spec` as above.
- **Training:** sequences of 8 frames with full backpropagation through time. The target is
  `log(GT/(a+ε))`. Loss: L1 in log space, plus a temporal term
  `‖M ⊙ (L̂_t − W(L̂_{t−1})) − M ⊙ (L*_t − W(L*_{t−1}))‖₁`.
  Then freeze the stabilizer and **precompute `R` for the whole dataset**.
- **As built (phase 3):** the blur runs on demodulated linear radiance before the log (1-spp zeros would bias
  a log-space blur). The U-Net also receives `W(L̂_{t−1})` and `h = v·(1 − s_spec)` so the gate can see the
  history; it has a 56-wide bottleneck and 287,127 parameters. Results are in `docs/progress.md`.

### 4.3 Facetization (`stabilizer/facetize.py`) [choice]
The paper says only "Delaunay-triangulates into flat colour facets". The point layout is the decision that
matters, because points that move every frame cause flicker.
- **v1 (recommended):** a **fixed jittered screen-space grid** with spacing of about 8–12 px (Fig. 1 shows
  small facets), the same for every frame. Triangulate once with `scipy.spatial.Delaunay` and precompute a
  pixel→triangle id map (`find_simplex`). Facetizing is then a GPU scatter-mean of `a⊙exp(L̂_t)` per
  triangle: fast and temporally stable.
- **v2 (ablation):** add points on G-buffer discontinuities (depth and normal edges) so facets follow
  silhouettes. Re-triangulate per frame.
- Facet colour: the mean over the facet (robust to speckle).
- **Measured (phase 3):** with v1 at 10 px, facetizing the *converged GT* already costs about 24–26 dB PSNR
  and sets a tLP floor of about 0.003–0.017, because the screen-fixed facets do not move with the content.
  R reaches that floor, so v2 (geometry-aligned points) is the lever for any further temporal gain.

### 4.4 Encoders (`encoders.py`) [paper structure, choice widths]
- **Output:** a tensor of shape `(B, n_img_tokens, d_model)` laid out on the token grid from §2.
- **Geometry encoder:** stems `D(1ch)` and `N(3ch)`, each `conv3×3 s2` → 32 → 64 (GroupNorm + SiLU). Concatenate,
  then a fused trunk of strided residual blocks 128 → 256 → 384 down to the token stride, then `1×1` to
  `d_model`. Tune the widths until `sum(p.numel())` ≈ 4.80 M.
- **Appearance encoder:** the same pattern with three stems: `A(3)`, `I1(3)`, `R(3)`. Target ≈ 4.82 M.
- **Dropout [paper]:** while training, zero a whole input buffer with p≈0.1 per stem, plus `Dropout2d` (about
  0.1) on features.
- **Initialization [choice]:** **zero-initialize the final `1×1` projection**, so the model starts at the frozen
  prior, and initialize the per-layer scales `s = 1`. If both were zero, gradients would never flow.
- Add a learnable 2D positional embedding? **No:** the backbone's RoPE already supplies position, and the
  paper's CKA probe shows the shared positional subspace dominates anyway.

### 4.5 Injection (`inject.py`) [paper]
- 50 scalars: `s_g, s_a ∈ ℝ^25`.
- Register a `forward_pre_hook` (with kwargs) on each of the 25 transformer blocks that adds
  `s_g[ℓ]·c_g + s_a[ℓ]·c_a` to **image tokens only**:
  - double-stream blocks: add to the `hidden_states` argument (the image stream)
  - single-stream blocks: if the stream is concatenated, add to the image slice `[:, n_txt:]`; otherwise add
    to `hidden_states` [verify, §2.4 of this plan]
- `c_g` and `c_a` are computed **once per denoising call per frame** and reused across all ODE steps (the
  conditions do not depend on σ).
- Freeze everything in the pipeline: `requires_grad_(False)` on the transformer, VAE and text encoder.
  Enable gradient checkpointing on the transformer: the backbone is frozen, but gradients still pass
  through it to reach earlier injections.
- **Mock backbone for tests:** a 25-block toy MMDiT (d=64) with the same block interface, so hook placement,
  slicing, the frozen/trainable split and the zero-init identity (output equals the frozen output at step 0)
  can be unit-tested on CPU.
- **Learned in phase 4:** for *training* checks the mock must be steerable. A random frozen mock with large
  timestep modulation and a LayerNorm → random projection cannot be driven to velocity targets by any
  residual. The mock now uses a small adaLN init and an orthogonal output projection (gain 2), and overfit
  tests use dim ≥ 128 (the latent channel count).

### 4.6 Text conditioning [paper: static prompt]
- Use one fixed prompt [choice: e.g. `"a photorealistic path-traced render of an interior scene"`]. Encode it
  **once**, cache the embeddings to disk, and unload the text encoder. This saves several GB of VRAM.
- **No CFG** [choice]: the prompt is constant and conditioning comes through the residuals, so use guidance
  scale 1 (a single forward pass per step). Try CFG later as an ablation only.

### 4.7 Flow-matching objective with the relit source (`flow.py`)
Written in the diffusers convention (σ=1 is the source):
```
z1  = encode_image(tonemap(GT))      # target, precomputed; BN-normalized patchified latents (phase 1)
zR  = encode_image(tonemap(R))       # source, precomputed; see dags.backbone.flux2.encode_image
σ   ~ logit-normal (or the shifted schedule the base model was trained with) [choice]
x_σ = (1−σ)·z1 + σ·zR
v*  = zR − z1
loss = ‖ DiT(x_σ, σ; text, c_g, c_a) − v* ‖²         # only encoders + scales receive gradients
```
- **Noise-source baseline:** replace `zR` with `ε ~ N(0, I)`. This is the paper's "Noise" row and the first
  model to train (§5, phase 3).
- **Optional source jitter [choice, ablation]:** `zR + τ·ε` with a small τ, if the deterministic source causes
  mode collapse or overly sharp sensitivity to errors in `R`.
- **Sampler:** Euler from σ=1 (at `zR`) to σ=0 in a few steps. Sweep 2/4/8 steps; the paper says only
  "few-step". Decode with the VAE and invert the tonemap.
- **Optimizer [choice]:** AdamW, lr 1e-4 for the encoders and 1e-3 for the scales, no weight decay on the
  scales, bf16 autocast, batch 8–16 at 512², about 30–60k steps. Use an EMA of the encoder weights.

### 4.8 Training-free temporal guidance (`flow.py`)
The paper is ambiguous about pixel versus latent space (see paper notes). Recommended implementation, which
works in latent space and stays cheap:
1. After frame `t−1` is finished, warp its **decoded RGB** into frame `t` with `W`. Encode it once:
   `z_prev = VAE.enc(W(x_{t−1}))`. Downsample `M` to the latent grid (min-pool, so invalid regions are
   conservative).
2. At each Euler step with σ < σ_max: form the clean estimate `x̂ = x_σ − σ·v`, apply
   `x̂ ← x̂ + λ(σ)·M ⊙ (z_prev − x̂)`, rebuild `x_σ = (1−σ)·x̂ + σ·zR`, and continue.
3. Defaults to sweep: `λ_max ∈ {0.1, 0.25, 0.5}`, `σ_max ∈ {0.3, 0.5, 0.7}`. Choose them on a validation
   sequence by `tLP`, with PSNR constrained to fall by at most 0.5 dB.
- Ablation: apply the same guidance in pixel space (decode `x̂`, blend, re-encode) at extra cost.
- **Motion gating [paper]:** when mean `|motion|` exceeds a threshold or the valid fraction of `M` is below
  about 50%, disable the stabilizer history and use low λ or none.

### 4.9 Streaming inference (`infer.py`)
For each frame: warp the stabilizer state, compute `L̂_t` and facetize to get `R`; run the encoders once;
encode `zR`; run a few Euler steps with guidance; decode; keep the output and `L̂_t` for the next frame.

## 5. Phases and go/no-go checks

| # | Phase | Deliverable | Go/no-go |
|---|---|---|---|
| 0 | Scaffolding | package, configs, mock backbone, unit tests | Zero-init identity holds. Hooks touch image tokens only. Exactly 25 hooks. |
| 1 | Backbone facts | `configs/backbone.yaml` from §2 | 25 blocks confirmed; token grid and `d_model` known; vanilla T2I sample runs |
| 2 | Data | Blender render script, 2–3 scenes end to end, then scale | Warp test: `W(GT_{t−1})` vs `GT_t` on valid pixels has PSNR > 35 dB (checks the motion-vector convention) |
| 3 | Stabilizer + facets | trained stabilizer, cached `R` | `R` has lower `E_warp` than per-frame facets of blurred `I1`; with history on, `tLP(R)` drops by about 40% (cf. P ablation) |
| 4 | Encoders, noise source | checkpoint "noise" | Clearly beats raw 1-spp and OIDN on held-out PSNR. Outputs follow the G-buffers. |
| 5 | Encoders, relit source | checkpoint "relit" (main model) | Beats "noise" on LPIPS in most scenes, ≈+2 dB mean PSNR (paper: 26.2 → 28.2) |
| 6 | Temporal guidance | `infer.py` with P/G switches | Factorial none/P/G/G+P shows additive `tLP` drops (paper: .0115 → .0053) |
| 7 | Baselines + Table 2 | OIDN, RGB↔X runs, metric tables | Same inputs, same GT, same exposure-gain protocol |
| 8 | Ablations + disentanglement | stream ablation, albedo ablation, albedo-source flow, hue and donor sweeps, CKA | Qualitative match to §3.1–3.2 trends |
| 9 | Integration (I1–I4) | frame-bundle schema, Vork and tet-cage producers, `dags finish` CLI, shot-pipeline finisher | See [`integration.md`](integration.md) §5 |

Phases 2 and 0–1 can run in parallel. Do not start phase 4 until phases 1–3 pass. Phase 9's I1 (bundle schema and producers) is built during phase 2. The rest of phase 9 waits for phase 6.

## 6. Evaluation details (`metrics/`)
- **Exposure gain [paper, Table 2]:** before reconstruction metrics, scale each output frame by the
  least-squares scalar `k = ⟨o,g⟩/⟨o,o⟩` against GT, in linear space. Report raw numbers too.
- **PSNR / MS-SSIM / LPIPS (AlexNet)** on tonemapped sRGB in [0, 1]. **ΔE2000** in CIE-Lab, as a mean.
- **E_warp [Lai 2018]:** `mean over t of ‖M_t ⊙ (o_t − W(o_{t−1}))‖²` over valid pixels. Use G-buffer motion,
  not estimated optical flow. Report in the same units for all methods (the paper's values look like ×10⁻³ or
  similar scaling [verify on a baseline]).
- **tLP [Chu 2020]:** `mean over t of |LPIPS(o_t, o_{t−1}) − LPIPS(g_t, g_{t−1})|`, unwarped and referenced to GT.
- **Disentanglement:** hue rotation in HSV on the lit inputs that feed `R`. Hue-response is the regression
  slope of output versus GT local hue shift; hue-match is the per-pixel cosine of hue angles. The donor sweep
  scores `f_depth` with Depth Anything V2 (relative depth, scale- and shift-aligned) and DSINE normals.
- **Baselines:** OIDN with albedo and normal auxiliaries on the 1-spp HDR, via `oidn` Python bindings or
  Blender's compositor Denoise node. RGB↔X X→RGB from the authors' repo, fed the same G-buffers, with
  irradiance from `R`.

## 7. Main risks and mitigations
| Risk | Mitigation |
|---|---|
| Private dataset; our renders differ in quality, scale or distribution | Infinigen for scale; report our own numbers and compare *trends* (relit > noise, G+P additive) rather than absolute dB |
| Diffusers FLUX.2 internals change | Pin the diffusers commit; hook via `forward_pre_hook`, not monkey-patching; mock-backbone tests catch regressions |
| A frozen backbone cannot learn a non-Gaussian source through residuals alone | Phase 4 (noise source) isolates conditioning from source change. If phase 5 underperforms, try source jitter τ, more steps, or a σ-shift sweep. |
| Wrong motion-vector convention (sign, pixel vs NDC units, prev vs next) | Phase 2 warp-PSNR check before anything consumes motion |
| Facets flicker | Fixed point layout (v1); measure `tLP(R)` directly |
| Memory: backprop through a 4B DiT | bf16, gradient checkpointing, cached text embeddings and latents, 512² first |
| HDR / tonemap mismatch hurts the VAE | One shared invertible tonemap; check VAE round-trip PSNR on GT (≥30 dB expected) |

## 8. Open questions to settle by experiment
1. Euler step count, and whether the base model's resolution shift helps with the relit source.
2. Guidance in latent or pixel space (the paper is ambiguous).
3. Facet density, and fixed versus edge-adaptive points.
4. Whether the "1 2" glyphs in Fig. 2's scale boxes mean separate scale sets for double-stream and
   single-stream blocks. The text says 25×2 scalars, so we follow the text.
5. Whether injecting at block *input* (our choice) or *output* matters.
