# DAGS: paper notes

**Paper:** *DAGS: Disentangled Appearance-and-Geometry Steering of a Frozen Image DiT for
Temporally Stabilized Generative Rendering*. Mohan Kumar, Andrysiak, Pena, Tyagi and Harihara (AMD).
SIGGRAPH Asia 2026 Technical Communications. arXiv:2610.02567v1, CC-BY 4.0.
Local copy: [`../pdfs/2610.02567v1.pdf`](../pdfs/2610.02567v1.pdf).

These notes record **only what the paper states**, with section references. Choices the paper leaves
open are in [`reimplementation-plan.md`](reimplementation-plan.md).

---

## 1. Task

- **Input per frame:** a 1-spp path-traced RGB frame `I1` and ground-truth G-buffers from the same path
  tracer: albedo `A`, depth `D`, normals `N`, plus a motion field (used for warping) and roughness (used by
  the stabilizer's specular score). At test time the G-buffers are ground truth, not estimated (§2).
- **Output:** the fully lit, converged rendered frame.
- **Framing:** this is controllable generative rendering, not real-time denoising. It costs much less than
  full path tracing but is not real-time (abstract).

## 2. Architecture (Fig. 2)

| Component | Params | Trainable | Notes |
|---|---|---|---|
| FLUX.2-Klein **Base** 4B DiT | 4 B | frozen | 25 layers (double-stream and single-stream blocks) |
| Text encoder | — | frozen | fed one fixed, static prompt |
| VAE | — | frozen | |
| Geometry encoder `E_g(D, N)` | ≈4.80 M | yes | 2 stems (depth, normal) → fuse → refine |
| Appearance encoder `E_a(A, I1, R)` | ≈4.82 M | yes | 3 stems in Fig. 2 (albedo, 1-spp, relit prior) |
| Per-layer scales `s_g^(ℓ), s_a^(ℓ)` | 50 | yes | 25 layers × 2 streams |
| Recurrent lighting stabilizer | ≈0.28 M | trained first, then frozen | small recurrent U-Net |
| Temporal guidance | 0 | — | inference-only |

That is under 10 M trainable parameters in total (§1).

### 2.1 Geometry encoder (§2.1)
- Separate stems for depth and normals, then fusion and joint refinement into **token-aligned** conditioning.
- **Channel/feature dropout** during training, for robustness to missing or noisy buffers.
- Carries edges, occlusion boundaries and surface orientation. Has no Monte Carlo noise, so it adds little flicker.

### 2.2 Appearance encoder (§2.2)
- Inputs: albedo, raw 1-spp, and the relit prior `R`.
- Raw 1-spp keeps high-frequency lighting (shadows, contact darkening, highlights) that `R` smooths away.
- Only `R` is temporally stabilized. Raw 1-spp is passed through as is, so some specular flicker remains.
- Albedo supplies boundary-aligned structure cues, not relighting control (§3.1 ablation).

### 2.3 Recurrent lighting stabilizer → relit prior `R` (§2.3)
1. Demodulate: `L = log(clip(I1 ⊘ a))`, where `a` is the albedo.
2. Apply a **fixed blur**, giving a noisy illumination key.
3. A U-Net denoises each frame spatially in log space, giving `L^s_t`.
4. A recurrent gate fuses this with the warped history:

   `L̂_t = L^s_t + v·g ⊙ (W(L̂_{t−1}) − L^s_t) + δ`

   - `W`: backward warp by the G-buffer motion field
   - `v`: validity mask. Disoccluded pixels fall back to the spatial estimate.
   - `g`: learned gate. `δ`: small learned residual.
   - A **specular-motion score** computed from roughness and motion magnitude reduces how much warped
     history is used on glossy regions.
5. Remodulate: `a ⊙ exp(L̂_t)`.
6. **Facetize:** Delaunay-triangulate the result into flat colour facets. This suppresses Monte Carlo speckle
   and keeps the coarse layout. The output is `R`.
- Trained separately on demodulated lighting sequences, then frozen before encoder training.

### 2.4 Conditioning injection (§2.4)
```
c_g = E_g(D, N)          c_a = E_a(A, I1, R)          # computed once per frame
h^(ℓ) ← h^(ℓ) + s_g^(ℓ) · c_g + s_a^(ℓ) · c_a       # every one of the 25 layers
```
- Applied to **image tokens only**, in both double-stream and single-stream blocks. Text tokens are untouched.
- No attention, no token concatenation, no ControlNet-style copy of the backbone.
- The same `c_g` and `c_a` feed every layer. Only the scalars differ per layer.

### 2.5 Flow source = relit prior (§2.5, §3.3)
- Flow matching normally starts from `x0 ~ N(0, I)`. DAGS starts from **`x0 = R`** and transports to the
  target `x1`. The path is shorter and has lower conditional variance, which helps few-step ODE integration.
- The same `R` both conditions `E_a` and initializes the flow.
- Separate checkpoints per source (Table 1, left; non-temporal inference):

| x0 | PSNR↑ | MS-SSIM↑ | LPIPS↓ |
|---|---|---|---|
| Noise | 26.2 | .919 | .149 |
| Albedo | 25.6 | .912 | .151 |
| **Relit R** | **28.2** | **.933** | **.107** |

  Relit beats noise on LPIPS in 9 of 9 scenes and on PSNR in 7 of 9 (by up to +8.1 dB). Albedo as the source
  falls apart on hard, shadowed scenes (down to −5.0 dB).

### 2.6 Training-free temporal guidance (§2.6)
```
x̂ ← x̂ + λ(σ) · M ⊙ (W(x_{t−1}) − x̂)
λ(σ) = λ_max · max(0, 1 − σ/σ_max)          # applied only at low-noise steps
```
- `x̂` is the current estimate, `x_{t−1}` the previous decoded frame, `M` the valid-reprojection mask.
- `λ_max` and `σ_max` are inference hyperparameters; their values are not reported.
- Under fast camera motion, weaken or disable it, and disable `P` (the stabilizer's history).
- **Ambiguity:** §2.6 says "decoded estimate", while the Table 1 caption says "G on latents". See the plan.

## 3. Experiments

**Metrics:** PSNR, MS-SSIM, LPIPS, CIE-Lab ΔE2000, depth/normal error, `E_warp` [Lai et al. 2018], and
`tLP` [Chu et al. 2020], computed as unwarped consecutive-frame LPIPS referenced to GT.
**Data:** indoor-only training, from Anand et al. (ECCV 2026), shared privately with the authors. There are
nine evaluation scenes, held-out and out-of-distribution.

### 3.1 Stream ablation
- Geometry only: decent depth, worst colour (ΔE up to 21.5).
- Appearance only: good colour, worst geometry (depth error up to about 0.6).
- Both: best or tied MS-SSIM, LPIPS and geometry in 9 of 9 scenes; best PSNR in 8 of 9.
- Adding albedo to the appearance-only model roughly halves depth error in 7 of 9 scenes, with ΔE unchanged.

### 3.2 Disentanglement
- **Appearance sweep:** hue-rotate the lit inputs feeding the relit branch. Hue-response slope ≈0.93
  (0.89–0.99), hue-match cosine ≈0.85. Geometry error stays flat (AbsRel spread ≤0.11, normal spread ≤2.8°).
  Negative control: rotating only the albedo gives a response of about 0.
- **Geometry sweep:** keep appearance from frame `t` and swap in depth and normals from frame `t+Δ`.
  `f_depth = v_o/(v_o+v_d)`, measured with Depth Anything V2 and DSINE on the output. Values are
  0.84/0.81/0.71 on high-motion scenes, median 0.57. Colour stays fixed: ΔE spread ≤0.73.
- **Mechanistic probe:** CKA, RBF-CKA and Gaussian MI between residual embeddings. After the positional
  subspace is removed, cross-branch CKA is ≤0.32, against 0.95–0.99 within a branch.

### 3.4 Temporal ablation (relit-flow model; Table 1, right)
| Arm | E_warp↓ | tLP↓ |
|---|---|---|
| none | 3.42 | .0115 |
| P (stabilizer) | 2.74 | .0068 |
| G (guidance) | 2.84 | .0080 |
| **G+P** | **2.52** | **.0053** |

### 3.5 Baselines (Table 2; per-frame exposure gain applied before reconstruction metrics)
| Method | PSNR↑ | MS-SSIM↑ | LPIPS↓ | tLP↓ | E_warp↓ |
|---|---|---|---|---|---|
| raw 1-spp | 13.70 | — | — | — | — |
| OIDN | 21.23 | .8159 | .2219 | .0285 | 3.17 |
| RGB↔X | 19.70 | .7028 | .3200 | .0427 | 9.14 |
| DAGS per-frame | 29.79 | .9363 | .1042 | .0115 | 3.42 |
| DAGS G+P | 29.39 | .9359 | .1114 | .0053 | 2.52 |

## 4. Stated limitations (§4)
1. Indoor-only training data, so fidelity drops out of distribution.
2. Specular and high-frequency flicker remains, because raw 1-spp is not stabilized.
3. Reprojection fails under fast camera motion. The stabilizer then has to be disabled.

## 5. Not reported in the paper
Training data size, resolution, optimizer, learning rate, step count, batch size, number of sampling steps,
whether CFG is used, the prompt text, encoder layer widths, U-Net layout, blur kernel, facet point
selection, `λ_max` and `σ_max`, the tonemapping and normalization of HDR inputs, and the motion-vector
convention. No code or weights have been released.
