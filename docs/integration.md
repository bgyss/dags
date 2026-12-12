# Integration direction: render backends, tet cages and shot pipelines

DAGS is a *finisher*: it turns a cheap 1-spp frame plus G-buffers into a converged-looking frame. This doc
describes how to build it so the same finisher can sit behind several render backends and inside an
external, agent-driven shot pipeline, without coupling the paper reimplementation to any of them.

Status: design direction. Nothing here blocks phases 0–8 of the
[reimplementation plan](reimplementation-plan.md). It changes **how** phases 2, 6 and 7 are built, so
integration later costs little.

---

## 1. Principle: a frame-bundle contract, not engine bindings

Every producer (a path tracer) and every consumer (DAGS training, DAGS inference, metrics, a shot pipeline)
talks through one versioned, on-disk **frame bundle**. DAGS never links against a renderer. Renderers run
as separate processes and write bundles; DAGS reads bundles and writes a finished frame next to them.

```
 producer (separate process)                   DAGS (Python)                  consumer
┌─────────────────────────────┐   bundle   ┌───────────────────────┐   ┌──────────────────────┐
│ Blender/Cycles  (bpy)       │──────────▶ │ stabilizer → R        │──▶│ training / metrics   │
│ Vork            (CLI, EXR)  │──────────▶ │ encoders + frozen DiT │──▶│ shot pipeline preview│
│ Cycles + tet cages (fork)   │──────────▶ │ temporal guidance     │   │ editor viewport      │
└─────────────────────────────┘            └───────────────────────┘   └──────────────────────┘
```

Why this way:
- It matches how the shot pipeline already runs Vork: as a separate process with a file boundary.
- Vork's license forbids distributing a modified Vork or offering it as a hosted render service, so DAGS
  must **not** vendor, patch or wrap Vork. It only reads what a user-installed Vork writes.
- Producers can be swapped and compared (Cycles vs Vork vs tet-cage Cycles) on identical scenes, which
  feeds directly into evaluation (phase 7).

### 1.1 `dags-frame-bundle` v1 (to define in `schemas/frame-bundle.schema.json`)

One directory per sequence:

```
seq/
  bundle.json            # schema version, producer {name, version, settings}, resolution, fps,
                         # colour space, depth unit, normal space, motion convention, frame list
  camera.json            # per-frame intrinsics + world→camera (for reprojection checks)
  frames/000000.exr      # multi-layer EXR, float32 linear, one per frame
  reference/000000.exr   # optional converged GT (training / eval only)
  dags/000000.exr        # written by DAGS: finished frame (+ optional R, M layers for debugging)
```

Required EXR layers, with names normalized by each producer adapter:

| Layer | Meaning | Normalized convention |
|---|---|---|
| `rgb_1spp.R/G/B` | 1-sample path-traced radiance | scene-linear, no denoise, per-frame seed |
| `albedo.R/G/B` | first-hit diffuse albedo | linear |
| `depth.Z` | view-axis distance | metres, background = +inf flag in `bundle.json` |
| `normal.X/Y/Z` | shading normal | **camera space**, unit length |
| `motion.X/Y` | screen-space motion | **pixels, current − previous, +Y down** (Vork's native convention) |
| `roughness.X` | specular roughness | 0..1 (for the stabilizer's specular-motion score) |
| `object_id.X` | optional | int, for disocclusion debugging |

Every adapter must pass the phase 2 warp check (PSNR of `W(GT_{t−1})` vs `GT_t` on valid pixels > 35 dB).
That check is what proves an adapter's motion and normal conventions are right.

The bundle reader lives in Python first (`dags/data/bundle.py`). If a Rust shot pipeline needs to read or
write bundles, the reader is ported to `rust/dags-rs` as a standalone crate (no PyO3 dependency for that
part), following the repo's Python-reference-first rule.

## 2. Producers

### 2.1 Blender Cycles (baseline: phase 2 as planned)
Used for the paper reproduction. A `bpy` adapter writes the bundle directly.

### 2.2 Vork (agent-driven renders)
Vork already emits almost everything a bundle needs. From `vork help outputs` / `vork help profiles`,
checked against the vork checkout:
- **1-spp:** `--profile std/path --set samples=1 --set denoise=false --set seed=<frame>`.
  Use `std/path` only: draft and final use approximate GI that omits paths, so they cannot be the noisy
  estimate of the same converged image.
- **Reference:** `std/path` with high `samples` (up to 4096) and denoising off. Note: `std/path` has a
  finite depth and budget, so this reference is "converged Vork", not unbiased ground truth. Record this in
  `bundle.json`.
- **EXR channels:** `Z` (metres), `view_normal.X/Y/Z`, `motion.X/Y` (pixels, +Y down, current − previous),
  `object_index`, plus custom AOVs.
- **Albedo and roughness** are not built-in channels. Write them as AOVs from an `aov()` program
  (`write_aov`) bound to the material's `base_color` and `specular_roughness`. [verify] that an AOV program
  can be attached without replacing the default OpenPBR surface (a custom surface switches the whole scene
  to the older one-hit GI, per `vork help profiles`).
- Adapter: a Python script that runs the `vork` CLI twice per sequence (1-spp pass and reference pass),
  then renames layers into bundle form. The Vork executable comes from `PATH` or `DAGS_VORK`, never from
  this repo.
- **Rendering at scale:** Vork renders on Vulkan GPUs with ray queries (Linux NVIDIA/AMD) and on Apple
  Silicon, so the same producer can generate training data on the training box.

### 2.3 Cycles with tet cages (animated and massive geometry)
The tet-cage work (public: `bgyss/ray-tracing-tet-cage`, plus a Cycles fork) makes ray tracing of large
amounts of animated geometry cheaper: static per-tet BLASes plus per-frame affine instances. Two uses for
DAGS:
1. **Dynamic training and eval data.** The paper trained on indoor scenes with mostly camera motion, and
   names motion-regime dependence as a limitation (§4 iii). Tet-caged skinned characters and crowds give
   sequences with heavy deformation and disocclusion: the hardest case for the stabilizer and temporal
   guidance. Add them as a separate eval split ("deforming") rather than mixing them into training first.
2. **Exact G-buffers on big scenes, with DAGS as the finisher.** The tracer supplies the 1-spp frame plus
   depth, normals and motion for scenes too large to path-trace to convergence interactively. DAGS finishes
   the frame.
- **Correction to keep in mind:** the tet-cage CPU **oracle** checks ray–geometry hits (watertightness,
  correctness of clipped geometry). It is **not** a lighting path tracer. It can serve as ground truth for
  the *geometry* layers (depth, normal, object IDs, and motion from cage deformation), but lighting GT still
  has to come from a converged path tracer (Cycles or `std/path`) on the same scene. The oracle is also
  brute force today and needs a BVH before it can check production-size frames.
- **Motion vectors for deforming geometry** must come from the cage deformation (previous-frame positions
  per micro-triangle), not from object transforms alone. The phase 2 warp check on a deforming sequence is
  the acceptance test for this adapter.

## 3. Consumers

### 3.1 Shot-pipeline preview finisher
An agent-operated shot pipeline (shot document → geometry → Vork scene → render) can add DAGS as an
**optional finisher stage**:

```
shot → prepare → vork (std/path, 1 spp + AOVs → bundle) → dags finish → preview.png
                └─ vork (std/path, N spp)  → final / reference
```
- Preview quality for agents to look at and revise against, at far below the cost of a converged render.
  The final render stays a real path trace.
- Interface: the pipeline writes a bundle and runs `dags finish <bundle> [--temporal]` as a separate
  process; DAGS writes `dags/*.exr` plus a PNG. Exit codes and a `dags.json` report (timings, model
  checkpoint hash, warnings such as "reprojection validity < 50%, temporal guidance disabled") make it
  scriptable.
- The pipeline can keep its own pixel-comparison tests: DAGS output vs the converged reference on fixture
  shots gives a regression gate (PSNR/LPIPS thresholds) for model updates.

### 3.2 Interactive editor preview (later)
An agent-driven editor needs fast previews more than fast finals. A DAGS finisher fed from the viewport's
own buffers fits that role. It needs a few-step or distilled sampler and a persistent streaming state (the
stabilizer history), and **must label its output as a learned preview**, because it can hallucinate.
Anything that has to be correct (geometry, verified properties) comes from the real geometry pipeline, not
the finisher.

### 3.3 USD / Hydra (idea, not planned)
A Hydra render delegate that wraps a path-tracing delegate (e.g. Cycles' Hydra delegate) for AOVs and runs
DAGS as a post stage would be a clean demo for DCC users. Not shipping anywhere that we know of. Revisit
after §3.1 works.

## 4. What this changes in the plan now

| Plan area | Change |
|---|---|
| §3 Data | The Blender script writes `dags-frame-bundle` v1, not ad hoc EXRs. `dags/data/bundle.py` is the only loader. |
| §4 layout | Add `schemas/frame-bundle.schema.json`, `dags/data/bundle.py`, `dags/producers/{cycles,vork}.py`. Add `dags/producers/tetcage.py` later. |
| §4.1 warp | Uses the bundle's normalized motion convention (current − previous, pixels, +Y down). |
| §4.9 inference | `infer.py` gains `dags finish <bundle>`, which writes `dags/` and `dags.json`. |
| Phase 2 | Acceptance also requires the Vork adapter to pass the warp check on one fixture sequence (when Vork is installed; otherwise 🟡). |
| Phase 7 | Add a producer-swap eval: the same scenes from Cycles and Vork, DAGS trained on one and tested on the other (domain-gap measurement). |
| New phase 9 | Integration milestones I1–I4 below. They run after phase 6 (a working streaming finisher) exists. |

## 5. Integration milestones (phase 9)

| # | Milestone | Go/no-go |
|---|---|---|
| I1 | Bundle schema v1 + Python reader/writer + Cycles and Vork producers | Both producers pass the warp check; the schema validates every fixture bundle |
| I2 | `dags finish` CLI + `dags.json` report | Runs on a Vork fixture bundle; output PSNR vs the Vork reference beats OIDN on the same 1-spp input |
| I3 | Tet-cage producer + "deforming" eval split | Warp check passes on a skinned character sequence; Table 1 temporal arms reported on the deforming split |
| I4 | Shot-pipeline finisher stage (implemented in the pipeline's own repo) | A fixture shot renders preview → DAGS → PNG end to end; regression thresholds recorded |

## 6. Constraints to respect

- **Licenses:** Vork is source-available, not open source: use the unmodified binary as a separate process,
  and never redistribute it, patch it in this repo, or put it behind a hosted render service.
  FLUX.2-Klein-Base-4B has its own license terms; check them before any redistributed or hosted use of
  DAGS outputs or weights. The tet-cage repo is Apache-2.0, and AMD's TetCageAPI is zlib.
- **Public vs private:** this repo is public. Integration code that depends on private pipelines lives in
  those pipelines' repos. This repo only defines the bundle contract and the `dags finish` CLI.
- **Learned output is a preview:** DAGS output is never used as ground truth, never feeds back into
  training data, and is labelled as learned in any UI or report.
