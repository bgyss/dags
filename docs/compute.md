# Compute options for the GPU phases (4–8)

Prices as of December 2026. They have moved a lot this year: GDDR7 shortages pushed retail GPUs far above
list price. Check live pages before committing.

## How much compute

- **One training run:** 40k steps at batch 8 is about 320k sample-steps, with forward and backward passes
  through the frozen 4B DiT. Measured on the M1 Max: 9.2 s per sample. Estimated on an H100 80 GB: about
  0.2–0.3 s per sample, so roughly **18–27 GPU-hours per run**. This estimate is scaled from bf16 throughput,
  not measured; measure it in the first hour of a rental.
- **Runs needed:** 4 (noise, relit and albedo sources, plus the no-albedo ablation), about 80–110 H100-hours.
  Add rendering more training data (Cycles with OptiX), RGB↔X, inference sweeps and ablations: about
  **100–150 H100-hours** in total.
- **Memory:** batch 8 at 512² should fit in 80 GB with gradient checkpointing (estimated). 48 GB needs batch 4
  with gradient accumulation. 24–32 GB needs batch 1–2, checkpointing and an offloaded text encoder (the
  prompt embedding is cached once, so this is cheap).

## Options

| Option | VRAM | Approx. price | Time for the whole program | Approx. total |
|---|---|---|---|---|
| **A. Rent H100 80 GB** (RunPod, Vast.ai) | 80 GB | $2–3/h on-demand; Vast spot from about $0.7/h | about 1 week of wall clock | **$250–450** |
| B. Rent H100 at Lambda | 80 GB | about $4–4.3/h | about 1 week | about $600 |
| C. Rent A100 80 GB (RunPod, Vast) | 80 GB | about $1.2–1.8/h (spot from $0.4) | about 1.5–2× slower than A | about $300–450 |
| D. Rent L40S 48 GB | 48 GB | about $0.8–1/h | about 2.5× slower than A, batch 4 + accumulation | about $300–400 |
| E. Rent RTX 4090 24 GB | 24 GB | about $0.35–0.9/h | about 3–4× slower than A, batch 1–2 | about $200–400, most engineering |
| F. Buy RTX 5090 (32 GB) + PC | 32 GB | GPU about $4–7k street (list $1,999) + about $2k PC | about 3× slower than A | $6–9k |
| G. Buy RTX PRO 6000 Blackwell (96 GB) + PC | 96 GB | about $9–16k + PC | about H100 class | $12–18k |
| H. Buy DGX Spark (128 GB unified) | 128 GB shared | $4.7–7k | memory bandwidth 273 GB/s: several times slower than A | not recommended for training |

## Recommendation

**Option A.** Rent a single H100 80 GB on RunPod or Vast.ai (on-demand, not spot, for the long runs).
1. Spend the first hour (about $3) on a measured throughput run (`mise run train` for 200 steps). This
   replaces the estimate above.
2. Run the remote order in `docs/progress.md` (phase 4 entry).
3. Keep data, caches and checkpoints on a persistent volume so that a stopped pod resumes.

Buying hardware only pays off if this project continues well past the reimplementation: the whole program
costs less than one tenth of a 5090 build at current prices. If you do buy, a 96 GB card (option G) avoids the
memory workarounds that 24–32 GB cards need.

## Sources

- Cloud prices: [Altstreet price tracker, Dec 3 2026 scrape](https://altstreet.investments/tools/gpu/prices),
  [PromptQuorum, Nov 2026](https://www.promptquorum.com/local-llms/cloud-gpu-rental-comparison-2026),
  [Neurohive, Oct 2026](https://neurohive.io/en/guides/cloud-gpu-pricing/),
  [D-Central price index](https://d-central.tech/cloud-gpu-pricing/), [Lambda H100](https://lambda.ai/nvidia-h100-gpus),
  [Spheron on Lambda pricing](https://www.spheron.network/blog/lambda-labs-pricing-2026-gpu-cost-vs-spheron/).
- RTX 5090: [TweakTown](https://www.tweaktown.com/news/114468/), [PCWorld](https://www.pcworld.com/article/3081160/neweggs-7500-rtx-5090-card-is-a-sad-depressing-omen.html),
  [TechRadar](https://www.techradar.com/computing/gpu/high-end-pc-gaming-is-in-big-trouble-thanks-to-ai-and-rtx-5090-price-hikes-are-prime-examples).
- RTX PRO 6000: [WCCFtech](https://wccftech.com/nvidia-96-gb-rtx-pro-6000-blackwell-now-costs-16000-usd-double-its-original-price/),
  [Tom's Hardware](https://www.tomshardware.com/pc-components/gpus/nvidia-rtx-pro-6000-blackwell-gpu-is-listed-for-usd8-565-at-us-retailer-26-percent-more-expensive-than-the-last-gen-rtx-6000-ada).
- DGX Spark: [Tom's Hardware](https://www.tomshardware.com/desktops/mini-pcs/nvidia-dgx-spark-gets-18-percent-price-increase-as-memory-shortages-bite-founders-edition-now-usd4-699-up-from-usd3-999),
  [HWBusters](https://hwbusters.com/news/nvidia-dgx-spark-64gb-arrives-at-4999-as-the-128gb-model-jumps-to-6950/).
