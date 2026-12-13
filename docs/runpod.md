# RunPod timing run (about 1 hour, about $3)

Goal: measure what the paper-scale training really costs on one H100 80 GB before renting it for days. So far
that cost is an estimate scaled from the M1 Max (`docs/compute.md`). The run also checks that the whole
CUDA path works: install, latents, training with noise and relit sources, held-out eval and `dags.evaluate`.

## What it measures

| Run | Setup | Answers |
|---|---|---|
| a | noise source, batch 8, gradient checkpointing, 120 steps + held-out eval | s/step and peak memory of the configured run |
| b | same without checkpointing, 60 steps | whether 80 GB fits without it, and how much faster it is |
| c | relit source, batch 8, 60 steps | that the phase 5 path runs on CUDA |
| d | batch 4 + checkpointing, 60 steps | what a 48 GB card would do |

Output: `runs/runpod_summary.txt`, with s/step, samples/s, peak GB, and hours and dollars per 40k-step
run, plus all logs.

## Steps

**On the Mac (2 min)**
1. Pack the code from committed `main` plus the data (606 MB): `mise run runpod-pack`. This writes
   `dist/dags-runpod.tar`. It contains only tracked files, 4 bundles, the R cache, the prompt embedding
   and the stabilizer: no secrets and no `.env`.

**On runpod.io (5 min)**
2. Add about $10 of credit. Add your SSH public key under Settings → SSH Public Keys.
3. Pods → Deploy:
   - GPU: **H100 80GB**. Community Cloud PCIe costs about $2/h; SXM about $2.7–4/h is faster. Either works;
     set `PRICE_PER_HOUR` below to what you pay.
   - Template: **RunPod PyTorch** (any recent 2.x). The script installs its own locked environment with uv,
     so the template's torch version doesn't matter.
   - Container disk: 50 GB. Volume: 100 GB at `/workspace`.
   - Expose TCP port 22 (SSH).
4. When the pod runs, open Connect → "SSH over exposed TCP" and note the IP and port.

**Upload and run (about 50 min, unattended)**
```sh
IP=<pod ip>; PORT=<ssh port>
scp -P $PORT dist/dags-runpod.tar scripts/runpod/smoke.sh root@$IP:/workspace/
ssh -p $PORT root@$IP
# on the pod:
PRICE_PER_HOUR=2.00 nohup bash /workspace/smoke.sh /workspace/dags-runpod.tar > /workspace/smoke.out 2>&1 &
tail -f /workspace/smoke.out        # Ctrl-C stops watching; the run keeps going
```
Expected timeline: install and model download about 10 min, latents about 1 min, runs a–d about 25–35 min
(each is capped by a timeout), evaluate about 5 min.

**Get the results and shut down**
```sh
scp -P $PORT root@$IP:/workspace/dags-runpod-results.tar.gz runs/
tar -xzf runs/dags-runpod-results.tar.gz        # -> runs/runpod_summary.txt, runs/rp_*.out, ...
```
Then **terminate the pod** in the RunPod console. A stopped pod still bills for its volume, and a running
one keeps billing by the second.

## If something goes wrong

- **Run b says "out of memory":** expected if batch 8 without checkpointing exceeds 80 GB. That is the
  answer, not a failure.
- **A run says `exit 124`:** it hit its timeout. The summary still uses every step it logged.
- **`uv sync` fails on the diffusers git pin:** the pod needs outbound GitHub access. Retry, or check
  `git --version` on the pod.
- **Hugging Face rate limit:** `export HF_TOKEN=<read token>` before starting. FLUX.2-klein-base-4B is
  Apache-2.0 and not gated, so no token is needed otherwise. Don't put the token in the repo.

## After

Paste `runs/runpod_summary.txt` into the conversation, or leave the extracted files in `runs/`. The numbers
replace the estimates in `docs/compute.md` and the phase 4 entry of `docs/progress.md`, and they decide
batch size and checkpointing for the real runs.
