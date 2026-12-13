#!/usr/bin/env bash
# Runs ON the RunPod pod (PyTorch template, one H100 80 GB). About 45-60 minutes end to end.
#
#   bash smoke.sh /workspace/dags-runpod.tar
#
# 1. unpacks code + data into /workspace/dags, installs the locked environment with uv
# 2. VAE latents for the 4 bundles (the prompt embedding and R are uploaded, so no text encoder)
# 3. timing runs on the real FLUX.2-klein-base-4B, each bounded by a timeout:
#      a  noise source, batch 8, grad checkpointing  (the configured run), 120 steps + held-out eval
#      b  same without grad checkpointing (may run out of memory: that is a result too)
#      c  relit source, batch 8, checkpointing (the phase 5 path)
#      d  batch 4 + checkpointing (what a 48 GB card would run)
# 4. dags.evaluate on the held-out fireplace room with run a's checkpoint
# 5. runs/runpod_summary.json (s/step, peak memory, hours and dollars per 40k-step run), then
#    /workspace/dags-runpod-results.tar.gz to download.
set -uo pipefail

TAR=${1:-/workspace/dags-runpod.tar}
PRICE=${PRICE_PER_HOUR:-2.69}   # $/h of the pod, for the cost estimate only
WORK=/workspace/dags
export HF_HOME=/workspace/hf UV_CACHE_DIR=/workspace/uv-cache PYTHONUNBUFFERED=1
# FLUX.2-klein-base-4B is Apache-2.0 and not gated; HF_TOKEN is optional (only for rate limits).

stamp() { date +%H:%M:%S; }
mkdir -p "$WORK" && tar -xf "$TAR" -C "$WORK" && cd "$WORK" || exit 1
mkdir -p runs
LOG=runs/runpod_smoke.log
exec > >(tee -a "$LOG") 2>&1
echo "[$(stamp)] dags at $(cat REVISION 2>/dev/null || echo unknown)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

echo "[$(stamp)] install"
command -v uv >/dev/null || pip install -q uv
uv sync --extra backbone || exit 1
PY=.venv/bin/python
$PY -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; print(torch.__version__, torch.cuda.get_device_name())" || exit 1

echo "[$(stamp)] latents"
T0=$(date +%s)
$PY -m dags.data.latents data/bundles/proc_slow data/bundles/breakfast_room_slow_8k \
  data/bundles/living_room_slow data/bundles/fireplace_room_slow --device cuda || exit 1
echo "latents took $(( $(date +%s) - T0 )) s"

run() {  # name, timeout seconds, overrides...
  local name=$1 limit=$2; shift 2
  echo "[$(stamp)] run $name: $*"
  timeout "$limit" $PY -m dags.train configs/train_noise.yaml --set out=runs/$name log_every=10 \
    save_every=1000000 "$@" 2>&1 | tee "runs/$name.out"
  echo "run $name exit ${PIPESTATUS[0]}"  # 124 = hit the timeout
}
COMMON=(eval_every=1000000)
run rp_a_bs8_ckpt   1200 steps=120 eval_every=120 save_every=120 batch=8 grad_checkpointing=true
run rp_b_bs8_nockpt  600 "${COMMON[@]}" steps=60 batch=8 grad_checkpointing=false
run rp_c_relit_bs8   600 "${COMMON[@]}" steps=60 batch=8 grad_checkpointing=true source=relit
run rp_d_bs4_ckpt    600 "${COMMON[@]}" steps=60 batch=4 grad_checkpointing=true

echo "[$(stamp)] evaluate"
if [ -f runs/rp_a_bs8_ckpt/last.pt ]; then
  timeout 900 $PY -m dags.evaluate --ckpt runs/rp_a_bs8_ckpt/last.pt --bundles data/bundles/fireplace_room_slow \
    --steps 2 4 --device cuda --json runs/rp_eval.json
  echo "evaluate exit $?"
fi

echo "[$(stamp)] summary"
PRICE=$PRICE $PY scripts/runpod/summarize.py runs | tee runs/runpod_summary.txt
tar -czf /workspace/dags-runpod-results.tar.gz --exclude='*.pt' runs
echo "[$(stamp)] done: download /workspace/dags-runpod-results.tar.gz, then STOP/TERMINATE the pod"
