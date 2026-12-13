#!/usr/bin/env bash
# Runs on the Mac. Packs the committed code (jj bookmark `main`) plus the data the timing run needs into
# one tarball to upload to the pod. No secrets go in: only tracked code, bundles, caches and the stabilizer.
#
#   bash scripts/runpod/pack.sh            # -> dist/dags-runpod.tar
set -euo pipefail
cd "$(dirname "$0")/../.."

OUT=dist/dags-runpod.tar
DATA=(
  data/bundles/proc_slow
  data/bundles/breakfast_room_slow_8k
  data/bundles/living_room_slow
  data/bundles/fireplace_room_slow
  relit_cache
  cache/prompt_embeds.pt
  checkpoints/stabilizer
)
for p in "${DATA[@]}"; do
  [ -e "$p" ] || { echo "missing $p (see docs/progress.md for how it is made)" >&2; exit 1; }
done

mkdir -p dist
REV=$(jj log -r main --no-graph -T 'commit_id')
git archive --format=tar -o "$OUT" "$REV"
tar -rf "$OUT" "${DATA[@]}"
echo "$REV" > dist/REVISION
tar -rf "$OUT" -C dist REVISION
echo "packed $OUT at main=${REV:0:12} ($(du -h "$OUT" | cut -f1))"
