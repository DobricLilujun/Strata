#!/bin/sh
# Start the Strata container (strata:spark) on this DGX Spark, serving the model that already lives on this machine.
# Models stay OUTSIDE the image: the folder with the IQ3_S shards is mounted read-only.
#
#   GPU_MEM_LIMIT_MIB=65536 ./docker-run-spark.sh                     # normal
#   GPU_MEM_LIMIT_MIB=65536 CONTEXT=32k COEXIST=1 ./docker-run-spark.sh   # next to vLLM / a robot stack
#
# COEXIST=1 is the settings that stop Strata from eating the one unified memory pool (the Spark's
# "VRAM" IS the system RAM): no 28.8 GiB mlock of the PLE table, no 22 GiB auto expert cache, no
# 131072-token KV. Without them a neighbour (vLLM) dies inside the NVIDIA driver with
# NVRM ... Out of memory [NV_ERR_NO_MEMORY] and nothing looks like an OOM kill - see
# tools/thor/README.md for the measurements (same shape of machine: Jetson AGX Thor).
set -eu
DATA="${STRATA_DATA:-$HOME/.local/share/strata/Strata-data}"   # the models stay on the host
API_KEY="${API_KEY:-$(openssl rand -hex 24)}"
CONTEXT="${CONTEXT:-32k}"

if [ "${COEXIST:-0}" = 1 ]; then
  # ple_io=direct: the n-gram table stays reclaimable instead of locked; expert_cache: fixed slots
  # (about 1.9 MiB each on IQ3_S) instead of "auto", which sizes from free VRAM = free RAM.
  STRATA_SET="${STRATA_SET:-ple_io=direct expert_cache=2048}"
  # needs the UMA patch (tools/thor/unified-memory-pool.patch): leave N GiB of the pool for the
  # other tenant so --expert-cache auto and the page-cache plan plan around it
  STRATA_UMA_RESERVE_GIB="${LEAVE_FOR_OTHERS_GIB:-}"
else
  STRATA_SET="${STRATA_SET:-}"
  STRATA_UMA_RESERVE_GIB="${LEAVE_FOR_OTHERS_GIB:-}"
fi

echo "API key: $API_KEY"
echo "context=$CONTEXT  set='$STRATA_SET'  leave_for_others_gib='${STRATA_UMA_RESERVE_GIB:-}'"
docker rm -f strata >/dev/null 2>&1 || true
docker run -d --name strata --gpus all -p 127.0.0.1:8080:8080 \
  --ulimit memlock=-1:-1 --shm-size 2g --stop-timeout 120 \
  -v strata-spark-data:/data \
  -v "$DATA/models/IQ3_S:/models:ro" \
  -v "$DATA/models:/models-root:ro" \
  -e MODEL_PATH=/models -e FAMILY=qwen -e MODEL=IQ3_S \
  -e CONTEXT="$CONTEXT" -e VISION=gpu -e API_KEY="$API_KEY" \
  -e STRATA_MEMORY_LIMIT_MIB="${GPU_MEM_LIMIT_MIB:-92160}" \
  ${STRATA_SET:+-e STRATA_SET="$STRATA_SET"} \
  ${STRATA_UMA_RESERVE_GIB:+-e STRATA_UMA_RESERVE_GIB="$STRATA_UMA_RESERVE_GIB"} \
  strata:spark
