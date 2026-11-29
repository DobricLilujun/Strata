#!/usr/bin/env bash
# Put a Strata server in its own cgroup with a SOFT cap (memory.high: reclaim pressure) and a
# HARD cap (memory.max: the kernel kills Strata, never the other tenant), and make the other
# tenant (vLLM / a robot stack) unsuitable for the OOM killer.
#
# Run ON the target with sudo:   sudo bash tools/thor/cgroup-protect.sh 64 72 vllm
#   $1 = memory.high in GiB (soft), $2 = memory.max in GiB (hard), $3 = container/pattern to protect
set -uo pipefail
HIGH=${1:-64}
MAX=${2:-72}
PROTECT=${3:-}
SLICE=strata.slice

echo "creating $SLICE with MemoryHigh=${HIGH}G MemoryMax=${MAX}G"
sudo systemctl set-property "$SLICE" "MemoryHigh=${HIGH}G" "MemoryMax=${MAX}G" 2>&1 || {
  echo "systemd slice failed; if this host has no cgroup v2 memory controller, use docker --memory instead"
  exit 1
}
sudo systemctl show "$SLICE" -p MemoryHigh,MemoryMax,MemoryCurrent

cat <<'EOF'
Start the Strata container/server inside it:
  docker run --cgroup-parent=strata.slice ...        # Docker
  systemd-run --slice=strata.slice --uid=$USER \
      sh -c 'cd ~/strata-thor/Strata && ./terminal/bin/strata launch ...'   # bare metal
Check what it charged:
  cat /sys/fs/cgroup/strata.slice/memory.current /sys/fs/cgroup/strata.slice/memory.events
EOF

if [ -n "$PROTECT" ]; then
  for name in $PROTECT; do
    cid=$(docker ps -q --filter "name=$name" 2>/dev/null | head -1)
    if [ -n "$cid" ]; then
      pid=$(docker inspect -f '{{.State.Pid}}' "$cid" 2>/dev/null)
      [ -n "$pid" ] && [ "$pid" != 0 ] && { echo -1000 > /proc/"$pid"/oom_score_adj 2>/dev/null || sudo sh -c "echo -1000 > /proc/$pid/oom_score_adj"; echo "protected $name (pid $pid, oom_score_adj=-1000)"; }
    else
      echo "no running container matching '$name'"
    fi
  done
fi
