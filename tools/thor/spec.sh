#!/usr/bin/env bash
# One-shot machine snapshot for a unified-memory host (Jetson AGX Thor / DGX Spark).
# Run ON the target:  bash tools/thor/spec.sh
set -uo pipefail

row() { printf '\n===== %s =====\n' "$1"; }

row "identity"
hostname; uname -a; cat /proc/device-tree/model 2>/dev/null | tr -d '\0'; echo

row "cpu"
nproc; LC_ALL=C lscpu 2>/dev/null | grep -E "^(Architecture|Model name|CPU max MHz|NUMA node\(s\))"

row "gpu"
nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total,memory.used --format=csv 2>&1
nvidia-smi --query-compute-apps=pid,used_memory --format=csv 2>&1 | head -10

row "memory"
free -b | awk 'NR==1{print "        total available"} NR<=3{print $1, $2, $7}'
grep -E "^(MemTotal|MemAvailable|SwapTotal|SwapFree):" /proc/meminfo
echo "-- GPU memory is the SAME pool as this RAM on Thor/Spark (unified):"
grep -E "^(MemAvailable)" /proc/meminfo

row "cgroup"
stat -fc %T /sys/fs/cgroup 2>/dev/null
cat /proc/self/cgroup
for f in memory.max memory.high memory.current; do printf '%s: ' "$f"; cat /sys/fs/cgroup/$f 2>/dev/null || echo "(root: n/a)"; done

row "ulimits / vm"
ulimit -l; ulimit -v 2>/dev/null
sysctl -n vm.overcommit_memory vm.swappiness 2>/dev/null
echo "swap devices:"; swapon --show 2>/dev/null || echo "  none"

row "disk"
df -h / /home /mnt 2>/dev/null | sed -n '1,6p'
lsblk -d -o NAME,ROTA,SIZE,MODEL 2>/dev/null | head -6

row "toolchain"
for t in nvcc cuda python3 docker; do printf '%-8s ' "$t"; command -v $t >/dev/null && $t --version 2>&1 | head -1 || echo "(absent)"; done
python3 -c "import sys;print('python', sys.version.split()[0])" 2>/dev/null

row "strata install"
for d in ~/.local/share/strata ~/.strata; do echo "-- $d"; ls "$d" 2>/dev/null | head -6; done
echo "-- engine packages:"
ls ~/.local/share/strata/components/engine/ 2>/dev/null
echo "-- shape (hy4/inkling) packages:"
ls -d ~/.local/share/strata/components/shapes/*/engine/*/ 2>/dev/null
echo "-- model folders:"
du -sh ~/.local/share/strata/Strata-data/models/* 2>/dev/null | head -20
echo "-- run configs:"
ls ~/.local/share/strata/Strata-data/install/*.json 2>/dev/null | head

row "running servers (do NOT kill these)"
docker ps --format '{{.Names}}\t{{.Image}}\t{{.Status}}\t{{.Ports}}' 2>/dev/null
pgrep -af "strata|vllm|llama-server" 2>/dev/null | grep -v pgrep | head -10

row "last OOM / driver failures (kernel log)"
dmesg -T 2>/dev/null | grep -iE "out of memory|oom-kill|killed process|NVRM" | tail -8 || \
  grep -hiE "out of memory|oom-kill|killed process|NVRM" /var/log/kern.log 2>/dev/null | tail -8
