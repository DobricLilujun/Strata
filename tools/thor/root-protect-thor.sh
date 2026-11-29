#!/usr/bin/env bash
# Layer B for a unified-memory box (Jetson AGX Thor / DGX Spark): root-side hardening so that two
# LLM engines on ONE memory pool cannot kill each other or the machine.
#
#   sudo bash tools/thor/root-protect-thor.sh [sliceA_GiB] [sliceB_GiB] [sliceC_GiB]
#   sudo bash tools/thor/root-protect-thor.sh 68 52 52
#
# SAFETY - read this before running.  On 2026-11-28 an earlier revision of this script killed a
# Thor: it wrote `vm.min_free_kbytes=1073741824`, but that sysctl is in KILOBYTES, so the box was
# told to keep 1 TiB permanently free.  Watermark math then made every allocation go to reclaim, the
# machine livelocked and rebooted.  So:
#   * min_free_kbytes is stepped up (256 MiB -> 512 MiB -> 1 GiB) and each step is checked before
#     the next one; it is never set above 2% of MemTotal;
#   * /etc/sysctl.d/99-strata.conf is written only after the last step survived, and it is written
#     with the value that was actually verified;
#   * nothing else here needs a reboot or can wedge the allocator.
set -uo pipefail
A=${1:-68}; B=${2:-52}; C=${3:-52}
TOTAL_KB=$(awk '/^MemTotal/{print $2}' /proc/meminfo)
CAP_KB=$(( TOTAL_KB / 50 ))                     # 2% of RAM: the largest min_free worth trying

echo "== before =="
sysctl vm.min_free_kbytes vm.watermark_scale_factor vm.swappiness 2>/dev/null
free -m | sed -n 2,3p; lsblk 2>/dev/null | grep -i zram || echo "no zram"

# ---------------------------------------------------------------- 1) zram first: it can only help
# An overshoot becomes compressed swap instead of a frozen box (the Thor ships with no swap at all).
lsmod | grep -q "^zram" || modprobe zram num_devices=1 || echo "zram module failed"
if [ -b /dev/zram0 ]; then
  swapoff /dev/zram0 2>/dev/null || true
  echo 17179869184 > /sys/block/zram0/disksize          # 16 GiB of zram
  echo 2 > /sys/block/zram0/algorithm 2>/dev/null || echo zstd > /sys/block/zram0/algorithm 2>/dev/null || true
  mkswap /dev/zram0 >/dev/null && swapon -p 100 /dev/zram0
  echo zram > /etc/modules-load.d/strata-zram.conf      # so the device exists at next boot
  grep -q zram0 /etc/fstab 2>/dev/null || echo "/dev/zram0 none swap defaults 0 0" >> /etc/fstab
fi
# page cache / mapped model files first, the engine's own pages last
sysctl -w vm.swappiness=60
sysctl -w vm.page-cluster=0                             # swap in single pages: latency over throughput
sysctl -w vm.vfs_cache_pressure=50                      # keep the model-file page cache

# ------------------------------------------------- 2) one cgroup slice per tenant (kills stay local)
# MemoryHigh = reclaim pressure first, MemoryMax = THAT slice gets killed, not the neighbour and not
# the box.  A CPU quota also makes hy4 size its CPU-expert pool from the quota
# (hy4_cpu_experts.cpp: cgroup_cpu_limit() -> floor(cpus)-2 threads) instead of taking half the box.
systemctl set-property "strata-a.slice" MemoryHigh=${A}G  MemoryMax=$((A+8))G  CPUQuota=900% TasksMax=4096
systemctl set-property "strata-b.slice" MemoryHigh=${B}G  MemoryMax=$((B+6))G  CPUQuota=700% TasksMax=4096
systemctl set-property "vllm.slice"     MemoryHigh=${C}G  MemoryMax=$((C+6))G  CPUQuota=500% TasksMax=4096

# ------------------------------- 3) free-page watermark, stepped and checked (see the SAFETY note)
# The NVIDIA driver allocates its side of an allocation from the kernel's free pages.  With the page
# cache filling the pool (MemFree ~ 0 GiB) a cuMemAlloc fails INSIDE the driver:
#   NVRM: nvCheckOkFailedNoLog: Check failed: Out of memory [NV_ERR_NO_MEMORY] _memdescAllocInternal
# - no process is killed, the other tenant simply cannot allocate.  Keep a real watermark.
ok_prev=45390
for target in 262144 524288 1048576; do
  [ "$target" -le "$CAP_KB" ] || { echo "min_free_kbytes: skipping ${target} (> 2% of MemTotal = ${CAP_KB} kB)"; break; }
  before_avail=$(awk '/^MemAvailable/{print int($2/1024)}' /proc/meminfo)
  if ! sysctl -w vm.min_free_kbytes=$target; then echo "min_free_kbytes=$target refused"; break; fi
  sleep 5
  after_avail=$(awk '/^MemAvailable/{print int($2/1024)}' /proc/meminfo)
  free_now=$(awk '/^MemFree/{print int($2/1024)}' /proc/meminfo)
  # a live box still allocates and answers; a wedged allocator shows up as lost MemAvailable
  if ! timeout 10 dd if=/dev/zero of=/dev/null bs=1M count=256 >/dev/null 2>&1 || [ "$after_avail" -lt $((before_avail - 3000)) ]; then
    echo "min_free_kbytes=$target looks harmful (MemAvailable ${before_avail} MiB -> ${after_avail} MiB, MemFree ${free_now} MiB); rolling back to $ok_prev"
    sysctl -w vm.min_free_kbytes=$ok_prev
    break
  fi
  echo "  min_free_kbytes=$target ok (MemFree ${free_now} MiB, MemAvailable ${after_avail} MiB)"
  ok_prev=$target
done
sysctl -w vm.watermark_scale_factor=60 || true

# persist only what survived
cat > /etc/sysctl.d/99-strata.conf <<CFG
vm.min_free_kbytes=$ok_prev
vm.watermark_scale_factor=60
vm.page-cluster=0
vm.swappiness=60
vm.vfs_cache_pressure=50
CFG

echo "== after =="
sysctl vm.min_free_kbytes vm.watermark_scale_factor vm.swappiness vm.vfs_cache_pressure
free -m | sed -n 2,3p
for s in strata-a strata-b vllm; do printf "  %s.slice " "$s"; systemctl show "$s.slice" -p MemoryHigh,MemoryMax,CPUQuota | tr '\n' ' '; echo; done
nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader 2>/dev/null
cat <<'HOWTO'

Start each tenant inside its slice (tools/thor/serve-in-slice.sh):

  bash tools/thor/serve-in-slice.sh strata-a 8081 -- <serve command>
  bash tools/thor/serve-in-slice.sh strata-b 8084 -- <serve command>

and let the engine see the same ceiling it is living under:

  STRATA_MEMORY_LIMIT_MIB=<slice GiB * 1024>      # the guard then reports "source: cgroup"
  STRATA_UMA_RESERVE_GIB=<leave this much of the pool for the other tenant>
HOWTO
echo DONE
