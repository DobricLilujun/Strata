#!/usr/bin/env bash
# Validation re-run of the Thor branch on upstream v0.2.29 (merge commit 9c0081b87).
# Sequential on purpose: one build at a time, one GPU process at a time.
set -u
cd /home/sedanrobot2/strata-thor-work
OUT=docs/bench-results/2026-12-05-community-jetson-thor-sm110-0227/tests-v0.2.29
mkdir -p "$OUT"
REV=$(git rev-parse HEAD)
{ echo "revision: $REV"; git log -1 --format='%h %s' HEAD;
  echo "base: origin/main = $(git rev-parse --short origin/main)";
  echo "terminal: $(python3 -c 'import sys;sys.path.insert(0,"terminal");import strata_cli;print(strata_cli.PRODUCT_VERSION)')";
  date -Is; } > "$OUT/revision.txt"

echo "== [1/6] rebuild the sm_110 test build =="
cmake --build build-thor-tests -j 12 > "$OUT/build-thor-tests.log" 2>&1
echo "exit=$?" >> "$OUT/build-thor-tests.log"
tail -3 "$OUT/build-thor-tests.log"

echo "== [2/6] targeted C++ tests on the sm_110 test build =="
( cd build-thor-tests && ctest -R 'nv_defaults_test|pool_cores_test|uma_mem_test|q36_expert_info_test|q36_context_fit_test|prefill_fused_q36_test|cpu_pool|strata_gpu_engine' -V ) > "$OUT/ctest-targeted.log" 2>&1
echo "exit=$?" >> "$OUT/ctest-targeted.log"
grep -E '^[0-9]+/[0-9]+ Test|tests passed|tests failed' "$OUT/ctest-targeted.log" | tail -5

echo "== [3/6] rebuild the fat release engine (121-real;110-real;110-virtual) =="
cmake --build build-thor-fat -j 12 > "$OUT/build-thor-fat.log" 2>&1
echo "exit=$?" >> "$OUT/build-thor-fat.log"
tail -3 "$OUT/build-thor-fat.log"

echo "== [4/6] cuobjdump arch census + spill guard on the fat build =="
for lib in build-thor-fat/libstrata_kernels.a; do
  if [ -f "$lib" ]; then
    cuobjdump --list-elf "$lib" > "$OUT/cuobjdump-fat-elf.txt" 2>&1
    cuobjdump --list-ptx "$lib" > "$OUT/cuobjdump-fat-ptx.txt" 2>&1
  fi
done
grep -o 'sm_[0-9]*[a-z]*' "$OUT/cuobjdump-fat-elf.txt" 2>/dev/null | sort | uniq -c | sed 's/^/  elf /' | tee "$OUT/cuobjdump-fat-summary.txt"
grep -o 'compute_[0-9]*' "$OUT/cuobjdump-fat-ptx.txt" 2>/dev/null | sort | uniq -c | sed 's/^/  ptx /' >> "$OUT/cuobjdump-fat-summary.txt"
python3 tools/check_cuda_spills.py build-thor-fat/libstrata_kernels.a > "$OUT/spill-guard-census.txt" 2>&1
echo "exit=$?" >> "$OUT/spill-guard-census.txt"
head -3 "$OUT/spill-guard-census.txt"

echo "== [5/6] full ctest on the fat build =="
( cd build-thor-fat && ctest -j 1 --output-on-failure ) > "$OUT/ctest-fat-full.log" 2>&1
echo "exit=$?" >> "$OUT/ctest-fat-full.log"
tail -4 "$OUT/ctest-fat-full.log"

echo "== [6/6] Terminal suites =="
( cd terminal && /home/sedanrobot2/Strata/.venv/bin/python -m pytest tests/terminal -q -p no:cacheprovider ) > "$OUT/terminal-tests.log" 2>&1
echo "exit=$?" >> "$OUT/terminal-tests.log"
tail -2 "$OUT/terminal-tests.log"
( cd terminal && /home/sedanrobot2/Strata/.venv/bin/python -m pytest tests/terminal -q -p no:cacheprovider -k "feed or aarch64 or release_matrix or thor" ) > "$OUT/feed-tests.log" 2>&1
echo "exit=$?" >> "$OUT/feed-tests.log"
tail -2 "$OUT/feed-tests.log"
echo "ALL DONE" > "$OUT/DONE"
