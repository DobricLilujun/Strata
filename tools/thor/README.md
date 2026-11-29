# Two LLM engines on one unified memory pool (Jetson AGX Thor / DGX Spark)

**Two Strata serves run at the same time on one 122.8 GiB Jetson AGX Thor, and both answer at close
to their solo speed.** Over several hours of load the NVIDIA driver produced **zero**
`NV_ERR_NO_MEMORY` and the box never stalled:

```
-- 12 ok, 0 failed --        (3 rounds x 2 concurrent per side, canonical config below)
MemAvailable: start 57.3 GiB, min 55.9 GiB, end 55.9 GiB
no OOM / NVRM out-of-memory events
```

Before the fix the second engine died in seconds:

```
strata generate: expert cache 19245 slots, 36.66 GiB of VRAM      <- of a 122.8 GiB pool
NVRM: nvCheckOkFailedNoLog: Check failed: Out of memory [NV_ERR_NO_MEMORY] (0x00000051)
      returned from _memdescAllocInternal(pMemDesc) @ mem_desc.c:1367
```

## 1. Start here: the canonical run

```bash
bash tools/thor/serve_split.sh            # A IQ3_S :8081 on cores 7-13, B Hy4 SQ-64 :8084 on cores 0-6
python3 ~/thor/coexist_client.py --n=1 --maxtok=300 \
   A=http://127.0.0.1:8081/qwen3.8-flash-next-iq3_s B=http://127.0.0.1:8084/hy4-flash-sq-64
```

| | A — Qwen3.8-Flash-Next IQ3_S `:8081` | B — Hunyuan Hy4-Flash SQ-64 `:8084` |
| --- | --- | --- |
| CPU | `taskset -c 7-13` | `taskset -c 0-6` |
| context | 32768 | 16384 |
| experts | `--mmap-experts` (page cache, reclaimable) | `--vram-experts-gb 16 --ram-experts-gb 32` |
| PLE | `--ple-io direct` (**never** `ram`) | – |
| cache | `--expert-cache 2048` (≈3.9 GiB), not `auto` | `--chunk 1024 --draft dfly2` |
| other | `--prefill auto --spec 4 --mtp .../mtp/rt --kv int8`, vision off | `--no-engram` (disk) |
| solo | 10.2–10.3 tok/s | 8.0–8.6 tok/s |
| both decoding | 8.8–9.4 tok/s (≈87 % of solo) | 5.4–6.1 tok/s (≈73 % of solo) |

Memory with both loaded: `AnonPages ≈ 25 GiB`, `Cached ≈ 57 GiB` (both model files, reclaimable),
`MemAvailable ≈ 56 GiB`, 0 driver OOMs.

## 2. What was actually wrong

1. **The Thor never got the unified-memory settings.** `terminal/setup.py:is_gb10()` matches
   `arch == "121"` (DGX Spark GB10) only; the Thor is `uma: True, arch == "110"`, so it fell through
   to the discrete-GPU settings: experts in a **pinned RAM arena** *next to* a GPU expert cache sized
   from "free VRAM", which on a Jetson **is** the same RAM. Same IQ3_S serve: **51 GiB AnonPages**
   with the arena, **5 GiB** with `--mmap-experts`.
2. **The UMA expert-cache guard is compiled for HIP only** (`generate.cpp:9118`
   `#if defined(STRATA_USE_HIP)`), so an integrated NVIDIA part has none: `auto` took 36.66 GiB of a
   122.8 GiB pool. `STRATA_MEMORY_LIMIT_MIB` does not cover it either (it feeds only the memory
   guard: `available_host_bytes()` at `generate.cpp:6317, 13854, 13863`).
3. **`--ple-io ram` bypasses every guard** (`generate.cpp:6298`) and `mlock()`s the whole n-gram
   table (`kernels/ngram.cpp:497-540`): 26.8 GiB. On the DGX Spark the same three things plus
   `--max-context 131072 --kv-resident 32768` is what killed a neighbouring **vLLM**.

The failure is a *driver* allocation failure: nothing is "killed", the neighbour simply cannot
allocate; with `MemFree = 0 GiB` and no swap the whole box can also freeze.

## 3. Keeping the speed: the CPU split matters more than the memory knobs

Hy4 computes its host-RAM experts on CPU: `default_threads()` = logical CPUs / 2 = **7 threads**,
pinned to the first allowed cores (`hy4_cpu_experts.cpp`). Both engines therefore fought for the same
14 cores. Giving each engine 7 cores (`taskset`, no root needed) changes everything:

| both engines decoding at once | no split | split 7/7 |
| --- | --- | --- |
| A Qwen (1 + 1) | 5.9 tok/s | **8.8 tok/s** |
| B Hy4 (1 + 1) | 5.3 tok/s | **6.1 tok/s** |
| aggregate, 2 + 2 concurrent | 10.7 tok/s, median 77 s | **12.2 tok/s, median 60 s** |
| B alone | 7.7 | 8.0–8.6 |

Do not give hy4 fewer than 7 cores: `taskset -c 8-13` (6 cores) with its 7 threads measured
**2.4–2.9 tok/s** instead of 8 (`sweep_budgets.sh`, `split_cores.sh`). With root, do the same thing
permanently with `AllowedCPUs`/`CPUQuota` in the slices — and note that a CPU *quota* also makes hy4
size its pool from the quota (`cgroup_cpu_limit()`), which is the cleaner fix.

Long prompts (`longctx_test.py`, 8.3k-token prompt): A is barely affected by what B does
(5.09 solo → 5.21 / 4.75 tok/s with B decoding, even with a big prompt on both), while B is the
sensitive one (6.66 solo → 4.95, and 1.88 when B also has to prefill 8.5k tokens while A works).
So: keep B's context modest and its `--ram-experts-gb` warm, and let A take the long conversations.

## 4. If per-request speed matters more than throughput: the gate proxy

`tools/thor/gate_proxy.py` puts one OpenAI endpoint in front of both engines and lets **one engine
generate at a time** (`GATE=global`). Measured on the Thor (same two engines, 300-token requests):

| | solo | both decoding, no gate | global gate |
| --- | --- | --- | --- |
| A Qwen | 10.2 | 5.9 | 10.6 |
| B Hy4 | 8.0–8.6 | 5.3 | 7.0 (4.2 counting the queue wait) |
| aggregate (2 + 2) | – | 10.7 tok/s, median 77 s | 8.9 tok/s, median 86 s |

So a gate buys every request its solo speed and costs ~20 % aggregate throughput plus queueing.
With the 7/7 core split you usually do **not** need it; use `GATE=global` for latency-critical
callers, or `serve_split.sh GATE=1 GATE_MODE=global`.

## 5. Layer B (root): what makes the box unbreakable — and one warning

```bash
sudo bash tools/thor/root-protect-thor.sh 68 52 52      # stepped min_free, zram, one slice per tenant
bash tools/thor/serve-in-slice.sh strata-a 8081 -- <serve command>
```

> **Post-mortem (2026-11-28, this machine died):** an earlier revision set
> `vm.min_free_kbytes=1073741824`, but that sysctl is in **kilobytes**, so the Thor was told to keep
> 1 TiB permanently free. Every allocation then went to reclaim, the box livelocked and rebooted
> (nothing was persisted, because the very first `sysctl -w` killed it). The script now steps
> 256 MiB → 512 MiB → 1 GiB, checks `MemAvailable` and a test allocation after each step, never goes
> above 2 % of `MemTotal`, rolls back on a bad step, and writes `/etc/sysctl.d/99-strata.conf` only
> from the value that actually survived.

What each part is for: `min_free_kbytes` (the driver allocates from the free-page watermarks; with
`MemFree = 0` a `cuMemAlloc` fails inside `_memdescAllocInternal`), zram (an overshoot becomes
compressed swap instead of a frozen box), `MemoryHigh`/`MemoryMax` per slice (Strata's guard then
reports `source: cgroup` and stops pinning; and the slice that overshoots is the one that dies).

## 6. Layer C — the code fix

`tools/thor/unified-memory-pool.patch` (applied on the branch `fix/unified-memory-pool`; checked with
the project's own checks, see below):

* `terminal/setup.py` — a new `is_thor()`: an arm64-Linux NVIDIA with `uma` and arch `110`. It is
  deliberately **not** folded into `is_gb10()` - the terminal's own test
  (`test_the_spark_settings_are_for_the_gb10_only`) says the Spark's perf hints (`--prefill
  auto:32768`, `--mtp-q4 all`, `--mtp-hnorm stream`) are measured on the GB10 and must not be handed
  to another part. The Thor gets the memory rule only.
* `terminal/strata_control/setup_config.py` — the mapped-experts branch is now
  `elif is_gb10(gpu) or is_thor(gpu)`, with the Spark-only hints nested under `is_gb10`.
* `engine/src/program/generate.cpp` — the UMA expert-cache sizing is compiled for integrated CUDA too
  (`up.integrated` gates it, so a discrete card is untouched); `STRATA_UMA_RESERVE_GIB=N` then means
  "leave N GiB of the pool for the other tenant".
* `terminal/tests/terminal/test_setup_arm64.py` — a test for the Thor case (arch 110: `is_thor` yes,
  `is_gb10` no, discrete card claiming 110 no).

Still open upstream: an explicit `--ple-io ram` should degrade to a reclaimable mapping when the guard
says the pool is short; one budget across PLE lock + expert cache + KV/page-cache
(`STRATA_FOREIGN_RESERVE_GIB`); port `engine/src/hy4flash/run/hy4_uma_pool.h` (single-pool arithmetic,
unit-tested) into the Qwen engine — `terminal/setup.py:4005,4100,4108` (`uma_pool_auto`) is its
natural home.

Do **not** use `--set vram_reserve=…`: the terminal turns it into `--vram-reserve`, which the engine
does not know, and it exits during load.

## 7. Hy4-Flash on the Thor: build, load, gotchas

```bash
cmake -S engine/src/hy4flash/run -B build-hy4-thor -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_ARCHITECTURES=110 -DCMAKE_CXX_FLAGS="-march=armv8.2-a+dotprod+fp16+i8mm"
cmake --build build-hy4-thor --parallel 8          # -march=… is needed for vdotq_s32
tools/thor/package-hy4.sh build-hy4-thor out/thor  # -> 0.1.67-linux-aarch64-cuda-cuda13
```

* The Qwen side needs no rebuild: the engine packages already on the Thor carry `archs: "121;110"`.
* `[gpu] NVIDIA Thor sm_110 free 117.7 / 122.8 GiB (UMA)`, `[load] done: trunk 5.92 GB in 1.3 s,
  experts 56.04 GB in 10.4 s` (NVMe ~5.4 GB/s).
* `serve.server` needs a tokenizer: `strata-hy4 --export-tokenizer <pack> <dir>`. If that directory
  already holds a converted `vocab.json`, the 0.2.22 server refuses the config with *"this config runs
  a DeepSeek model"* (Hy4's tokenizer is DeepSeek-shaped) — start from a fresh directory each time.
* `Hy4-Flash-Engram-Q8.strata` (67.6 GB) does not fit beside the SQ-64 pack (73 GiB free), so the
  numbers above are `--no-engram`: not the full model's quality, and its speed is SSD-bound.

## 8. Scripts

| script | where | what |
| --- | --- | --- |
| `serve_split.sh` | target | **the canonical two-serve launch** (flags + 7/7 core split + optional gate) |
| `coexist_client.py` | any | N concurrent requests per engine, per-request tok/s + aggregate + latency |
| `longctx_test.py` | any | 8k-token prompts on one engine while the other decodes |
| `gate_proxy.py` | target | one endpoint in front of both, `GATE=global` / `model` / `none` |
| `gate_matrix.sh` | target | solo vs no-gate vs global-gate, 1+1 and 2+2 |
| `split_cores.sh`, `coexist_speed.sh`, `sweep_budgets.sh` | target | the core-split and expert-budget sweeps |
| `soak_coexist.sh`, `soak_burst.sh` | target | mixed load, samples MemAvailable, diffs the kernel log, PASS/FAIL |
| `root-protect-thor.sh`, `serve-in-slice.sh` | target (root) | watermarks + zram + one slice per tenant |

## 9. What the checks on the merged tree said (2026-11-29)

Merged `Niko1221/Strata@main` (release prep 0.1.71) into this fork and ran the project's own fast
checks (`python tools/check`) on this aarch64 box:

* `py-tests` (the whole `terminal/tests` suite): **4807 passed, 97 skipped, 6 failed** - and all 6
  fail identically on a clean `upstream/main` worktree (`test_backend_mixed_pc.py` x5,
  `test_drafting_pack_fallback.py` x1), so they are host/environment, not the fix.
* targeted terminal tests around the change: **283 passed** (`test_setup_arm64`,
  `test_linux_aarch64`, `test_oomd_room_ple`, `test_drafting_tuned`, `test_unsloth_all_tiers`,
  `test_inkling_fit`, `test_launch_precedence_0213`, `test_fix*_tui_0216`).
* `cmake-cpu`: the preset needs `ninja` (missing here) and, on aarch64 gcc 11,
  `-march=armv8.2-a+dotprod+fp16+i8mm` for `vdotq_s32` - the same flag the Thor hy4 build needed.
  With both: configured, **420/420 built, CTest rc=0** (4 GPU/expert tests skipped as designed).
* `generate.cpp` is not part of the CPU preset, so the C++ hunk was checked by compiling the file on
  its own with the CUDA headers, patched vs unpatched: **identical diagnostics**, nothing new at the
  changed block.
* `snapshot` (the config golden files, including `dgx_spark`) needs Node 24 - not run here.

And the check that changed the fix: upstream's `test_the_spark_settings_are_for_the_gb10_only` asserts
`is_gb10({arch: "110"})` is **false** ("not measured"). So the first version of the patch (widening
`is_gb10`) was wrong-shaped - it passed the Thor the Spark's perf tuning too. The current version adds
`is_thor()` and shares only the mapped-experts rule.
| `spec.sh`, `package-hy4.sh`, `deploy-thor.sh` | target / build host | machine snapshot; hy4 packaging and deploy |
