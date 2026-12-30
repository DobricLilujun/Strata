# Syncing the Thor fork with upstream 0.2.45 — what changed here, and what was re-checked

**Date:** 2026-12-29 · **Machine:** Jetson AGX Thor developer kit (`sm_110`, 20 SMs, 14 cores, 122.8 GiB unified,
L4T R38, driver 580.00, CUDA 13.0.48) · **Tree:** merge `ef553cdb5`, parents `b20dd6742` (this fork) + `233fe3b3d`
(upstream `main`, v0.2.45, engine 0.1.97)

This folder is a **sync record, not a speed run**. It says what the 453-commit upstream sync did to the Thor work,
what the two sides had solved differently, and which checks were re-run on the merged tree. The Thor's own throughput
tables live in the folders it points at at the bottom; nothing here re-measures them.

## What upstream already has now

Two things this fork was carrying for a Thor to serve landed upstream in the meantime, so the merge adopts them and
drops the fork's version:

| | upstream 0.2.45 | this fork, before the sync |
|---|---|---|
| CUDA provider answering `tuning_for(110)` | yes (`case 110: return Tuning::blackwell_10;`, #10933) | the fork needed its own build |
| Terminal recognising the machine | yes (`is_thor()` in `setup.py`, its own `elif is_thor(gpu)` branch, #10947) | the fork's combined unified-memory branch |
| ARM64 package machine code | `--arch sm_110 --arch sm_121 --arch compute_121`, default `ARCHS="110;121"` | `ARCHS="121;110"` → `compute_110` PTX |
| ARM64 package driver floor | **580.65** | **580.00** — still fork-only |

The last row is the whole remaining gap, and it is still open as [PR #12097](https://github.com/Niko1221/Strata/pull/12097):
Jetson L4T R38 reports `580.00` for the same r580 branch DGX OS names 580.65, so an upstream ARM64 package can still
refuse a Thor at the installer before the GPU question is asked.

Because upstream's default flipped to `110;121`, the PTX belongs to `sm_121` now, not `sm_110`. The fork's docs and its
two Terminal fixtures said the old order, so this sync corrects them (`docs/JETSON_THOR.md`, `README.md`,
`tools/packaging/ENGINE-COMPONENT.md`, `test_linux_aarch64.py`, `test_release_matrix.py`). The **older measurement
records were left exactly as measured** — those builds really were `ARCHS="121;110"` and really did carry
`compute_110` PTX. What a Thor executes in either shape is its own native `sm_110` cubin.

## The four places the two sides disagreed

| File | Resolution |
|---|---|
| `engine/spark/build_engine.sh` | upstream's `archs=${ARCHS:-110;121}` replaces the fork's per-card auto-detect, and the paragraph describing that scheme went with it. The fork keeps the `-qxF` vision-cache check (a source path was being fed to `grep -qx` as a pattern, which deleted a good vision build every run on a checkout whose name carries regex metacharacters) and the Thor wording. |
| `tools/packaging/build_cuda_linux_aarch64.sh` | upstream names the three `--arch` flags directly, so the fork's `archlist` / `lastarch` / `recarch` block became unread variables and went. The fork keeps `mindriver=580.00` and the wording. |
| `terminal/setup.py` | one `is_thor()`; the fork's docstring and `warn()` wording, which point at `docs/JETSON_THOR.md`. |
| `terminal/strata_control/setup_config.py` | now **byte-identical to upstream**. Upstream's own `elif is_thor(gpu)` branch replaced the fork's combined `elif is_gb10(gpu) or is_thor(gpu)`, which would otherwise have left the fork's second `--mmap-experts` path as a dead second way to say the same thing. |

Kept as fork-only, untouched by the merge: the `sm_110` spill-guard table, the `sm_110` default speed-switch table
(`STRATA_SM110_PERF`), the CPU pool's sibling-list core key with `pool_cores_test` (#4578, credit #7028),
`quantize_act_parity`'s `-ffp-contract=off` on non-MSVC hosts, `docs/JETSON_THOR.md`, `tools/thor/`, and every
bench-results record.

## The spill guard grew, and where

The guard is the one check whose numbers moved for a real reason. On the merged tree it first reported **22
violations on `sm_110`**, from three kernel keys — upstream's kernels, not a packaging mistake:

| Kernel key | recorded on v0.2.44 | measured on v0.2.45 | |
|---|---|---|---|
| `strata::kernels::{anonymous}::native_gu_multi_kernel` | stack 96 | stack **176** | +80 B |
| `strata::kernels::{anonymous}::native_down_multi_kernel` | stack 64 | stack **96** | +32 B |
| `strata::kernels::{anonymous}::tp_topk_band_v2_kernel` | — | stack 40 | new key |

The table was re-measured and merged the way it always is — max per key, never lowered — so the guard still fails on
anything that grows past today's numbers. **Stack use on `sm_110` went up**; that is stated rather than smoothed over,
and it has not been measured for speed effect on this part. After the merge: `3841 kernels on sm_110`, `514 use stack /
local memory`, `0 not allowed`, exit 0. Upstream's own `_INT3_ALLOWED` gap on `sm_121` is untouched and shows up only
on a two-architecture build; this validation build was `ARCHS=110`.

## Validation on the merged tree

Machine as in the header; `strata 0.1.97`; baseline `233fe3b3d`; candidate `ef553cdb5` + the alignment commit.
Everything below was run on this machine on 2026-12-29.

**Passed:**

- `ARCHS=110 JOBS=6 engine/spark/build_engine.sh` in a fresh build dir — exit 0 in 563 s, `strata 0.1.97`;
  `cuobjdump --list-elf` **106 `sm_110` cubins**, `--list-ptx` **106 PTX modules**; `strata-vision` links and its
  libraries are collected beside the engine.
- `cmake -DSTRATA_BUILD_TESTS=ON` on that build dir, `cmake --build --target pool_cores_test nv_defaults_test quantize_act_parity`,
  `ctest -R "pool_cores_test|nv_defaults_test|quantize_act_parity"` — **3/3 passed**. `pool_cores_test` prints this
  machine's own numbers: `14 logical processors, 14 physical cores by sysfs sibling lists, 14 by the pool's key`
  (without the pool fix this part reads 1).
- `python tools/check_cuda_spills.py build-sync45/libstrata_kernels.a` — `0 not allowed`, exit 0, after the re-measure above.
- `python -m pytest -q terminal/tests/terminal/test_linux_aarch64.py terminal/tests/terminal/test_release_matrix.py` —
  **32 passed**, both before and after the fixture/docs alignment.
- `python tools/check --only docs` — **7 passed** after fixing the `plans/` links (they resolved from the wrong folder)
  and regenerating `docs/bench-results/README.md` (`python tools/bench_results_index.py`), which is what now lists this folder.
- `python tools/check_no_ggml.py --sources` — **0 problems**.
- The files the merge actually touched on the Terminal side, run one by one — `test_feed_models`, `test_fix2_tui_0216`,
  `test_fix3_0212`, `test_fixapp_0217_stale_runtime`, `test_backend_mixed_pc`, `test_bench_stop`, `test_drafting_file_fit`,
  `test_drafting_slot_default`, `test_engine_library` — **all pass except one case** (below).

**Failed:**

- `python tools/check --only docs` on the merge commit alone — `links` and `bench results index` both failed: the fork's
  `plans/release-0.2.28-sor-notes.md` carried links that resolve from `docs/` rather than from `plans/`, and the bench
  index did not list the folders the fork added. Both fixed in the alignment commit; the failure is recorded because it
  was real and it came in with the fork's own earlier commits, not with the sync.
- `terminal/tests/terminal/test_drafting_slot_default.py::TheStart::test_the_ways_back` — fails on the merged tree
  (`('off', 'drafting is off; dropped --mtp, --spec-min-p')` where the test wants `('off', '')`), and fails
  **identically on a detached worktree of pure upstream `233fe3b3d`** on this machine, while passing on the fork's
  pre-sync `b20dd6742` (which carries the older version of that test). It is upstream's own red here, not damage from
  the sync, and it is left failing rather than patched: the test and the code that disagrees with it are both upstream's.

**Not run:**

- A fresh served-model throughput run on this tree: the machine was serving a model throughout the sync, and the fork's
  Thor speed tables are all from earlier revisions, listed below. This sync claims no new tok/s.
- `ARCHS="110;121"` (the release shape) and the full `tools/packaging/build_cuda_linux_aarch64.sh` feed package — the
  validation build was `ARCHS=110`, so the fat package's `BUILD.json` is not re-recorded here.
- The full `py-tests` step end to end: a background `pytest terminal/tests` pass was started and reached ~27%, but it
  includes `terminal/tests/snapshot`, which `py-tests` ignores and which needs **Node 24** (this machine has no
  `node`) — that group is where most of its failures were, and it is a separate step upstream runs itself. The
  targeted files above are what is claimed here.
- The full `python tools/check` step set (host typecheck/test/build, cmake-cpu, cuda-compile, hip-compile), HIP / SYCL /
  Metal builds and hardware, and the public quality suites (`quant_quality.py run`, `force_check.py gate`) — no model
  math, kernels, quantization or sampling changed in this sync; the touched code is build/packaging, docs, and the
  spill-guard table.

## What the Thor numbers in this fork were measured on

| Record | What it is |
|---|---|
| [`2026-11-05-community-jetson-thor-sm110`](../2026-11-05-community-jetson-thor-sm110/README.md) | the first Thor campaign, engine 0.1.56, incl. the older DeepSeek Coder set |
| [`2026-12-05-community-jetson-thor-sm110-0227`](../2026-12-05-community-jetson-thor-sm110-0227/README.md) | standard-suite cells across the served families |
| [`2026-12-06-community-jetson-thor-sm110-ctx`](../2026-12-06-community-jetson-thor-sm110-ctx/README.md) | context ladder 32K / 128K / 256K |
| [`2026-12-08-community-jetson-thor-sm110-accel`](../2026-12-08-community-jetson-thor-sm110-accel/README.md) | drafting and speed-switch ablations |
| [`2026-12-28-jetson-thor-sm110-deepseek-v41`](../2026-12-28-jetson-thor-sm110-deepseek-v41/README.md) | DeepSeek-V4.1-Flash-1214 IQ1_S + Engram on a second Thor: 199.71 GiB of weights on 122.8 GiB of memory, the context ladder, and the memory-that-did-not-come-back observation |
