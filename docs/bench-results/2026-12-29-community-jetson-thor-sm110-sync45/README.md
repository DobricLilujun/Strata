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

---

## The full `tools/check` step set, run on this machine after the sync

`python tools/check --jobs 6` on the merged tree: **1 passed, 5 failed, 8 not run** (of 14 steps). That
line would mislead on its own, so each step is written with what it actually was, and every failing set
was replayed on a **detached worktree of unmodified upstream `233fe3b3d`** on this same machine before
anyone called it damage. That comparison is the one this fork's own `docs/JETSON_THOR.md` had flagged as
never done ("they were **not** re-baselined against unmodified `main` in this pass").

| step | result | what it is here |
|---|---|---|
| `cmake-cpu` | failed | 294/301 ctest; the 7 failures are upstream's - below |
| `cmake-metal` | not run | the Metal engine is macOS-only |
| `cuda-compile` | not run → **passed** | first pass said "no CUDA toolkit (nvcc is not on PATH…)": a non-login shell on this machine has no CUDA bin dir. Re-run with nvcc on PATH and `STRATA_CHECK_CUDA_ARCHS=110;121`: **passed, 16m16s**. The "not run" was this session's PATH, not the tree |
| `hip-compile` | not run | no ROCm / HIP SDK on a Tegra box |
| `py-tests` | failed | 7431 passed, 102 skipped, 2974 subtests passed, 37 failed in 56m42s - below |
| `py-serve` | failed | does not finish here as one step; run in four shards it is 13 failures, all upstream's - below |
| `py-tools` | failed | 3009 passed, 53 skipped, 21 failed in 8m45s - below |
| `py-optional` | not run | `torch` is not installed for this venv (the dflash2 / trellis tool tests need it) |
| `host-typecheck`, `host-test`, `host-build`, `snapshot` | not run | Node.js >= 24.12 is not installed on this machine |
| `docs` | **passed** | 7/7 |
| `app-gate` | failed → failed, but completed | first pass hit its 900 s budget; re-run at 3× it ran to the end and reported 4 failures - below |

### Every failure here is upstream's or this machine's, measured rather than assumed

- **`cmake-cpu`: the same seven tests, on this machine, on pure upstream.** Merged tree: `neon_dot_cmp`,
  `neon_dot_cmp_nonfinite`, `t32_dense_exact_test`, `attn_pre75_pipe_test`, `amd_community_test`,
  `amd_community_test_dot_off`, `gfx12_extra_test`. Pure upstream: those seven, with the same ctest
  numbers. The fork's pre-sync tree (`b20dd6742`) failed five, and the difference is inside upstream's own
  history, not ours: `arch_defaults_test` was failing pre-sync and passes now, and the three AMD/RDNA
  ones fail only in current upstream. Nothing in that list arrived with the sync. The NEON pair is the
  ARM64 kernel finding already filed upstream; `amd_community_test*` / `gfx12_extra_test` assert
  expectations about AMD parts on a machine that has never seen one.
- **`py-tests`: of the 32 distinct failing ids, 29 fail identically on pure upstream.** The other three
  (`test_bench_term_0213_qatui.py`, `test_engine_deps.py`, `test_hip_start_follows_config_card.py`, one
  case each) each **pass on their own on the merged tree**, so they are suite-order dependent. Nothing to
  attribute to this branch.
- **`py-tools`: 16 distinct failing ids, and all 16 fail identically on pure upstream** - the Mac and
  Windows tool tests (`test_setup_mac`, the `test_strata_mcp` Mac catalog, `test_check_msvc_env`, the
  ModelScope download ones) asserting behaviour an ARM Linux box does not have.
- **`app-gate`: 4 failures, and pure upstream prints the same four, message for message**
  (`intel-arc-16gb / glimmer: no size could be planned…`, and "has no AMD ROCm / HIP engine in this
  release yet" for `deepseek41`, `glimmer`, `nemochonk`). These are planner expectations about AMD and
  Intel Arc cards, asserted for machine profiles this box does not have.
- **`py-serve`: 13 failures, all of them upstream's; and the step's timeout is this machine's.** As one
  step it was killed twice, at its 1800 s budget and then at 5400 s (both times with the run ~94%
  through). `tools/check` has `--shard I/N` for machines with short job limits, and sharded the whole step
  runs in a quarter of the time: shard 1 `922 passed, 29 skipped`, shard 3 `742 passed, 15 skipped` - both
  **passed**; shard 2 has 1 failure, and shard 4 has 12, all twelve of them sub-cases of one test
  (`serve/test_vision_elastic_http.py::EncoderFailureHTTP`, three endpoints x stream x retry). The OpenCC
  one and all twelve encoder sub-cases reproduce on pure upstream (`1 failed in 0.68s` and
  `12 failed, 3 passed in 2.79s` respectively).
  The stall was then named rather than left open. The same file set run with `-v` stops mid-file at
  `serve/test_vision_workdir.py`, and one case in it hangs on its own:
  `RunningReader::test_a_picture_is_read_after_the_folder_of_a_running_reader_returns` gets no further than a
  90 s cap on the merged tree, and **the same 90 s cap on pure upstream `233fe3b3d`** - `rc=124` both times,
  while its two siblings in the same class finish inside 60 s. Inside the step the interrupt lands in the
  serve loop at `terminal/serve/server.py:13186`. An upstream hang, one pytest invocation to reproduce, and
  the reason `py-serve` does not complete here as a single step.

So on the steps a Thor can actually run, the sync moved this fork from "red here" to "exactly as red as
upstream", plus one test (`arch_defaults_test`) that upstream fixed underneath us.

## The fat arm64 CUDA package: 110 **and** 121, with the 580.00 floor

`COMMIT=d83096657 PKGVER=0.2.45-sor JOBS=6 tools/packaging/build_cuda_linux_aarch64.sh` - 17m36s, exit
0. This is the upstream shape (`ARCHS="110;121"`), not the fork's older single-card build.

- `out-pkg-110-121/0.2.45-sor-linux-aarch64-cuda-cuda13/` - **1032.6 MiB, 10 files**, manifest sha256
  `93480afb72eade5b25b3a1371421104058ba2ac08b5d45a9c0b162a0a0f21f53`.
- `engine-component.json`: `archs: [sm_110, sm_121, compute_121]`, `min_driver.nvidia: "580.00"`,
  `build_id: release-0.2.45-sor-cuda13-13.0-aarch64-d83096657979`. The driver floor is the one thing still
  fork-only: upstream's arm64 packages name 580.65, which Jetson L4T R38 does not report, so this is the
  one a Thor can install - the thing PR #12097 asks for.
- `BUILD.json`: `archs 110;121`, `ptx true`, `cuda 13.0`, `portable true`, `vision_archs 110;121`.
- `cuobjdump --list-elf strata`: **106 `sm_110` cubins and 114 `sm_121` cubins**; `--list-ptx strata`:
  109 PTX modules, all `sm_121` (what the manifest calls `compute_121`); `strata-vision` one cubin of each
  and one PTX. So the Thor half is native cubin, as the docs say - there is no `sm_110` PTX in the fat
  package, and Thor does not need one. The single-architecture `ARCHS=110` build used for the test runs
  above: 106 cubins, 106 `sm_110` PTX modules.
- All 9 manifest files re-hashed here: **0 with a wrong sha256, 0 with a wrong byte count**. The build's
  own closure check passed: "every imported library is bundled or belongs to the OS / GPU driver".
- Symbols kept outside the package: `symbols/strata-engine-0.2.45-sor-linux-aarch64-cuda-cuda13/`
  (`strata.debug` 201.2 MiB, build-id `47532f1c14a3cfba895720ce1c744ed7c7c52bdf`; `strata-vision.debug`
  5.1 MiB).

Nothing was signed, uploaded, or pushed to a feed: this is the build and its verification.

## Serving throughput, re-measured on the engine this sync produced

The 2026-12-08 acceleration campaign could not serve `qwen3.8-flash-next-iq3_s` on the released engines at
all - `A:iq_rel`, `B:iq_off` and `B:iq_mtp4` are `engine_did_not_start` in that record's `manifest.json`,
which is why only one IQ3_S standard-v1 row exists there. On the engine built from the synced tree
(`strata 0.1.97`, `ARCHS=110`) the same model, the same launch config and the same engine arguments start
and serve: healthy after 25 s (`iq_off`) and 25 s / 20 s (`iq_df2`).

The measurement reuses that campaign's own driver (`tools/thor/accel_campaign.py`) and changes exactly one
field - the launch config's `exe`, pointed at `out-sync45/engine/strata` - so the two records differ only
by the engine that produced them. `tools/thor/recheck_sync45.py` is that override plus a manifest entry;
it is committed here so the numbers can be re-made.

`serving-smoke`, context 32768, 4 slots, 4-way concurrency:

| arm | serial output | serial p95 TTFT | mixed output | mixed p95 TTFT |
|---|---|---|---|---|
| `iq_off` (`--spec 2`, no drafter) | 31.04 tok/s | 0.184 s | **38.03 tok/s** | 1.806 s |
| `iq_df2` (dflash2) | **38.88 tok/s** | 0.186 s | 35.35 tok/s | 1.896 s |

Drafting is worth +25% on single-stream decode and is not worth it at four-way concurrency - the drafter
spends the same slot budget the requests need. Same shape the December campaign found, now on the current
engine.

`standard-v1` (custom track), `prompt_tps` median of 3 at concurrency 1:

| cell | 2026-12-08 `iq_df2` (released 0.1.61 engine) | today `iq_df2` (0.1.97 synced) | today `iq_off` |
|---|---|---|---|
| `short` | 94.4 | 112.5 | 144.0 |
| `prompt-4k` | 894.6 | 1022.3 | 1082.3 |
| `prompt-16k` | 1122.1 | 1230.4 | 1246.6 |

Prefill on the current engine sits 10-20% above the December record for the same model and settings.

Two things that table does not claim. The bench exits **6**, not 0: `standard-v1` on this tree refuses to
certify the run - "Why this is not a complete standard result: - no model file could be hashed" - because
the launch config names a pack plus two GGUF shards rather than one hashable model file. The numbers are
written out in full (`arms/*-std/results.json`) and are comparable with the December row for that reason;
they are not a standard result and the harness will not let them be called one. And `iq_off` being ahead
of `iq_df2` on prefill is not a claim about drafting: prefill does not use the drafter, and the two rows
are separate server lifetimes.

Memory: the driver's own `free_gib_before` reads 73.5 then 101.3 GiB for `iq_off`, 95.9 then 100.1 GiB for
`iq_df2`. The basalt service was stopped for this and put back: HTTP 200 fifteen seconds after the restart
command, and a chat completion afterwards returned a normal `finish_reason=length` with usage and timings.

## What this pass did not settle

- The `py-serve` hang is reproduced but not diagnosed: `test_vision_workdir.py::RunningReader::
  test_a_picture_is_read_after_the_folder_of_a_running_reader_returns` blocks with a child process in
  `pipe_read` and the test process in `futex_wait_queue`. Which side of the pipe is at fault was not
  established, and it fails the same way on unmodified upstream.
- Windows, macOS/Metal, HIP and SYCL were not built anywhere: this machine cannot. `py-optional` and the
  four Node steps are environment gaps on this box, not results.
- No served-model throughput was taken for the other Thor models this time: only the one model this
  machine had on disk and could load while everything else was rebuilt.
- After the raw-artifact commit, `tools/check --only docs` went red on the pushed branch: the generated
  `docs/bench-results/README.md` index was stale against the newly committed run folders. Fixed by the
  regeneration in this commit - a reminder that adding folders under `docs/bench-results/` is only
  finished once `tools/bench_results_index.py` has been run.
