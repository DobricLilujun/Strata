# DeepSeek-V4.1-Flash-1214 (GSQ-RCO) on a Jetson AGX Thor — what we actually measured

**Date:** 2026-12-28 · **Machine:** Jetson AGX Thor developer kit (`sm_110`, 20 SMs, 14 cores, 122.8 GiB unified
memory, L4T R38, driver 580.00, CUDA 13.0.48) · **Tree:** `DobricLilujun/Strata` `b8b10d07e` (upstream
`464a7bde8`, v0.2.44, engine 0.1.96)

Someone asking about Thor support asks about DeepSeek eventually, because it is the biggest model Strata has ever
shipped: **763B parameters, 384 experts**, quantised by ISTA Austria's DASLab with GSQ + RCO
(`ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF`) in IQ1_S (1.50 bpw), IQ1_M (1.75) and IQ2_XXS (2.00).

We did not get a throughput number out of this, and this page is the record of why — because "it did not run" is a
result about the machine, and it is the second time this page's first finding has been the reason something would not
run on this machine.

## 1. The DeepSeek engine on the ARM64 CUDA feed has no `sm_110` machine code

Strata shipped a `linux-aarch64` CUDA build of `strata-dsv41` as recently as **v0.2.42**
(`strata-dsv41-0.1.94-linux-aarch64-cuda-cuda13.tar.gz`, 526.6 MB). Its own `BUILD.json` says what it is:

```json
{"version": "0.1.94", "platform": "linux-aarch64", "backend": "cuda", "shape": "dsv41",
 "archs": "121a", "manifest_archs": ["sm_121", "compute_121"], "toolkit": "cuda13", "commit": "20026432573c"}
```

`121a` is the arch-accelerated spelling, and it is the only thing in the package. On the Thor:

| Census of `strata-dsv41` (official, v0.2.42, `linux-aarch64-cuda-cuda13`) | count |
|---|---|
| `sm_121a` cubins | 9 |
| `sm_110` cubins | **0** |
| PTX modules | **0** |

No PTX is the part that makes this a hard stop rather than a slow start: there is nothing for the driver to JIT, so
the machine code in the file simply does not apply to this device. Extracted to a cubin and loaded with the CUDA
driver API on the Thor, refusing:

```
device 0: sm_110, 20 SMs
strata-dsv41.1.sm_121a.cubin: REFUSED -> 209 no kernel image is available for execution on the device
```

The ARM64 CUDA feed was built for the DGX Spark and only the DGX Spark. That is the same wall this PR removes for the
main engine, hit from the other side.

## 2. Build it with a machine code for this card and the same kernels load

`tools/packaging/dsv41/build.py` already accepts the platform; nothing in `engine/src/dsv41` is x86-gated. The only
thing between the DeepSeek engine and this machine is the architecture list:

```sh
tools/packaging/dsv41/build.py --backend cuda --variant cuda13 --platform linux-aarch64 \
    --cuda-archs 110 --cuda-root /usr/local/cuda --jobs 3
# dsv41 package ok   (exit 0)
```

```json
{"version": "0.1.96", "platform": "linux-aarch64", "shape": "dsv41",
 "archs": "110", "manifest_archs": ["sm_110", "compute_110"], "commit": "b8b10d07e772"}
```

| Census of `strata-dsv41` (built here, `--cuda-archs 110`) | count |
|---|---|
| `sm_110` cubins | 9 |

The same kernel count as the official package, one machine code over. The same probe, same device:

```
device 0: sm_110, 20 SMs
strata-dsv41.1.sm_110.cubin: LOADS on this device
```

`strata-dsv41 --version` → `strata-dsv41 0.1.96 build b8b10d07e772` on the Thor. So the DeepSeek engine is not
missing anything Thor-specific in its kernels; it was never compiled for this card.

## 3. And the Terminal stopped setting it up in 0.2.13

Even with machine code, `strata launch` will not reach this model on 0.2.44. From `docs/DEEPSEEK41.md`, verbatim:

> Strata no longer runs DeepSeek V4.1-Flash. Version 0.2.13 was the last one that set it up and started it.

`feed_tool.py::carried_dsv41` keeps the feed's `dsv41` member frozen for the same reason ("Strata 0.2.13 and earlier
read it"). `STRATA_BUILD_DSV41` is `OFF` in `engine/CMakeLists.txt`, and the `launch` runner treats DeepSeek folders
as retired — `retired.folder_reason()` names the folder and its size, and never uses it. A Thor test therefore has to
drive the binary directly, which is what section 2 does.

## 4. The weights do not fit this machine — and this one is not a packaging bug

Sizes from the Hugging Face tree API for `ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF`, GiB (the model needs its
Engram file, loaded with `--engram`; it is one file shared by all three backbones):

| Backbone | GiB | + Engram | total on NVMe | fits 122.8 GiB unified? |
|---|---|---|---|---|
| IQ1_S (1.50 bpw) | 96.71 | 103.00 | **199.71** | no — 1.63× RAM |
| IQ1_M (1.75 bpw) | 112.73 | 103.00 | **215.73** | no — 1.76× RAM |
| IQ2_XXS (2.00 bpw) | 129.27 | 103.00 | **232.27** | no — 1.89× RAM |
| (Engram alone) | 103.00 | — | — | 0.84× RAM |

Two of the three do not fit with the Engram left out of the picture entirely; the smallest does not fit with the
Engram left out either (96.71 + KV + the runtime). This is not the Thor being small for its generation — it is the
same wall an RTX 4090 hits — but it does mean the Thor cannot hold even the smallest of these resident, and the
engine's answer has to carry the whole measurement:

```
[--vram-experts F] ... [--ssd-cache GB] [--ssd-policy lru|lfu|lfulru] [--mmap-experts on|off|auto] [--experts N|auto]
```

`ds4_model.hpp` sizes that cache itself when asked: *"auto (the RAM the process can get less a floor, at most 48 GB;
off below 4 GB)"*. On a Thor the auto cache would therefore be at most 48 GiB — under a quarter of the IQ1_S
backbone — so decode reads the rest off NVMe, and this machine reads NVMe at ~3.6 GB/s (measured on this machine:
a 51.7 GiB weights file read at 3634 MB/s during a model load). A Thor running IQ1_S is a storage-bandwidth measurement more than a compute
measurement, and it would be a real and interesting number, but it is not comparable to the resident-model numbers in
the rest of this folder, and it must not be quoted next to them as if it were.

## What was not measured

No tokens/s, no TTFT, no context-window curve for DeepSeek on the Thor. **No DeepSeek weights were ever loaded on
this machine.** Every claim above is a census, a build exit code, a driver-API result, a file size, or a line of this
repository's own source, and each is reproducible in the four blocks below.

A real Thor context sweep would need three things at once: machine code (section 2 — done here), a Thor with the
~200 GiB of NVMe free (the machine this page was written on had 54 GiB; the second Thor has 715 GiB), and a way to
move 200 GiB onto it. The ladder is already defined in `terminal/strata_control/dsv41_family.py`:

```python
CONTEXTS = (4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576)
```

## Reproduce

```sh
# the official ARM64 CUDA DeepSeek package, as shipped
curl -fsSLO https://github.com/Niko1221/Strata/releases/download/v0.2.42/strata-dsv41-0.1.94-linux-aarch64-cuda-cuda13.tar.gz
tar xzf strata-dsv41-0.1.94-linux-aarch64-cuda-cuda13.tar.gz
cat BUILD.json
cuobjdump --list-elf  ./strata-dsv41 | grep -oE '\bsm_[0-9]+a?\b' | sort | uniq -c
cuobjdump --list-ptx  ./strata-dsv41 | grep -oE '\bcompute_[0-9]+\b' | sort | uniq -c   # empty

# build the same engine for this card
tools/packaging/dsv41/build.py --backend cuda --variant cuda13 --platform linux-aarch64 \
    --cuda-archs 110 --cuda-root /usr/local/cuda --jobs 3

# and ask the driver, from the Thor itself, which cubins it will take
cuobjdump -xelf all ./strata-dsv41 && cd .. && nvcc -o loadprobe loadprobe.cu -lcuda && ./loadprobe <FILE>.cubin
```
