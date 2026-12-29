# DeepSeek-V4.1-Flash-1214 (GSQ-RCO) on a Jetson AGX Thor — what we actually measured

**Date:** 2026-12-28 · **Machine:** Jetson AGX Thor developer kit (`sm_110`, 20 SMs, 14 cores, 122.8 GiB unified
memory, L4T R38, driver 580.00, CUDA 13.0.48) · **Tree:** `DobricLilujun/Strata` `b8b10d07e` (upstream
`464a7bde8`, v0.2.44, engine 0.1.96)

Someone asking about Thor support asks about DeepSeek eventually, because it is the biggest model Strata has ever
shipped: **763B parameters, 384 experts**, quantised by ISTA Austria's DASLab with GSQ + RCO
(`ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF`) in IQ1_S (1.50 bpw), IQ1_M (1.75) and IQ2_XXS (2.00).

We did not get a throughput number out of this on the first machine, and the first half of this page is the record of
why — because "it did not run" is a result about the machine, and it is the second time this page's first finding has
been the reason something would not run on this machine. The second half is what happened when the same model was
brought up on the second Thor, which had the free NVMe: **it runs, and here is what a 763B MoE does on twenty SMs.**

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

## What this proved, and what was still missing

No tokens/s, no TTFT, no context-window curve for DeepSeek on the Thor **at the time this section was written**.
**No DeepSeek weights were ever loaded on this machine.** Every claim above is a census, a build exit code, a
driver-API result, a file size, or a line of this repository's own source, and each is reproducible in the four blocks
below. The three things a real Thor context sweep needs were named there, and section 5 has the two that were still
missing at that point — the free NVMe and the 200 GiB — arriving on the second Thor.

A real Thor context sweep would need three things at once: machine code (section 2 — done here), a Thor with the
~200 GiB of NVMe free (the machine this page was written on had 54 GiB; the second Thor has 715 GiB, and that is where
section 5 ran), and a way to move 200 GiB onto it. The ladder is already defined in
`terminal/strata_control/dsv41_family.py`:

```python
CONTEXTS = (4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576)
```

## Reproduce (sections 1–4)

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

## 5. The same weights running on the second Thor: measured

Everything above is one machine's story. The second Thor in this fleet (`sedanrobot1@10.6.32.13`, same developer kit,
same L4T R38 / driver 580.00, 715 GiB of NVMe free where the first had 54) has the two remaining prerequisites, so the
model was brought up there and measured. This is **the first measurement of the 1214 release on a Thor** — the family
itself has been through this machine once before, and section 5.4 lines the two up.

### 5.1 Provenance: the weights are the ones Hugging Face published

`ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF` @ `main`, pulled with a 12-parallel 64 MiB-chunked `curl` + stdlib
downloader (`tools/thor/hfget.py`) because this machine has no `pip`, no `hf`, no `aria2c`. Every file's SHA-256 was
compared with the LFS object id the Hugging Face tree API reports, and every file matched:

| File | GiB | sha256 (first 16) |
|---|---|---|
| `…-GSQ-RCO-IQ1_S-00001-of-00005.gguf` | 0.01 | `ff517301221edbf1` |
| `…-GSQ-RCO-IQ1_S-00002-of-00005.gguf` | 19.25 | `57b587cdfea6fcb3` |
| `…-GSQ-RCO-IQ1_S-00003-of-00005.gguf` | 17.81 | `5579211f9f7efe8c` |
| `…-GSQ-RCO-IQ1_S-00004-of-00005.gguf` | 36.73 | `888a290b3c346218` |
| `…-GSQ-RCO-IQ1_S-00005-of-00005.gguf` | 22.91 | `d7b32ac2e780d6fe` |
| `…-Engram-IQ4_NL.gguf` | 103.00 | `ddac0174e07f396d` |

**199.71 GiB in 1835 s: 112 MB/s sustained.** That retires a number this project quoted earlier — the same machine had
been reported reaching Hugging Face at ~149 B/s. It was never the link. `huggingface.co` answers with AAAA records here
and the box's IPv6 path stalls, so a request can hang in connect until a timeout, and a two-second sample of a few
hundred bytes measures the TLS handshake, not the pipe. With IPv4 forced and one 8 MiB range: 8 parallel streams
128 MB/s, 12 parallel streams 768 MiB in 0.27 s. **Hugging Face is a usable source on these machines.**

### 5.2 What the engine decides to do with 199.71 GiB on 122.8 GiB

The engine was the section-2 build (`strata-dsv41 0.1.96 build b8b10d07e772`, `archs: 110`), run as
`--model …-00001-of-00005.gguf --engram …-Engram-IQ4_NL.gguf --max-context 131072 --mmap-experts on --ssd-cache 40
--experts 6 --serve`. Its own opening lines are the layout:

```
ds4: experts per word: 6 (full quality)
ds4: the experts VRAM leaves over (~47.0 GB) are read in place from the model's files (--mmap-experts on)
     (58.1 GB of RAM free to keep them: … prompts in chunks of 32768)
ds4: RAM store: up to 3893 slots of 10.3 MB (40.0 GB), policy 0, 8 reader threads, unbuffered reads
ds4: CUDA0 layers [0, 39] + head: weights 5.86 GB, experts 50.96 GB (7949 of 15360 in VRAM), 47814 MiB free
ds4: 7411 routed experts on the CPU lane (47.3 GB, in place in the model's files), 12 threads
INFO context=131072 kv=fp4 kv_resident=131072 expert_slots=7949 engine_kind=ds4 cpu_experts=7411 ram_experts=0
```

So: dense weights and **7949 of 15360 routed experts live in VRAM** (50.96 GB), the other **7411 experts (47.3 GB) are
read in place out of the GGUF through a 40 GB LRU store** with unbuffered reads, and the KV is `fp4` and resident for
the full 131072. `--experts 6` is the model card's ACTIVE_EXPERTS; the engine's own default is 5 and it calls that
"faster mode", so a default DeepSeek-on-Thor run is a smaller model than the architecture.

### 5.3 The ladder

`tools/thor/ds4_serve.py` drives the engine's own protocol over a named fifo and reads the `DONE` line:
`DONE <generated> <prompt> <prompt ms> <decode ms> <stop|length|cancel> 0 0 <reused> 0 0`. Two disciplines matter:
**`STRATA_DS4_REUSE=0`**, because the engine reuses the conversation state when a prompt continues it, which would
turn every longer prompt into a cheap extension of the shorter one measured before it (the `reused` column below is 0
in every row, as it must be); and a prompt of `context − 128 − 64` tokens, so the generation fits the window being
measured. Prompts are synthetic random token ids in `2000…100000`.

| Context window | Prompt read | Prefill | Decode | Prompt time | Decode time | stop | reused |
|---|---|---|---|---|---|---|---|
| 4 096 | 3 904 | **137.4 tok/s** | 8.7 tok/s | 28.4 s | 14.6 s | length | 0 |
| 16 384 | 16 192 | **216.5 tok/s** | 12.7 tok/s | 74.8 s | 10.1 s | length | 0 |
| 32 768 | 32 576 | **227.8 tok/s** | 12.6 tok/s | 143.0 s | 10.2 s | length | 0 |
| 65 536 | 65 344 | **260.0 tok/s** | 12.9 tok/s | 251.3 s | 9.9 s | length | 0 |
| 131 072 | 130 880 | **272.1 tok/s** | 12.7 tok/s | 481.1 s | 10.1 s | length | 0 |

![DeepSeek-V4.1-Flash context ladder on a Jetson AGX Thor](../../images/thor-deepseek-ctx.png)

Prefill **rises** with the window rather than falling: the first request runs while the expert store is empty, and by
128 K the routing has settled. The same effect is visible inside the first request in the engine's `STAT` stream —
80 checkpoints, from `tok_s=2.73 vram_hit=0.5292 disk_mb=493.261 promo=8.000` to `tok_s=12.66 ms_tok=79.00
vram_hit=0.9542 disk_mb=17.773 promo=0.732`. Decode per token goes from 366 ms to 79 ms as expert lookups that started
on NVMe (493 MB in the first checkpoint) end up in VRAM: **95.4% of expert lookups are VRAM hits at steady state.**
The 4 K row therefore carries the cold cost and every row after it is warm; that is the order the ladder ran in, and
it is why the 4 K decode figure is 8.7 and not 12.7.

### 5.4 Against the one DeepSeek Thor measurement this project already had

The 2026-11-05 campaign served `DeepSeek-V4.1-Flash-1017`, the ISTA-DAS **Coder** set in IQ2_XXS (191 GB download), on
the first Thor under `strata-dsv41` 0.1.56 — same engine family, older release, different quant, and a 7680-expert
model against 1214's 15360 (`maxn/ds-coder-8k.md`, `maxn/ds-coder-64k.md`). Both rows below are cold-cache for their
first cells, which is where the comparison is cleanest:

| Set | Weights | Experts resident in VRAM | Prompt tok/s | Decode tok/s |
|---|---|---|---|---|
| V4.1-Flash-**1017** Coder IQ2_XXS, 0.1.56 | 191 GB | 4054 / 7680 = 35.29 GB (53%) | 87.6 @ 512 · 182.7 @ 4K · 330.0 @ 16K · 356.4 @ 32K | 8.8 · 10.2 · 17.2 · 14.7 |
| V4.1-Flash-**1214** IQ1_S + Engram, 0.1.96 | 199.71 GiB | 7949 / 15360 = 50.96 GB (52%) | 137.4 @ 3.9K · 216.5 @ 16K · 227.8 @ 33K · 272.1 @ 131K | 8.7 · 12.7 · 12.6 · 12.9 · 12.7 |

Two things come out of it. The **placement ratio barely moved** (53% → 52% of experts in VRAM) while the expert count
doubled, which is why decode stayed in the same 9-17 tok/s band the CPU-lane split has always produced on this part.
And the 1214 read rates do **not** keep the 1017's rise past 32K (356 → 272): the newer set is a wider MoE with the
same VRAM share, so the prompt read stops improving where the older one was still climbing. It is a two-machine,
two-release, two-quant comparison and not a controlled A/B — no engine-flag sweep was run against both — but it is the
shape of the answer, and it is consistent on both machines.

### 5.5 What these numbers are, and what they are not

* **This is a storage-and-placement measurement, not a resident-model one.** 199.71 GiB of weights on 122.8 GiB of
  memory cannot be resident; ~47 GB of experts are streamed from NVMe behind a 40 GiB LRU. Quote it next to the
  resident-model tables in this folder as what it is, and not against them.
* **Synthetic prompts.** Random token ids exercise the real read path (routing, engram lookups, the expert cache, the
  `fp4` KV) but carry no text; this says nothing about output quality and nothing about shared-prefix behaviour, which
  was deliberately switched off. A real chat workload with a cached prefix would look much better than these rows, and
  a real workload with random access would look similar.
* **One conversation, one slot, 128 tokens generated.** No `--parallel`, no batching. Decode is per-conversation.
* **IQ1_S**, the 1.50 bpw backbone: the smallest of the three, and the only one attempted.
* **No cross-machine comparison.** No DeepSeek number was measured on a DGX Spark or any CUDA x86 host in this
  project, so there is no ratio to quote from these rows.

### 5.6 One thing went wrong afterwards, and it is worth recording

After the run the engine was killed (`QUIT`, then the process). Memory did not come back. `tegrastats` on that machine
then read `RAM 99091/125772MB (lfb 626x4MB)` with total userspace RSS **2.3 GB** and `nvidia-smi
--query-compute-apps` empty — about 85 GB charged to the system and owned by nothing a process table can see. The
practical consequence: that Thor's own serving container stopped starting, with its planner refusing its configured
cache —

```
[server] error: --expert-cache 16384: only 8073 fit (16.06 GiB free, 700 MiB reserve); use a smaller value or auto
```

before the run that number was comfortable. Ten hours later it was unchanged — `RAM 99120/125772MB`, total
process RSS 2.6 GB — so this is not the kernel being slow to reclaim. A graceful `systemctl reboot` reclaimed it in
full: the first `tegrastats` sample 30 s after boot read `RAM 2074/125772MB`, and the serving container then came back
on its original flags (`HTTP 200`, `weights loaded, ctx=1048576`, the arithmetic smoke answering `391`).

**This is an observation with numbers, not a diagnosis**: a driver-side memory pool and a leak look identical from
here, and the reboot only proves the memory sat below the process table. What is established is the sequence — 50.96 GB
of experts uploaded on a Tegra unified-memory device, the process killed, ~50 GB not returned for at least ten hours, a
second process unable to allocate what it had allocated minutes earlier, all of it recoverable by one reboot — and the
practical rule: **on a Thor, a model of this class gets started and stopped once per session, not repeatedly, unless a
reboot is on the table.**

### 5.7 Reproduce section 5

```sh
# 200 GB without pip, aria2c, or the hub Python client: 12 workers, 64 MiB ranges, resume, and
# a sha256 against the LFS object id before any part is concatenated
python3 tools/thor/hfget.py ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF main ~/dsv41-models \
    DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf \
    DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf \
    DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00002-of-00005.gguf \
    DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00003-of-00005.gguf \
    DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00004-of-00005.gguf \
    DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00005-of-00005.gguf

# the context ladder against the engine's own protocol
STRATA_DS4_REUSE=0 python3 tools/thor/ds4_serve.py \
    --bin ~/dsv41-engine --models ~/dsv41-models --out ~/dsv41-run \
    --ctx 4096,16384,32768,65536,131072 --decode 128 --ssd-cache 40 --experts 6 --max-context 131072

# the figure
python3 tools/thor/make_dsv41_figure.py
```

Raw records: `results-thor1.json` (the `DONE` rows), `serve-thor1.txt` (the engine's `INFO` / `STAT` / `DONE` stream).
