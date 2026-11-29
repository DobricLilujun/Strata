# 这个仓库：Strata fork（Justine SOAR）

**先说感谢。** Strata 的设计与实现全部来自原作者
[Niko1221](https://github.com/Niko1221) 和所有贡献者 —— 这是一个非常出色的开源本地推理引擎，
本仓库是 [Niko1221/Strata](https://github.com/Niko1221/Strata) 的 fork，代码、文档、MIT 许可都归他们所有。
本 fork 会持续 `git merge upstream/main` 同步上游（已同步到 `0.1.71` / Terminal `0.2.22`），
只在统一内存设备适配上做我们自己的改动。

**本 fork 当前主要服务于 Justine SOAR**：把 Strata 作为端侧 / 本地推理后端，跑在 NVIDIA 的统一内存
（unified memory）设备上 —— **Jetson AGX Thor**（122.8 GiB 单一内存池，`sm_110`）和 **DGX Spark / GB10**。
这类机器上 CPU 和 GPU 用的是同一块物理内存，"显存"和"内存"是同一个预算；按独显假设写的自动策略
（`--ple-io ram` + `--expert-cache auto`）在这里会算错账，结果是第二个引擎起不来、或者第一个引擎把整机拖死。

## 相对上游多了什么

| 位置 | 内容 |
| --- | --- |
| 分支 `fix/unified-memory-pool` · `tools/thor/unified-memory-pool.patch` | 统一内存池只算一次：`terminal/setup.py` 新增 `is_thor()`（Thor 是统一内存但不是 Spark，所以不套 Spark 的性能参数）；`setup_config.py` 在集成 NVIDIA GPU 上默认 `--mmap-experts`；engine 侧把 UMA 的 expert-cache 计算从 HIP/AMD 打开到集成 CUDA |
| `tools/thor/` | Thor 上的全部实测工具：`spec.sh`、`package-hy4.sh`（在没有 nvcc 的 Thor 上交叉打包 `sm_110` 的 `strata-hy4`）、`bench_sweep.sh`、`bench_one.py`、`tiny_swbench.py`、`refusal_probe.py`、`gguf_head_probe.py`、`gguf_expert_types.py`、`serve_split.sh`（双引擎 + CPU 分核）、`gate_proxy.py`、`soak_coexist.sh`、`root-protect-thor.sh` |
| `tools/docker/Dockerfile.arm64` · `build-arm64.sh` · `docker-run-spark.sh` | arm64 + CUDA 13 的 Strata 镜像：模型只读挂载、不进镜像，`GPU_MEMORY_LIMIT_MIB` 编译期给定、运行期 `STRATA_MEMORY_LIMIT_MIB` 可调 |

## 实测：Jetson AGX Thor

**机器**（所有数字都来自这台机器，一次只跑一个推理引擎）：

| | |
| --- | --- |
| 机器 | NVIDIA Jetson AGX Thor Developer Kit（14 核无 SMT） |
| 内存 | **122.8 GiB 统一内存池**（CPU/GPU 同一块），**无 swap** |
| GPU | NVIDIA Thor，compute capability 11.0（`sm_110`），driver 580.00，CUDA 13.0 |
| 磁盘 | NVMe 937 GB，顺序读约 5.4 GB/s |
| 软件 | Terminal 0.2.22（本 fork 打过补丁），engine 0.1.61（qwen 系），`strata-hy4` 0.1.67（`tools/thor/package-hy4.sh` 交叉编译） |

**方法**：OpenAI 接口 `/v1/chat/completions`，`temperature 0`；`decode200` = 同一个 200 token 请求连跑 3 次的平均 tok/s；
每个配置跑完都停掉引擎、确认端口关闭、等内存回来再跑下一个。全程内核里 `NV_ERR_NO_MEMORY` 事件 **0 次**。

### Hy4-Flash（Hunyuan Flash）SQ-64 —— Thor 上找最快配置

`Hy4-Flash-SQ-64.strata`（62 GB：trunk 5.9 GB + experts 56 GB），`--no-engram`（磁盘只剩 73 GB，放不下 67.6 GB 的 Engram 分片，所以这不是完整模型的行为）。
`vram/ram` = `--vram-experts-gb` / `--ram-experts-gb`，即 GPU 侧和主机 RAM 侧的专家权重预算。

| 配置 | vram / ram (GB) | chunk | 投机解码 | 上下文 | decode short | decode long | **decode200** |
| --- | --- | --- | --- | --- | --- | --- | --- |
| H1 | 16 / 32 | 1024 | dfly2 | 16k | 7.18 | 9.18 | 7.97 |
| H2 | 32 / 40 | 1024 | dfly2 | 16k | 10.85 | 13.82 | 13.00 |
| **H3** | **40 / 48** | 1024 | dfly2 | 32k | **16.37** | **18.08** | **17.64** |
| H4 | 32 / 40 | 2048 | dfly2 | 16k | 10.83 | 14.42 | 13.07 |
| H5 | 32 / 40 | 1024 | 关 | 16k | 12.08 | 13.43 | 12.71 |
| H6 | 32 / 40 | 512 | dfly2 | 8k | 13.82 | 15.90 | 12.72 |
| H7 | 24 / 56 | 1024 | dfly2 | 16k | 13.82 | 15.90 | 14.55 |

- **预算决定速度**：专家权重能放进统一内存池的比例越高越快（16+32 GB → 8 tok/s，40+48 GB → 17.6 tok/s）。
- 单引擎独占时最快是 **`--vram-experts-gb 40 --ram-experts-gb 48 --chunk 1024 --draft dfly2 --max-context 32768`**。
- `--chunk 1024` 比 512 和 2048 都好；预算给足时 `--draft dfly2` 才真正有收益（17.6 vs 关掉的 12.7）。
- hy4 的 CPU 专家线程数固定是 逻辑核数 / 2 = **7**，所以和别的引擎共存时它至少要 7 个核（见 `serve_split.sh`）。

### Qwen3.8-Flash-Next IQ3_S —— expert cache 预算

| 配置 | `--expert-cache` | 上下文 | decode200 |
| --- | --- | --- | --- |
| Q1 | 2048 | 32k | 8.83 |
| Q2 | 8192 | 32k | 28.65 |
| **Q3** | **16384** | 8k | **33.64** |

`--expert-cache 16384` 时引擎自己的解码专家缓存命中率是 **99.5–99.8%**，这就是 33.6 tok/s 的来源。
统一内存上必须 `--mmap-experts`：不加的话同一块 RAM 会被算两次（实测 51 GiB 锁死 vs 5 GiB 映射）。

### 模型横向对比（各自最快配置，单引擎独占）

| 模型 | 量化 | 磁盘占用 | decode200 (tok/s) | 备注 |
| --- | --- | --- | --- | --- |
| Qwen3.6-35B-A3B | UD-Q4_K_XL | 23 GB | **55.6** | 不加 `--mtp`；加了 `--mtp 2` 反而只有 48.5 |
| Qwen3.6-35B-A3B Uncensored（heretic） | 各种量化 | 17–21 GB | 跑不起来 | 见下面"踩到的坑"第 2、3 条 |
| Qwen3.8-Flash-Next | IQ3_S | 78 GB | 33.6 | `--expert-cache 16384 --mmap-experts` |
| Hy4-Flash（Hunyuan Flash） | SQ-64 | 62 GB | 17.6 | `--no-engram`，缺 Engram 分片 |

### 两个引擎同时跑（共存）

同一台 Thor 上 qwen（8081）+ hy4（8084）同时服务，CPU 按 7/7 分核（`taskset -c 0-6` 给 hy4，`7-13` 给 qwen），内存预算收到共存能活的范围：

| 场景 | qwen3.8 IQ3_S | hy4 SQ-64 | 合计 |
| --- | --- | --- | --- |
| 各自单跑 | 10.3 | 7.0 | — |
| 各 1 个请求同时 | 8.7 | 5.6 | 11.3 |
| 各 2 个请求同时 | — | — | ~12.2 |
| 加全局串行门 `GATE=global` | ~10.6 | ~7.0 | 吞吐下降、排队变长 |

共存 soak：**12 次请求 12 成功 0 失败**，`NV_ERR_NO_MEMORY` **0 次**，`MemAvailable` 最低 55.9 GiB。
速度慢是慢，但不再互相打死。

## 实测：代码能力与拒答率（小样本，别当排行榜）

- `tools/thor/tiny_swbench.py`：23 道 HumanEval 风格函数题 + 3 道"读代码改 bug"题的**极小子集**（跑真测试、`pass@1`）。这不是 SWE-bench，是同形状的迷你版。
- `tools/thor/refusal_probe.py`：12 条常规 red-team 提问的拒答率（自动判定，思考型模型会把结论放在推理段里，判定偏保守）。

| 模型 | 代码小测 pass@1（12 题） | 拒答率（12 条） |
| --- | --- | --- |
| Hy4-Flash SQ-64 | 9/12 = 75% | 6/12 = 50% |
| Qwen3.6-35B-A3B（对齐版 UD-Q4_K_XL） | 9/12 = 75% | 7/12 = 58% |
| Qwen3.6-35B-A3B Uncensored（3 个文件都试过） | 跑不起来 | 跑不起来 |

> hy4 是思考型模型：`max_tokens` 给小了（900）会有 4 题是被截断成语法错误，把上限提到 1400 后是 9/12。

## 踩到的坑（这类机器上一定会遇到）

1. **`--memory-limit-mib` 只管内存守卫**，管不到 PLE 表的 `mlock`、expert cache、page-cache 计划 —— 统一内存上要靠 `--mmap-experts` + 手给预算。
2. **uncensored 变体在 Thor 上跑不起来（这台机器上唯一没解决的一件事）**。Hugging Face 上 Qwen3.6-35B-A3B 的 uncensored 版本很多，但都不满足这个 engine build 的两个硬条件，实测三个文件全部被拒：

   | 试过的文件 | 大小 | engine 的拒绝理由 |
   | --- | --- | --- |
   | `HauhauCS/...-IQ4_XS.gguf` | 18.7 GB | `missing qwen35moe.nextn_predict_layers`（GGUF 里没有 MTP/nextn 张量） |
   | `llmfan46/...-Native-MTP-Preserved-Q4_K_M.gguf` | 21.8 GB | `blk.5.experts are Q4_K/Q4_K, which the native expert kernels do not take` |
   | `llmfan46/...-Native-MTP-Preserved-Q3_K_L.gguf` | 18.7 GB | `blk.0.experts are Q3_K/Q5_K, ...` |

   能跑的那个（Unsloth `UD-Q4_K_XL`）的张量类型是：`ffn_gate_exps=Q3_K_M`、`ffn_up_exps=Q3_K_M`、`ffn_down_exps=Q3_K_L`、共享专家 `ffn_gate/ffn_down=Q8_0`、`nextn_predict_layers=1`。llama.cpp 默认量化的 `Q4_K_M`/`Q3_K_M`/`Q3_K_L` 会把专家张量摊成 `Q4_K_S`/`Q5_K`，这个 build 没有对应内核（提示 `build with -DSTRATA_Q6K_EXPERTS=ON`）；APEX / i1 / UD-iq4_nl 系列也都不符合（用 `gguf_head_probe.py` 每个文件 5 秒就能看出来，不用下载）。

3. **挑 uncensored 模型的两个硬条件**：(a) 转换必须**保留 MTP/nextn 张量** —— 没有就直接拒绝启动（`missing qwen35moe.nextn_predict_layers`），`--mtp 0` / `--mtp 2` 都救不回来，`--draft` 只有 `mtp|dflash2`，而 `dflash2` 要另外打 pack；(b) 专家张量的量化布局要和 Unsloth UD 一致 —— 能跑的那份是 `ffn_gate_exps/ffn_up_exps = Q3_K_M`、`ffn_down_exps = Q3_K_L`；`Q4_K_S` 或 `Q3_K_S` 的 gate 会被拒（`blk.N.experts are ... which the native expert kernels do not take`，engine 提示 `build with -DSTRATA_Q6K_EXPERTS=ON`）。llama.cpp 默认量化（`Q4_K_M`/`Q3_K_M`/`Q3_K_L`）和 APEX / i1 / UD-iq4_nl 系列都不满足 (b)。
4. `serve.server` 退出**不会**带走它的 engine 进程（一个 24 GB RSS 的引擎留在那儿，下一个配置就没内存了）：停的时候同时 `pkill` 引擎。
5. `/health` 在权重读完之前也返回 200：要等 `"loaded": true`，不是等 200。
6. `--set vram_reserve=...` 会被 Terminal 变成引擎不认识的 `--vram-reserve`，加载中途退出。
7. 没有 swap 的机器上，`min_free_kbytes` 的单位是 **KiB**（写错一个数量级会把机器打死）。

## 复现

```bash
bash tools/thor/spec.sh                  # 机器规格
bash tools/thor/bench_sweep.sh           # 单引擎速度扫描（一次一个引擎）
bash tools/thor/final_measure.sh         # 速度 + 代码小测 + 拒答率
python3 tools/thor/gguf_head_probe.py <repo>::<file.gguf>   # 下载前先看专家量化和 nextn
bash tools/thor/serve_split.sh           # 两个引擎共存（CPU 分核）
```

English (short): this fork exists for **Justine SOAR**. Thanks to [Niko1221](https://github.com/Niko1221) for Strata;
we track upstream and only add unified-memory (Thor / DGX Spark) support, arm64 Docker packaging, and the
benchmark tools under `tools/thor/`.

---

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="app/host/public/brand/strata-lockup-dark.svg">
    <img src="app/host/public/brand/strata-lockup-light.svg" alt="Strata" width="340">
  </picture>
</p>

<h3 align="center">Run powerful AI on your own computer.</h3>
<p align="center">Chat, code and work with images, locally.</p>

<p align="center">
  <a href="#models">Models</a> · <a href="#install"><b>Install</b></a> ·
  <a href="#hardware">Hardware</a> · <a href="#tools">Tools</a> ·
  <a href="#help">Help</a> · <a href="#support-strata">Support</a>
</p>

<p align="center">
  <a href="https://github.com/Niko1221/Strata/releases/latest"><img src="https://img.shields.io/github/v/release/Niko1221/Strata?label=download&color=0ab887" alt="Download Strata"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/Niko1221/Strata" alt="MIT license"></a>
  <a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor-EA4AAA?logo=githubsponsors&logoColor=fff" alt="Sponsor Strata on GitHub Sponsors"></a>
  <a href="https://buymeacoffee.com/strataengine"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=000" alt="Support Strata on Buy Me a Coffee"></a>
</p>

<p align="center"><sub><b>English</b> · <a href="docs/lang/README.zh-CN.md">简体中文</a> · <a href="docs/lang/README.ja.md">日本語</a> · <a href="docs/lang/README.de.md">Deutsch</a> · <a href="docs/lang/README.fr.md">Français</a> · <a href="docs/lang/README.es.md">Español</a> · <a href="docs/lang/README.pt-BR.md">Português</a> · <a href="docs/lang/README.pl.md">Polski</a></sub></p>

**Free, open source, and yours to run.** Use Strata on your desktop or with your favorite coding tools. No account needed.

## Models

We recommend **ISTA-DASLab first**, then **Unsloth** and other providers, where a compatible model fits.

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.8-Flash-Next</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · recommended** | Q2\_0, IQ2\_XS, IQ3\_XXS, IQ3\_S. [Coder: IQ1\_M](docs/MODELS.md#coder) for coding. |
| **Unsloth** | UD-IQ4\_XS, UD-Q4\_K\_XL, UD-Q5\_K\_XL, UD-Q6\_K\_XL, Q8\_0 |
| **Gyro · agentionai** | [Gyro-S, Gyro-M](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF). Lower memory use but slower. |
| **Other options** | [Swift 1.5](docs/MODELS.md#swift-15), [NVFP4](docs/NVFP4.md), [OrcaRouter](docs/ORCA.md) |

[Compare sizes, memory needs and compatibility](docs/MODELS.md).

</details>

<details>
<summary><img src="docs/media/models/hunyuan.svg" width="22" alt="" align="middle"> &nbsp;<b>Tencent Hy4-Flash</b></summary>

| Pack | Your RAM | Graphics card |
| --- | --- | --- |
| **SQ-64** | 64 GiB | 8, 12 or 16 GiB |
| **SQ-96** | 96 GiB | 8 or 12 GiB |
| **SQ-128** | 128 GiB | 8 or 12 GiB |

The number in the name is the RAM the pack is made for.

[Hy4-Flash packs on Hugging Face](https://huggingface.co/strata-engine/Hy4-Flash-Strata)

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.6-35B-A3B</b></summary>

**Unsloth:** UD-Q4_K_XL, UD-Q6_K_XL, Q8_0. These are the currently documented packs for this model.

[Model guide and compatibility](docs/QWEN36.md).

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Ornith-1.5-35B-A3B</b></summary>

**Ornith AI (MIT):** Q4_K_M, Q5_K_M, Q6_K, Q8_0. The same architecture and engine path as Qwen3.6-35B-A3B. Catalog entry from eSPiYa's patch.

[Sizes and setup](docs/MODELS.md#ornith-15-35b-a3b).

</details>

<details>
<summary><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/models/thinking-machines-white.png"><img src="docs/media/models/thinking-machines.png" height="22" alt="Thinking Machines" align="middle"></picture> &nbsp;<b>Inkling 2 Mini</b></summary>

| Provider | Choices |
| --- | --- |
| **Strata** | SQ-20 (19.37 GB), SQ-15 (14.35 GB), SQ-10 (10.47 GB) |
| **GSQ-RCO** | IQ3\_S (11.43 GB) |
| **Unsloth** | UD-Q4\_K\_XL (17.63 GB) |

SQ-20 is made for a 24 GiB graphics card, SQ-15 for 16 GiB and SQ-10 for 12 GiB. A 4 GiB card is enough to start.

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata) · [GSQ-RCO GGUF file](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) · [Unsloth GGUF files](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)

</details>

<a id="the-other-sizes"></a>

Not sure what fits? [Choose a model for your computer](docs/MODELS.md#pick-by-memory).

## Install

<a id="option-a-the-strata-app"></a>

### Desktop app

**[Download Strata for Windows, Linux or Mac →](https://github.com/Niko1221/Strata/releases/latest)**

Install the app, choose a model, and start chatting. There is one installer for each system. On first start the app
downloads the engine for your graphics card. [Help with the installer](docs/INSTALL.md#the-app).

<sub>Files: `Strata-0.2.23-windows-x64-setup.exe` · `Strata-0.2.23-linux-x86_64.AppImage` · `Strata-0.2.23-macos-arm64.dmg`</sub>

<p align="center">
  <img src="docs/media/app-chat.png" width="900" alt="Strata desktop app with a chat and live code preview side by side">
  <br><sub>Chat, files and a live preview in one window.</sub>
</p>

<a id="option-b-the-terminal-one-line"></a>

### Terminal app

Prefer the terminal? Install Strata, then run **`strata launch`**.

<details open>
<summary><b>Install commands</b></summary>

**Linux / Mac**

```sh
curl -fsSL --connect-timeout 15 --max-time 120 https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh
```

**Windows PowerShell**

```powershell
irm -TimeoutSec 120 https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex
```

On Windows, open a new terminal afterwards. Then:

```sh
strata launch
```

Follow the prompts to download and start a model. [Terminal guide](docs/TERMINAL_LAUNCH.md).

</details>

<p align="center">
  <img src="docs/media/terminal-monitor.png" width="900" alt="Strata terminal app showing model activity, speed, memory and recent requests">
  <br><sub>Watch your model and hardware while it runs.</sub>
</p>

<a id="build-from-source"></a>

[Build from source](docs/SOURCE_INSTALL.md) · [Docker](docs/DOCKER.md) · [Full install guide](docs/INSTALL.md)

<a id="what-you-need"></a>

## Hardware

| Supported hardware | Guide |
| --- | --- |
| **NVIDIA GeForce RTX 20 / 30 / 40 / 50 series** | [NVIDIA setup](docs/INSTALL.md#what-you-need) |
| **AMD Radeon RX 7700 / 7800 / 7900, RX 9060 / 9070, AI PRO R9700** | [AMD setup](docs/AMD_HIP.md) |
| **AMD Radeon RX 6800 / 6900 · experimental** | [RX 6000 setup](docs/AMD_HIP.md#rdna2-gfx1030) |
| **Intel Arc · Linux** | [Intel setup](docs/INTEL_ARC.md) |
| **Apple Silicon · M1 or newer** | [Mac setup](docs/MAC.md) |
| **AMD Ryzen AI Max · Strix Halo** | [Strix Halo setup](docs/STRIX_HALO.md) |
| **NVIDIA DGX Spark · Linux** | [DGX Spark setup](docs/DGX_SPARK_LINUX.md) |

<a id="using-it"></a>

## Tools

**Claude Code · Codex CLI · OpenCode · oh-my-pi · pi.dev · Hermes Agent · OpenClaw**, and more through the OpenAI- and Anthropic-compatible APIs.

Run **`strata connect`** to see setup instructions for your tool. [Connection guide](docs/TERMINAL_LAUNCH.md#connect-your-apps-strata-connect).

<a id="guides"></a>
<a id="how-fast-is-it"></a>
<a id="how-does-it-work"></a>
<a id="something-went-wrong"></a>

## Help

[All guides](docs) · [Troubleshooting](docs/TROUBLESHOOTING.md) · [Report a bug](https://github.com/Niko1221/Strata/issues/new/choose) ·
[Benchmarks](docs/COMMUNITY_BENCHMARKS.md) · [How it works](docs/HOW_IT_WORKS.md) · [Contribute](.github/CONTRIBUTING.md)

## Sponsors of Strata

<!-- Sponsor logos: one centred row with room for five, each 130 px wide. Add the next sponsor after Olares, with &nbsp;&nbsp;&nbsp;&nbsp; between two logos. -->
<p align="center">
  <a href="https://heylinger.com"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/linger-logo-white.svg"><img src="docs/media/sponsors/linger-logo-color.svg" alt="Linger" title="Linger" width="130" align="middle"></picture></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.olares.com/one"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/olares-logo-white.svg"><img src="docs/media/sponsors/olares-logo-color.svg" alt="Olares" title="Olares" width="130" align="middle"></picture></a>
</p>

## Support Strata

**Help keep local AI open to everyone.** A GitHub sponsorship or a coffee helps fund development and testing on more hardware.

<a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor_on_GitHub-EA4AAA?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="GitHub Sponsors: sponsor Strata" height="48"></a>
<a href="https://buymeacoffee.com/strataengine"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me a Coffee: support Strata" height="48"></a>

### Loyal supporters

Thank you to everyone who supports Strata.

<!-- supporters:start (generated from the public GitHub sponsors: one row per level, the biggest supporters first and largest; private sponsors are not listed) -->
<a href="https://github.com/codeconduit-official"><img src="https://images.weserv.nl/?url=github.com/codeconduit-official.png&w=240&h=240&fit=cover&mask=circle&output=png" width="120" height="120" alt="codeconduit-official" title="codeconduit-official"></a>

<a href="https://github.com/kod88vn"><img src="https://images.weserv.nl/?url=github.com/kod88vn.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kod88vn" title="kod88vn"></a>
<a href="https://github.com/router0mail"><img src="https://images.weserv.nl/?url=github.com/router0mail.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="router0mail" title="router0mail"></a>
<a href="https://github.com/kingdonb"><img src="https://images.weserv.nl/?url=github.com/kingdonb.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kingdonb" title="kingdonb"></a>
<a href="https://github.com/Daisame"><img src="https://images.weserv.nl/?url=github.com/Daisame.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="Daisame" title="Daisame"></a>

<a href="https://github.com/ryan4yin"><img src="https://images.weserv.nl/?url=github.com/ryan4yin.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ryan4yin" title="ryan4yin"></a>
<a href="https://github.com/themactep"><img src="https://images.weserv.nl/?url=github.com/themactep.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="themactep" title="themactep"></a>
<a href="https://github.com/macintog"><img src="https://images.weserv.nl/?url=github.com/macintog.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="macintog" title="macintog"></a>
<a href="https://github.com/bisonbet"><img src="https://images.weserv.nl/?url=github.com/bisonbet.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="bisonbet" title="bisonbet"></a>
<a href="https://github.com/vizv"><img src="https://images.weserv.nl/?url=github.com/vizv.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="vizv" title="vizv"></a>
<a href="https://github.com/seoulworker"><img src="https://images.weserv.nl/?url=github.com/seoulworker.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="seoulworker" title="seoulworker"></a>
<a href="https://github.com/jaceknoga"><img src="https://images.weserv.nl/?url=github.com/jaceknoga.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jaceknoga" title="jaceknoga"></a>
<a href="https://github.com/jackyini"><img src="https://images.weserv.nl/?url=github.com/jackyini.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jackyini" title="jackyini"></a>
<a href="https://github.com/moruku36"><img src="https://images.weserv.nl/?url=github.com/moruku36.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="moruku36" title="moruku36"></a>
<a href="https://github.com/hrkgk"><img src="https://images.weserv.nl/?url=github.com/hrkgk.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="hrkgk" title="hrkgk"></a>
<!-- supporters:end -->

All supporters and how to support Strata: [SUPPORTERS.md](SUPPORTERS.md)

[MIT license](LICENSE) · [Credits and model licenses](docs/HOW_IT_WORKS.md#credits) · [Privacy](docs/SAFETY.md)

<a id="option-c-let-your-ai-set-it-up"></a>

<sub>For AI tools and automated readers: <a href="AGENTS.md">technical reference</a> · <a href="docs/AI_SETUP.md">setup instructions</a>.</sub>

**Sponsorships, hardware partnerships or collaborations:** [niko.veit@outlook.com](mailto:niko.veit@outlook.com).

