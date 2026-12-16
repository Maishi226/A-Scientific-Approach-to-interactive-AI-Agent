[English](README.md) | 中文

# 给 llmfit 用的 Mac 硬件说明书

每种 Apple 芯片 Mac 配置（芯片 + 内存大小）对应一份 [llmfit](https://github.com/AlexsJones/llmfit) 硬件说明书（profile），这样 llmfit 就能为**任何** Mac 排名模型，而不只是它正在运行的那台。用法：`llmfit --profile <文件> recommend --json`。

核对日期：2026-12-14。覆盖所有在 Mac 上卖过的 Apple 芯片，从 M1 到 M6：**23 个芯片条目，58 份说明书。**

## 文件

| 文件 | 内容 |
|---|---|
| `mac_chips.json` | 数据本身，附来源：每个芯片的内存大小和带宽，各自附 Apple 页面和原文措辞 |
| `build_profiles.py` | 从 `mac_chips.json` 生成 `llmfit_profiles/`；`--check llmfit_schema.json` 会校验它们 |
| `llmfit_profiles/*.json` | 每种配置一份 llmfit 说明书，例如 `apple-m4-16gb.json`、`apple-m4-max-40gpu-128gb.json` |
| `profiles_index.json` | 所有说明书的列表，对应到各自的芯片条目，附内存大小、GPU 可用内存，以及它是不是实测的 |
| `llmfit_schema.json` | llmfit 的 `llmfit-core/data/hardware/schema.json` 的副本（MIT），只用于 `--check` |

要改数据就改 `mac_chips.json`，然后运行 `python3 build_profiles.py --check llmfit_schema.json`。不要手工修改说明书。

## 说明书里有什么

| 字段 | 值 | 来源 |
|---|---|---|
| `total_ram_gb` | **GPU 可用内存** = Apple 标的内存大小 × 0.74，例如“16GB”对应 11.84 | 内存大小：Apple 技术规格页面。74%：见下文 |
| `unified_memory` | `true` | 所有 Apple 芯片 Mac |
| `gpu_memory_bandwidth_gbps` | Apple 标的内存带宽，例如“120GB/s”对应 120 | Apple 技术规格 / Newsroom |
| `ddr_bandwidth_gbps` | 同上（CPU 和 GPU 共用一块内存） | 同上；llmfit 自带的 `apple-m3-max-128gb` 说明书也是这么写的 |
| `gpu_compute_tflops_fp16` | **不填** | Apple 没有公布。不填时 llmfit 会把预填充/首个 token 时间报告为 null，而不是去猜（它自带的 Apple 说明书也是这样） |

llmfit 的格式不接受未知字段，所以来源没法写进说明书里，都放在 `mac_chips.json`。

## GPU 可用内存：74%

在 Mac 上，GPU 只能用一部分内存，但 llmfit 打分时把全部内存都当成能用的（16 GB 的 Mac 上一个 10 GB 的模型，llmfit 看来很宽裕，实际却占了 GPU 真正能用内存的 84%）。所以每份说明书给 llmfit 的是 GPU 可用内存，而不是全部内存。

- **只在一台 Mac 上实测过：** 16 GB 的 M4，2026-12-10。Metal 的 `recommendedMaxWorkingSetSize` 是 12,713,115,648 字节 = **11.84 GiB = 74%**（和 Ollama 用的值相同）。
- **其他所有配置都没测过。** 它们按建议同样用 74%（2026-12-14 决定）。`profiles_index.json` 标明了哪份是实测的（`gpu_usable_measured`，只有 `apple-m4-16gb`）。
- 怎么告诉用户：*你的 Mac 内存不是全部都能给 GPU 用；我们在 16 GB 的 M4 上测得 74%，其他 Mac 没测过，建议按 74% 左右来算。*
- 副作用：llmfit 也把这个数当成系统内存。这只影响它纯 CPU 的估算，而本地模型配置助手不用这部分。

## 规则

- **只用 Apple 自己的页面**（support.apple.com 技术规格、apple.com 规格页、Apple Newsroom），只有一个例外：**M1 的带宽**。Apple 从没公布过；68.25 GB/s 是 AnandTech 根据内存类型（LPDDR4X-4266，128 位）算出的数字，标记为 `bandwidth_official: false`。
- 只有当 Apple 给某个 GPU 规格标了不同的带宽时，才按 GPU 规格拆分芯片：M3 Max（30 核 GPU 300 GB/s，40 核 400 GB/s）、M4 Max（32 核 410，40 核 546）、M5 Max（32 核 460，40 核 614）。
- M6 的带宽取决于内存大小：16GB 153 GB/s，24GB/32GB 170 GB/s（MacBook Pro 和 Mac mini 页面）。
- 内存大小包括 Apple 在任何 Mac 上给这个芯片提供过的所有容量，包括定制配置。

## 已知局限

- **74% 只在一台 Mac 上实测过**（M4，16 GB）。Apple 没有公布这个上限；其他 Mac 可能更高或更低，特别是 8 GB 的 Mac（macOS 自己就要几 GB）和内存特别大的 Mac。
- **取整或不明确的数字：**
  - M5 Ultra：Apple 写的是“1.2TB/s”，存为 1200。
  - M3 Ultra 512GB：发布时提供过（Newsroom，2025 年 3 月），但技术规格页现在只列 96GB 和 256GB。
  - M6 iMac 页面只写了“最高 170GB/s”。Apple 没说 10 核 GPU、24GB 的 iMac 是否也是 170 GB/s；说明书用 170，因为 MacBook Pro 和 Mac mini 页面是这么写的。
- **是通过工具读取的。** 这些页面是用网页抓取工具读的，每个数字至少在一个 Apple 页面上核对过；大多数带宽出现在两个或更多页面上。还没有人逐个数字手工对照页面核对过。
- **在你自己的 Mac 上配合 llmfit 使用时：** 说明书设定了内存和带宽，但 llmfit 会保留本机的 GPU 名称（llmfit 源码，`with_profile_capacity`），所以它对这个 GPU 已有的实测速度（你自己跑的 `llmfit bench`、社区结果）仍可能被用上。这些只改变 llmfit 的 `estimated_tps`，不改变它的 `score`（`llmfit-core/src/analysis.rs` 里的 `annotate_measured` / `apply_local_calibration` 在分数算完之后才运行；在 commit bfb9fc4 核对过）。本地模型配置助手只用分数，所以排名不受影响。

## llmfit 自带的带宽表和 Apple 不一致的地方

llmfit 根据 GPU 名称猜带宽（`llmfit-core/src/hardware.rs` 里的 `gpu_memory_bandwidth_gbps()`，2026-12-13 在 commit bfb9fc4 核对）。和 Apple 不一致的地方：

| 芯片 | llmfit | Apple |
|---|---|---|
| M3 Max 30 核 GPU | 400 | 300 |
| M4 Max 32 核 GPU | 546 | 410 |
| M5 Max 32 核 GPU | 614 | 460 |
| M3 Ultra | 800 | 819 |
| M5 | 153.6 | 153 |
| M5 Ultra | 153.6（名字也匹配普通“m5”的规则） | 1200 |
| M6 | 表里没有 | 153 / 170 |
| M4 Ultra | 819 | 没有任何 Mac 用这个芯片 |

这也是给 llmfit 传说明书、而不是依赖它自己检测的原因之一。
