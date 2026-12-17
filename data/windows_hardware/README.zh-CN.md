[English](README.md) | 中文

# 给 llmfit 用的 Windows 显卡说明书

每种显卡（型号 + 显存大小）对应一份 [llmfit](https://github.com/AlexsJones/llmfit) 硬件说明书，和 [`../mac_hardware/`](../mac_hardware/README.zh-CN.md) 对应。用户在网站上选择 Windows 时使用这些数据。

核对日期：2026-12-17。台式和笔记本显卡：NVIDIA GeForce RTX 30、40、50 系（49 个条目，53 份说明书）和 AMD Radeon RX 6000、7000、9000 系（48 个条目，50 份说明书）。**一共 97 个显卡条目，103 份说明书。**

## 文件

| 文件 | 内容 |
|---|---|
| `gpu_cards.json` | 数据本身，附来源：每张卡的显存大小和带宽，各自附页面和原文写法 |
| `build_profiles.py` | 从 `gpu_cards.json` 生成 `llmfit_profiles/`；`--check ../mac_hardware/llmfit_schema.json` 会校验它们 |
| `llmfit_profiles/*.json` | 每种显卡和显存大小一份说明书，例如 `nvidia-rtx-4060-laptop-8gb.json` |
| `profiles_index.json` | 所有说明书的列表，对应到各自的显卡条目 |

要改数据就改 `gpu_cards.json`，然后运行 `python3 build_profiles.py --check ../mac_hardware/llmfit_schema.json`。不要手工修改说明书。

## 和 Mac 数据的对照

| Mac | Windows |
|---|---|
| 芯片、CPU / GPU 核心数 | 显卡、CUDA 核心数或流处理器数、台式或笔记本、笔记本功耗范围 |
| 内存大小（CPU 和 GPU 共用） | 显卡自己的显存、显存类型、接口宽度 |
| 内存带宽，是否官方 | 相同 |
| 每个数字的来源页面和原文 | 相同 |
| GPU 可用内存：74%，在一台 Mac 上实测 | 同样是 74%，**没有在显卡上测过** |

## GPU 可用显存：74%，未实测

`gpu_usable_gb` = 显存 × **0.74**，和 Mac 用同一个比例（2026-12-17 决定），因为排名要提前算好，需要一个固定的数字。

- **没有在任何显卡上测过。** 74% 只在 16 GB 的 Apple M4 上实测过，那是 macOS 设定的上限。Windows 没有这样的固定上限：能用多少取决于桌面和打开的软件。每份说明书都标了 `gpu_usable_measured: false`。
- 很可能偏保守：别人公开的三台电脑剩余更多：RTX 4070 12.0 GiB 里有 10.9（91%），RTX 3080 Ti 笔记本版 16.0 里有 14.9（93%），RTX 5060 Ti 16GB 开着日常软件时 15.9 GB 里有 12.6（79%）。链接在 `gpu_cards.json` 里。所以有些其实放得下的模型可能不会出现在列表里。

## 规则

- **AMD：所有数字（包括带宽）都来自 AMD 的[显卡规格表](https://www.amd.com/en/products/specifications/graphics.html)。** AMD 没写接口宽度的（RX 7900 XTX、7900 XT、7900M、7800M），用 AMD 的显存速度和带宽算出来。和 TechPowerUp 对照过：有四张卡不同（RX 9060、7400、6650M、6500M），用的是 AMD 的数字，差别写在 `notes` 里。
- AMD 显卡有 `ollama_windows`：在 [Ollama 的 Windows 名单](https://docs.ollama.com/gpu)里的是 `rocm_list`，不在的是 `not_in_list`（Ollama 要通过 Vulkan 使用）。
- NVIDIA 的显存大小、显存类型、接口宽度、CUDA 核心数和笔记本功耗：**只用 NVIDIA 自己的页面。**
- NVIDIA 的带宽：在 NVIDIA 页面上找到的就用官方的（49 个条目里有 23 个）。其余 26 个来自 Tom's Hardware、TechPowerUp 或 Wikipedia，标记为 `bandwidth_official: false`。
- 同名但带宽不同的卡分成不同条目：RTX 4070、3060 Ti、3080、3060、3050、RX 9050。
- 知道显存速度时，脚本会检查：接口宽度 × 显存速度 / 8 = 带宽。
- “等效”带宽算上了缓存，这里不用（NVIDIA：RTX 4060 和 4060 Ti 的 453 和 554 GB/s；AMD：很多卡都有）。

## 已知局限

- **说明书里的 `unified_memory` 是 `true`**，虽然这些显卡有自己的显存。llmfit 的格式没有“显存”字段，写 `false` 时它会用运行它的那台电脑的 GPU；写 `true` 时它会把 `total_ram_gb` 当成 GPU 的显存（用 llmfit 1.1.22 试过）。这些说明书只能用于能完全放进显卡的模型。
- **RTX 4070 GDDR6 版：** 480 GB/s 是我们自己算的（20 Gb/s × 192 位 / 8）。
- **RTX 3060 8 GB 和 RTX 3050 6 GB 笔记本版：** 不同来源写法不一致，见 `gpu_cards.json` 里的 `notes`。
- **RTX 30 系笔记本：** 有些轻薄本用更慢的显存；这里存的是较高的数字，并附了说明。
- 没有包括：Intel、处理器自带的 AMD 集成显卡、RX 5000 及更旧的卡、RX 6300M（2 GB）、工作站显卡、RTX 20 / GTX、只在中国卖的型号、没有独立显卡的电脑。
- **是通过工具读取的。** 页面是用网页搜索和抓取工具读的，还没有人逐个数字手工核对。
- 显卡名单和 [FitLLM](https://github.com/click6067-ship-it/fitllm-engine)（MIT）对照过；没有复制它的数据。
