[English](METHODOLOGY.md) | 中文

# 本地模型配置助手 · 方法说明

本地模型配置助手如何判断模型装不装得下、每个数字从哪里来、做了哪些假设。工具是什么、怎么用，见 [README](README.zh-CN.md)。

## GPU 能用多少内存：约 74%

Mac 的内存不是全部都能给 GPU 用：macOS 只让 GPU 用其中一部分（Metal 的 `recommendedMaxWorkingSetSize`，Ollama 判断模型能不能放进 GPU 时也用这个上限）。**我们只测了一台 Mac：** 16 GB 的 M4，上限是 12,713,115,648 字节 = **11.84 GiB，74%**（2026-12-10）。在这台 Mac 上，本地模型配置助手为 deepseek-r1:14b 预测的最大值是 num_ctx 14,336，用这个值时模型 100% 跑在 GPU 上。**其他 Mac 没有测过**：网站对它们假设同样是 74%，并会说明这一点。真实值可能略高或略低，特别是 8 GB 的 Mac 和内存特别大的 Mac。

**Windows：没有测试过。** Windows 电脑的上限是显卡自己的显存，其中一部分会被 Windows、屏幕显示和打开的软件占用。我们没有 Windows 电脑，所以网站对每张显卡也用 74%，作为比较保守的估计，并标注“未测试”。实际空闲的往往更多，所以有些没列出来的模型可能也放得下。

## 排名：我们的和 llmfit 的

网站按**我们的评分**给模型排序，并在旁边列出 llmfit 的评分和名次作对比。我们的评分由 [`model_rank/`](model_rank/README.zh-CN.md) 生成（完整方法和已知局限见它的 README）：质量来自 [whichllm](https://github.com/Andyyyy64/whichllm) 合并的公开榜单成绩（Artificial Analysis 和 LiveBench；较旧的模型用已停止更新的 Open LLM Leaderboard 和 Chatbot Arena），用 whichllm 的质量公式（证据权重、模型大小、Ollama 下载文件的真实量化格式）；速度只在估计低于每秒 8 个 token 时才扣分；没有榜单证据的模型照样列出，但不打分。在 58 种 Mac 配置上，它和 llmfit 的排序几乎不一致（Spearman 秩相关约 0.07；`model_rank/output/comparison.md`）。本节下面讲的都是 llmfit。

[llmfit](https://github.com/AlexsJones/llmfit) 给每个模型一个分数（质量、估计速度、适配度和上下文长度），并使用 HuggingFace 名称，和我们的列表一样。本地模型配置助手只用它的排序。模型装不装得下始终由本地模型配置助手自己的公式决定，我们列表以外的模型从不显示。

**llmfit 对 Mac 内存的估计太乐观。** 它把全部内存都当成 GPU 能用的：在 16 GB 的 M4 上它按 16 GB 判断，而 GPU 实际能用 11.84 GiB（llmfit 自己对同一台 Mac 的报告里 `gpu_available_gb` 就是 11.84）。它的适配分在内存占用不超过 70% 时给满分，所以接近真实上限的模型在它看来很宽裕（10 GB 的模型占 16 GB 的 62%，却占 11.84 GiB 的 84%）。所以本地模型配置助手给 llmfit 的是每台 Mac 的 **GPU 可用**内存（74%），而不是全部内存，并且仍然从不采用 llmfit 自己对装不装得下的判断。

网站本身不运行 llmfit。`tools/rank_all_macs.py` 为每种 Mac 配置运行一次 llmfit，把分数连同 llmfit 版本和日期存到 `data/llmfit_rankings.json`（见“更新数据”）。llmfit 自带的 Apple 内存带宽表有好几个芯片是错的，所以每次运行都传入一份用 Apple 官方数字写的硬件说明书（`data/mac_hardware/`）。

**每个条目都用它自己的运行器打分。** llmfit 根据所在的电脑选择运行器（macOS 上是 MLX，Linux 上是 llama.cpp），而且不允许 `--force-runtime` 和 `--profile` 一起用（llmfit 1.1.22：“--profile cannot be combined with --force-runtime yet”）。所以排名分两部分、用同一个 llmfit 版本生成：129 个 llama.cpp 条目在 Linux 上打分，13 个 MLX 条目（Qwen3.5、Gemma 4、Qwen3.8、Qwen4）在 Mac 上打分，再把两部分合并。传入说明书时，两个系统上 llmfit 都从说明书读取内存带宽。

当前排名：llmfit 1.1.22，58 种 Mac 配置全部完成（两部分都是 2026-12-16）。在任何配置里都没被 llmfit 打分的：Llama 4 Scout 和 Llama 4 Maverick。Qwen4-35B-A3B 不在 llmfit 1.1.22 的内置目录里：在 Mac 上它的数据来自 `llmfit update`（HuggingFace），在 Linux 上来自 `data/llmfit_custom_models.json`（按官方 config.json 写的）。它的分数可能偏低，因为它的 56.82B 参数里包含一张约 20B 的 n-gram 表。没有分数的模型排在有分数的后面，按大小排列。llmfit 按装得下的最好量化来估算模型大小（常常是 Q8_0），而不是 `ollama pull` 实际下载的版本（通常是 Q4_K_M），而且它偏爱小模型；它的分数只用于排序。

## Mac 数据：`data/mac_hardware/`

所有在 Mac 上卖过的 Apple 芯片（M1 到 M6，包括 Pro、Max 和 Ultra）：23 个芯片条目，58 种配置（芯片 + 内存大小）。内存大小和带宽来自 Apple 技术规格页面和 Newsroom，每个数字都附页面和原文；唯一的例外是 M1 的带宽，Apple 从没公布过（用 AnandTech 的数字，并作了标记）。详见 [`data/mac_hardware/README.zh-CN.md`](data/mac_hardware/README.zh-CN.md)。

## Windows 数据：`data/windows_hardware/`

台式和笔记本显卡：NVIDIA GeForce RTX 30、40、50 系（49 个条目，53 种显卡和显存的组合）和 AMD Radeon RX 6000、7000、9000 系（48 个条目，50 种组合），每个数字都附来源。AMD 的带宽全部是官方数字；NVIDIA 有 23 个是官方数字，另外 26 个来自其他来源，页面会写明是哪里。Ollama 的 Windows 名单（ROCm）里只有一部分 AMD 显卡，其他的应该通过 Vulkan 运行，页面上会说明。llmfit 的评分（`tools/rank_all_windows.py`）和我们的评分（`model_rank/rank_windows.py`）的算法和 Mac 一样，只算 129 个 llama.cpp 条目，因为 Ollama 在这些显卡上用的是 llama.cpp。我们的速度估算用的是在一台 Mac 上测得的效率，所以在显卡上也没有测试过。公开的 llama.cpp 测速里，RX 7000 和 9000 系（Llama 2 7B Q4_0，由 whichllm 收集）换算出来约为 0.56 到 0.79，我们用的是 0.677。这不会改变名次：AMD 显卡上有评分的模型，最慢的估算也有每秒 17.5 个 token，是扣分线（8 个）的两倍多。详见 [`data/windows_hardware/README.zh-CN.md`](data/windows_hardware/README.zh-CN.md)。

## 模型列表：`data/models.json`

一份精选的列表，共 142 个条目，每个 Ollama 下载对应一个：129 个模型，其中 13 个同时有 llama.cpp 版本和 MLX 版本，所以各有两个条目。它用 llmfit 的格式和 llmfit 的模型名称（HuggingFace 名称），但列表是我们自己做的：

- **只收主流发布方**，只收官方的聊天/指令版本。不收个人的小型微调、基础模型和仅供研究的模型。
- **只收 Ollama 能下载的模型。** 每个条目都有它的 Ollama 名称。llmfit 自己的 Ollama 对应表不完整，也有错，所以手工补了 25 个名称，改正了 2 个，删掉了 8 个 Ollama 里不存在的（列在 `removed` 下）。
- **精确的下载大小，不是估计。** 从 Ollama 仓库读取（只读清单），所以和 `ollama list` 一致。
- **MLX 版本和 llama.cpp 版本是不同的条目**，各有自己的大小、内存和分数。有 13 个模型（Gemma 4、Qwen3.5、Qwen3.8、Qwen4）在 Apple Silicon 上用默认的 Ollama 名称会下载 MLX 版本，所以 MLX 条目保留这个名称（`qwen3.5:9b`，7.6 GB），llama.cpp 条目用一个只有 GGUF 版本的名称（`qwen3.5:9b-q4_K_M`，6.6 GB）。有些 GGUF 下载里还带一个小的草稿模型，它没有算进内存。
- **每个模型的 KV 结构**，从仓库里的 GGUF 文件头或 MLX 配置读取。
- **模型的来源**，针对蒸馏和微调的模型（例如 `deepseek-r1:8b` 是把 DeepSeek-R1-0528 蒸馏进 Qwen3-8B）。

每个字段的来源：

| 字段 | 来源 | 核对过吗？ |
|---|---|---|
| `download_gb`、`context_length`，以及 `ctx` 里的 `runner`、`weights_gib`、`projector_gib`、`native_context`、`kv_layout` | 由脚本从 Ollama 仓库读取（就是 Mac 下载的那些文件） | 直接读取，不是手工输入 |
| `ctx.measured`、`ctx.mlx_measured` | 我们自己的测量（一台 16 GB 的 M4） | 原始数据在 `experiments/` |
| 27 个模型的 `ollama_name`、`ctx.based_on`、`ctx.notes` | 根据 ollama.com 手工填写 | 还没有第二个人复核 |
| `hf_name`、`provider`、`parameter_count` | HuggingFace，对应 Ollama 实际提供的那个发布版本（哪个版本：根据 Ollama 文件判断） | 2026-12-16 用 `experiments/models_json_build/verify_models.py` 核对过（见下文）。有 3 个模型在 HuggingFace 上没有参数量，用的是 Ollama 的（`parameter_count_source`） |
| `name`、`family`、`gguf_sources` | llmfit 1.1.22 | 不是我们依赖的事实：`name` 只用来对上 llmfit 的排名，`family` 只帮助搜索，`gguf_sources` 目前没有使用 |

页面显示的是 `hf_name`。2026-12-10 删掉了这些字段，因为没法核对或者有错：发布日期、许可证、MoE 标记、`params_b`（例如 llmfit 给 Llama 3.1 写的发布日期是 2026 年）和 `use_case`（llmfit 自己的描述；页面现在显示 llmfit 的原文，标为“llmfit:”）。

**`verify_models.py` 检查什么、检查不了什么。** 它检查每个 `hf_name` 在 HuggingFace 上存在（并且没有改名），以及 HuggingFace 和 Ollama 的参数量相差不到 10%。它还检查 Ollama 提供的版本（MLX 或 llama.cpp）和大小与 `data/models.json` 里写的一致。142 个条目全部通过（2026-12-16，此前更新了 `qwen3.8:27b` 的大小：Ollama 替换了它的 MLX 文件，18.2 -> 19.4 GB）。13 个 MLX 条目的参数量没法比较，因为它们的 Ollama 文件里没有写。它分不清同样大小的不同发布版本（Phi-3 4k 和 128k，Llama 3 和 3.1），10% 的容差甚至会让 command-r v01（35B）和 08-2024（32.3B）对上。21 个带独立视觉部分的条目跳过参数检查（Ollama 只算文本部分），3 个在 HuggingFace 上没有参数量的模型没法检查。改正过的 3 个发布版本（command-r 是 08-2024 版；phi3 和 phi3:14b 是 128k 版）是根据 Ollama 文件（参数量、131,072 token 的上下文）**手工设定的**，不是这个检查发现的。这个检查第一次运行时确实发现了 6 个错误的参数量（例如 llama3.2:1b 是 1.24B，不是 1.5B）。`context_length` 从模型文件读取；llmfit 的值有 26 个模型是错的。

`ctx.checked` 本来要在条目被人工复核后设为 true；**到目前为止还没有任何条目复核过**。`ctx.ruler_effective` 所有模型都是空的。

已知问题：如果 llmfit 的 `name` 对应的是比 Ollama 提供的版本更旧的发布（command-r、phi3、phi3:14b），第 1 页上 llmfit 的分数就是那个旧版本的。我们的评分用 `hf_name` 查成绩，不受这个问题影响。

## 工作原理

- **谁决定什么。** 排序来自我们自己的评分（`model_rank/`），llmfit 的评分列在旁边作对比；两个排名都不决定装不装得下。模型装不装得下，由本地模型配置助手自己的公式按 GPU 可用内存（约为 Mac 内存的 74%）判断。
- **模型细节**（大小、层数、最大上下文）来自 `data/models.json`，读自 Ollama 提供的文件。不在这个列表里的模型（例如 `hf.co/...`）不在覆盖范围内。
- **KV 缓存**按层计算，方法和 [contextwindowvramcalculator.com](https://contextwindowvramcalculator.com/methodology) 一样：全注意力层随每个 token 增长，滑动窗口层增长到窗口大小就停止，线性/循环层保持固定大小的状态。
  `KV(T) = 每个值的字节数 x (FULL x T + SWA x min(T, window))`
- **装得下**的意思是：GPU 内存减去模型（权重，加上视觉部分，如果有的话）和 0.5 GiB 运行余量之后，剩下部分的 90% 放得下 KV 缓存。
- **llama.cpp 和 MLX。** llama.cpp（GGUF）在加载模型时就按整个 `num_ctx` 预留内存；MLX 的内存随对话里实际的 token 增长，不管 `num_ctx` 是多少。

## 单位

内存数字（GPU 上限、模型大小、KV 缓存、合计、实测内存）的单位是 **GiB**（1 GiB = 1024³ 字节 = 1.074 GB）。只有下载大小用 **GB**，和 `ollama list` 显示的一样。Mac 名称里的“16 GB”是 Apple 对 16 GiB 内存的标法。

## 局限

- **内存数字是估计值，只在两个 llama.cpp 模型上核对过**（llama3.2:3b 和 deepseek-r1:14b，num_ctx 2K 到 32K，一台 Mac，每个设置一次），而且核对的对象是 **Ollama 报告的**大小（`ollama ps`），这是 Ollama 自己的数字，不是真实占用的内存：deepseek-r1:14b 在 2K 时是 7.86 GiB，比 8.37 GiB 的模型文件还小。和这个数字比，预测的总量高 1% 到 20%，主要是因为固定的 0.5 GiB 余量。按每个 token 算，模型完全跑在 GPU 上时公式是吻合的：deepseek-r1:14b 从 2K 到 8K 是每 token 193 对 192 KiB，llama3.2:3b 是 118 对 112。只有在 Ollama 把 deepseek-r1:14b 的一部分移到 CPU 之后（16K：94% 在 GPU，32K：73% 在 GPU），增长才变快，所以这些点不能用来检验公式。数据：`experiments/calibration/`。
- **只为 llama.cpp（GGUF）模型预测内存。** 对 MLX 模型（在 gemma4:12b、qwen3.5:4b、qwen3.5:9b 上测过），输入在约 8K token 以内时内存符合公式。超过 8K 就不符合了：qwen3.5 的增长比公式快 1.2 到 1.3 倍，gemma4:12b 则按 0.3125 GiB（320 MiB）一级一级地跳：同样长度的重复测量有时落在不同的台阶上，例如约 9,760 token 时 7.90 对 8.22 GiB；台阶之间的增长和公式大致一样。我们还没弄清原因，所以 MLX 不显示预测的内存。第 1 页在模型本身装得下时列出 MLX 版本，并显示我们自己实测的内存（这三个模型，来自 `ctx.mlx_measured`），否则显示“无数据”。第 2 页显示那张实测表。这些测量来自一台 16 GB 的 M4，是请求刚结束时的内存，不是读入输入时的峰值；表里显示的是每个长度下最高的那次。
- **q8_0 / q4_0 KV 缓存的数字没有实测。** 它们按 llama.cpp 的存储格式计算（每个值 1.0625 和 0.5625 字节，f16 是 2 字节），所以 KV 缓存本身应该是对的，但 Ollama 在这些设置下是否会额外占用内存（它还需要开启 Flash Attention）还没测过。网站只在默认的 f16 放不下时才推荐它们，并且总会说明必须带着这些设置重启 Ollama：在 macOS 上先运行 `launchctl setenv OLLAMA_FLASH_ATTENTION 1` 和 `launchctl setenv OLLAMA_KV_CACHE_TYPE ...`，再退出并重新打开 Ollama 应用（Ollama 官方 FAQ 的做法），而不是在应用开着时另外运行 `ollama serve`。
- **默认设置只在一个模型上测过**（Gemma 4 12B，16 GB Mac，2026-12-03）：什么都不设置时，Ollama 的 llama.cpp 版本用的是 num_ctx 4,096，约 6,900 和约 20,700 token 的输入都报错拒绝；num_ctx 设为 32,768 时所有问题都答对了；MLX 版本什么都不设置也全部答对。其他 Ollama 版本或其他 Mac 上默认值可能不同：Ollama 的文档现在按 GPU 内存选择默认值（24 GiB 以下 4K，24 到 48 GiB 32K，48 GiB 及以上 256K；见[上下文长度](https://docs.ollama.com/context-length)页面），而它的 [FAQ](https://docs.ollama.com/faq) 仍然写 4,096。在 36 GB 及以上的 Mac 上，风险可能是默认值太大而不是太小；第 2 页会按所选的 Mac 说明。没有实测过。数据：`experiments/week4_runner_defaults_gemma4-12b/`。
- **MLX 模型不用操心 num_ctx。** Ollama 的 MLX 引擎不使用它（实测：用 num_ctx 2048 发送约 4,000 token 的输入，三个模型都完整读入），内存只随对话里实际的文字增长。所以本地模型配置助手不给它们推荐 num_ctx。但长输入仍然占内存、花时间：输入约 32,750 token 时，gemma4:12b 要等约 7.5 分钟才开始回答，内存从 7.7 GiB 涨到 9.2 GiB（`experiments/calibration/`）；第 2 页会提醒这一点。
- 有些模型使用滑动窗口，但文件里没写哪些层用（Gemma 2/3、gpt-oss、Phi、Command A），这时每一层都按全注意力计算，会高估内存。第 1 页用“≥”标出这些模型。
- 本地模型配置助手检查的是内存，**不是回答质量**。一个模型能在内存里放下 128K token，在这个长度下仍然可能答得很差（见 [README](README.zh-CN.md) 里关于 RULER 的提醒）。
- MLX 模型只显示 f16 KV 缓存：Ollama 的 KV 缓存设置对 MLX 模型没有作用（实测：把 `OLLAMA_KV_CACHE_TYPE` 设为 q8_0 或 q4_0，qwen3.5:9b 占用的内存和 f16 完全一样）。
- 多模态模型的视觉部分算作模型的一部分（Ollama 也把它加载到 GPU 上），但读取图片时额外占用的内存没有算进去。

## 假设

内存数字假设 Ollama 用的是默认设置。如果你改过，这些数字就不适用：

- **`OLLAMA_NUM_PARALLEL=1`**（Ollama 的默认值）：一次处理一个请求。设得更大时，Ollama 会为每个并行请求各保留一份 KV 缓存，所以 KV 内存要乘以这个数。
- **一次只加载一个模型。** 再加载第二个模型会占掉第一个模型的内存。
- **KV 缓存类型为 f16**，除非你用 `OLLAMA_FLASH_ATTENTION=1` 和 `OLLAMA_KV_CACHE_TYPE=q8_0` 或 `q4_0` 启动 Ollama（只对 llama.cpp 模型有效；对 MLX 模型无效，已实测）。
- **只算 KV 缓存。** 公式按层计算 KV 缓存。更小的运行细节没有建模：llama.cpp 的计算缓冲区（随 num_ctx 增长）、上下文大小可能的取整，以及它可能为滑动窗口层额外保留的空间。这些只靠 0.5 GiB 余量和 10% 的富余来覆盖，而我们的校准显示，在长上下文下这并不总是够。
- **GPU 能用约 74% 的内存**：只在 16 GB 的 M4 上实测过（见“GPU 能用多少内存”）。对其他 Mac 这是未经测试的建议值。如果你自己调高过上限（`sudo sysctl iogpu.wired_limit_mb=...`），实际能放的比网站显示的多。

## 实验

所有“实测”说法背后的原始数据和脚本都在 [`experiments/`](experiments/README.zh-CN.md)，其中的 README 列出了每个实验测了什么、用的哪个模型，以及它的局限。

## 更新数据

数据变化时网站代码不用改。修改 `data/` 里的文件，然后：

| 改了什么 | 运行 |
|---|---|
| 新的 Mac（`data/mac_hardware/mac_chips.json`） | `python3 data/mac_hardware/build_profiles.py --check data/mac_hardware/llmfit_schema.json`，然后运行下面两行 |
| 新的显卡（`data/windows_hardware/gpu_cards.json`） | `python3 data/windows_hardware/build_profiles.py --check data/mac_hardware/llmfit_schema.json`，然后在 Linux 上运行 `python3 tools/rank_all_windows.py`，在 `model_rank/` 里运行 `python3 rank_windows.py`，最后运行最后一行 |
| 新增或修改了模型（`data/models.json`），或者 llmfit 出了新版本 | 用同一个 llmfit 版本，在 Linux 和 Mac 上各运行一次 `python3 tools/rank_all_macs.py`，然后运行 `python3 tools/rank_all_macs.py --merge`，在 Linux 上再运行 `python3 tools/rank_all_windows.py`，然后运行下面一行 |
| 新增或修改了模型，或者有更新的 whichllm 榜单索引（我们的评分） | 在 `model_rank/` 里：如果模型有变化，先运行 `python3 tools/fetch_quant.py`，再运行 `python3 rank.py`、`python3 compare.py` 和 `python3 rank_windows.py`（见 [`model_rank/README.zh-CN.md`](model_rank/README.zh-CN.md)），然后运行下面一行 |
| 每次最后都要做 | `python3 tools/build_site.py`（把 `data/` 复制到 `docs/data/`） |

修改公式之后，运行 `python3 tools/check_calc.py`：它检查网站的计算（`docs/calc.js`）在每种 Mac 配置、每张显卡和每个模型上都和 Python 公式（`ctx_planner.py`）给出完全相同的结果。提交并推送后，GitHub Pages 会更新网站。
