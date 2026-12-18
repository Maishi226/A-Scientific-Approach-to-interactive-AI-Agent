[English](README.md) | 中文

# model_rank

我们自己给每台 Mac 做的本地模型排名。它放在本地模型配置助手的 `model_rank/` 文件夹里，网站第 1 页“装得下的模型”就按它排序。和 llmfit 排名的对比见 `output/comparison.md`。它读取上一级文件夹的数据文件，结果写到自己的 `output/` 里；`tools/build_site.py` 再把网站需要的部分复制到 `docs/data/our_rankings.json`。

## 为什么不直接用 llmfit 或 whichllm？

它们各自只有我们需要的一半。

- **llmfit** 会针对某台电脑排名，但它的质量分是它自己估的（按模型大小和系列），不是榜单成绩；速度占总分的 15–40%，而且越快分越高。所以很小的模型会排得很靠前：在 Apple M4 16 GB 上，llmfit 的前 10 名里有 4 个是 1.5B 参数或更小的模型（llama3.2:1b 第 2，qwen2:1.5b 第 4）。它还把 Mac 的全部内存都算成 GPU 能用的，估算时用的量化格式也和 Ollama 实际下载的不一样。
- **whichllm** 的质量分来自真实的榜单成绩（Artificial Analysis、LiveBench，以及已停止更新的 Open LLM Leaderboard 和 Chatbot Arena），这正是我们想要的。但它的命令行不认识我们的列表：我们 142 个条目里只有 17 个能直接对上成绩；它会先按自己对硬件的判断筛掉一些模型，并据此调整分数；它也不知道每个 Ollama 下载文件真实的量化格式（比如 NVFP4/MXFP8 混合的 MLX 版本）。

所以这个排名取两者各自做得好的部分，再加上我们自己的：

| 部分 | 来源 |
|---|---|
| 质量：榜单成绩和质量公式 | whichllm（它的索引和查询函数，对我们 142 个条目逐个调用） |
| 模型装不装得下 | 本工具自己的内存公式，GPU 可用内存按实测的 74% |
| 量化格式 | 逐个从 Ollama 仓库读取 |
| 速度 | 我们自己的估算，只当门槛（低于每秒 8 个 token 才扣分）；跑得快不加分 |
| 覆盖哪些 Mac | 全部 58 种配置，提前算好 |

它还没有用我们自己的实验验证过（见局限 5）：目前只能说依据更充分，还不能说已经证明更好。

## 运行

```bash
cd model_rank                         # 在 ctx_tool 文件夹里
pip install whichllm==0.6.10          # 只需一次（或者设置 WHICHLLM_SRC=<包含 whichllm/ 的文件夹>）
python3 tools/fetch_whichllm_index.py # 只需一次，要联网：whichllm 的榜单索引 -> data/
python3 tools/fetch_quant.py          # 要联网：真实的量化格式 -> data/ollama_quant.json
python3 rank.py                       # -> output/rankings.json
python3 compare.py                    # -> output/comparison.md、output/comparison.json
python3 -m unittest discover tests
```

需要 Python 3.10 及以上。ctx_tool 默认是上一级文件夹（也可以用 `--ctx-tool PATH` 或环境变量 `CTX_TOOL` 指定）。

**whichllm 的榜单索引不放进 git**（里面是第三方的榜单数据）。现在的排名用的是 2026-12-15T23:12:42Z 生成的索引，文件 `data/whichllm_index_2026-12-15.json.gz`，SHA-256 `ce6a24e8fb00d24f2b070e7ac34098524de39b3187d5f43b91bb8e685f65230b`（`common.py` 和 `output/rankings.json` 里也记着）。whichllm 每天在同一个地址替换索引，所以 `fetch_whichllm_index.py` 通常会拿到更新的版本：脚本会提示这一点，而 `rank.py` 会一直用固定的那个文件名，直到有人有意修改 `common.py`。

## 评分方法

**我们的评分 = 质量 × 速度系数**。只给有榜单证据、并且能完全放进这台 Mac GPU 的模型打分（用 ctx_tool 自己的判断规则 `ctx_planner.fit_list`：GPU 可用内存为 74%，llama.cpp 模型还要放得下至少 4K token 的 KV 缓存）。

### 质量（0–100，每台 Mac 都一样）— `quality.py`

用的是 whichllm 自己公式里的质量部分（whichllm 0.6.10，`engine/ranking_score.py`）：

质量 = (榜单成绩 × 证据权重 + 大小分) × (1 − 量化扣分) × 证据折扣

| 部分 | 取值 |
|---|---|
| 榜单成绩 | whichllm 合并后的综合分：Artificial Analysis Intelligence Index 和 LiveBench 在 AA 的尺度上取平均；已停止更新的 Open LLM Leaderboard v2 和 Chatbot Arena 只用于现行榜单都没有的模型。用 whichllm 自己的匹配器，按 HuggingFace 名称和 ctx_tool 记录的 GGUF 来源仓库查找（取证据最好的那个）。 |
| 没有证据、但知道基础模型（方案 B） | 13 个没有榜单证据的条目，继承发布方所说的基础模型的成绩（`data/base_models.json`，附来源）：例如 deepseek-r1:8b -> Qwen3-8B，Qwen-VL 模型 -> 对应的 Qwen 文本模型，phi4-reasoning -> phi-4，exaone-deep -> EXAONE 3.5。用 whichllm 的“基础模型”证据：权重 0.55，折扣 ×0.78。 |
| 老模型（2026-12-17 加入） | 只有旧榜单成绩的模型，whichllm 每落后一代扣 12%，最低 ×0.55，但只对它认识的模型家族这样做。其他家族里 2023 或 2024 年发布的 14 个条目（Falcon、EXAONE 3.5、Orca 2、SmolLM2、Mistral Nemo、Command R+），我们同样乘 0.55：`data/old_models.json` |
| 证据权重 / 折扣 | 直接 0.62 / ×1；变体 0.50、基础模型 0.55、同系列插值 0.40 / ×0.78；自报成绩 0.30 / ×0.55；没有证据 0 / ×0.55 |
| 大小分 | 4.2 × log2(以 B 为单位的参数量) + 9，最多 35（按总参数量，MoE 也一样） |
| 量化扣分 | 按条目在 Ollama 仓库里的真实格式查 whichllm 的表（`data/ollama_quant.json`），例如 Q4_K_M 5%、Q4_0 6%、Q8_0 1%、NVFP4 5%；只有格式未知时才按文件大小推断 |

有意不用的部分：whichllm 的速度加分、热度、来源可信度和新一代加分，以及它的运行时适配系数。

### 速度系数 — `speed.py`

估计的 tok/s = 效率[运行器] × 内存带宽 / 每个 token 读取的字节数。
每个 token 读取的字节数 = Ollama 下载文件里的权重大小；混合专家（MoE）模型再乘以 激活参数 / 总参数（激活参数来自 whichllm 的索引，或 `data/moe_active_params.json`）。
效率在一台 Apple M4 16 GB（120 GB/s）上用 6 个实测模型校准（`data/speed_measurements_m4_16gb.csv`，取 ctx_tool 第 3 周实验的中位数，100% 在 GPU 上）：llama.cpp 0.677（范围 0.495–0.732），MLX 1.455（范围 0.935–1.46）。

速度系数 = 每秒 8 个 token 及以上为 1（不加分），低于时为 tok/s / 8（线性；2026-12-16 从 whichllm 的 sqrt(tok/s / 8) 改过来，原来的扣得太轻：在 Apple M4 24 GB 上，qwen3.8:27b-q4_K_M 估计每秒只有 4.8 个 token，却保留了 77% 的质量分，排第 1）。

## 结果（2026-12-17）— `output/comparison.md`

- 142 个 Ollama 条目（129 个不同的模型）：榜单证据为直接 105、基础模型 13、同系列插值 11、变体 1、没有 12（按条目计；没有证据的不排名）。
- 我们的排名和 llmfit 的几乎不一致：58 台 Mac 上的 Spearman 秩相关平均 0.07（最低 −0.60，最高 0.35）。
- Apple M4 16 GB（排名 74 个，未排名 9 个），llmfit 前 10 名 -> 我们的名次：deepseek-r1:7b 1 -> 46，llama3.2:1b 2 -> 61，deepseek-r1:8b 3 -> 34，qwen2:1.5b 4 -> 66，gemma4:12b 5 -> 1。我们的前 3 名：gemma4:12b（MLX 和 llama.cpp 两个版本）、qwen3.5:9b。
- 在两者都装得下的每台 Mac 上，Qwen 3.5 0.8B 都排在 Gemma 4 12B 后面（110 对里 110 对）。

## 已知局限（之后一起改；这里的内容都还没定）

### 1. 已停止更新的旧榜单可能抬高旧模型（2026-12-17 已部分修正）
- **原来的现象：** falcon3:7b 的榜单成绩是 54.6，比 gemma4:12b（53.6）还高。它在 Apple M4 16 GB 上排第 3，在 8 GB 的 M1、M2、M3 上排第 1。
- **原因：** 只有旧榜单（Open LLM Leaderboard v2）成绩的模型，whichllm 会按“落后几代”打折，但它的辈分表（`data/lineage.py`）里没有 Falcon 家族，不认识的家族一律不打折。同年的 Qwen2.5-7B 从约 55.6 降到 30.6（×0.55），Falcon3-7B 却保持 54.6。
- **修正：** 给这类家族的 14 个老条目同样乘 0.55（`data/old_models.json`）。falcon3:7b 的榜单成绩变成 30.0，在 Apple M4 16 GB 上排第 25；8 GB Mac 的第 1 名现在是 qwen3.5:4b。
- **还没解决：** ×0.55 是 whichllm 的经验规则，不是校准。名单是手工列的，以后加入这类老模型时要手工补上。我们也没有标出哪些成绩来自旧榜单。

### 2. 速度估算比较粗（大约 ±30%）
- **现象：** 用 6 个实测反推出的效率，同一种运行器内部差别很大：llama.cpp 0.495–0.732，MLX 0.935–1.46。
- **原因：** 公式假设每个 token 把全部权重读一遍。MLX 大于 1，说明 MLX 下载文件里有些部分并不是每个 token 都读（视觉/音频编码器、逐层的嵌入表）。Gemma 4 的 GGUF 版本特别慢（0.495）。
- **影响：** 很小。速度只在每秒 8 个 token 的门槛附近起作用；快的模型不管误差多大都是 ×1。受影响的是估计在每秒 5–12 个 token 左右的模型（较慢的 Mac 上的大模型）。
- **可能的改法：** 多测一些模型（MoE、更大的模型、其他 Mac）；只计算每个 token 真正读取的权重（去掉视觉/音频部分）。

### 3. 量化格式（2026-12-16 已修复）
- 以前是按文件大小推断的（例如 qwen3.5:4b MLX 实际是 NVFP4，却被当成 Q6_K）。现在真实格式来自 Ollama 仓库（`tools/fetch_quant.py` -> `data/ollama_quant.json`，2026-12-16 在 Mac 上读取，142 个全部读到）。142 个条目里有 54 个的格式变了；质量分最多变化约 1.5 分。
- MLX 版本会在三个地方之一写明格式：Ollama 配置里的 `file_type`（nvfp4、mxfp8）；mlx-lm 的 `quantization` 块（bits、mode）；或者 NVIDIA ModelOpt 的 `quantization_config`，按层写格式。两个块同时存在时，以 ModelOpt 那个为准：gemma4:26b、qwen3.5:9b 和 qwen4:35b-a3b 在 `quantization` 里写的是 mxfp8，但它们的层其实是 NVFP4 和 MXFP8 混合（例如 qwen3.5:9b：168 层 NVFP4 + 34 层 MXFP8），这和它们的大小（每个权重约 0.6–0.8 字节）相符。混合版本用 whichllm 的 MLX 值（5%）；gemma4 e4b/12b/31b 和 qwen3.8:27b 全部是 NVFP4。
- whichllm 没有 8-bit MX 这一项：mxfp8 按 FP8（2%）处理。

### 4. 基础模型的成绩只是替代（方案 B）
- **内容：** 13 个条目用的是发布方所说的基础模型的成绩（deepseek-r1:8b -> Qwen3-8B，Qwen-VL -> 对应的 Qwen 文本模型，phi4-reasoning -> phi-4 等）。
- **为什么要注意：** 这些模型在基础模型上又训练过。推理模型通常数学更好，聊天更差或更啰嗦；视觉模型加了看图能力，文字能力也可能变化。0.55 的权重和 ×0.78 的折扣反映了这种不确定，但名次只是大概。Qwen3-VL 按大小的对应关系（例如 2B VL -> Qwen3-1.7B）是我们自己定的，技术报告没有逐个尺寸写明。
- **可能的改法：** 有模型自己公布的成绩就用（whichllm 把它当作较弱的“自报”证据），或者我们自己测。

### 5. 还没用我们自己的实验验证
- **内容：** 排名只来自公开榜单和公式；还没有证据表明排名更高的模型在我们的用途里真的表现更好。
- **可能的改法：** 挑几个在 M4 16 GB 上能跑、并且两个排名排得很不一样的模型（例如 gemma4:12b、qwen3.5:9b、deepseek-r1:7b、llama3.2:3b、qwen2:1.5b），用同一套问题测它们，看我们的排序还是 llmfit 的排序更接近实测的排序（Spearman）。ctx_tool 现有的实验（大海捞针、RULER）只覆盖了少数几个模型。

### 其他
- 榜单数据是 whichllm 2026-12-15 的索引；更新的模型需要新的索引文件。
- 12 个条目完全没有榜单数据，不排名（方案 C）。
- 用 `hf_name`（Ollama 实际提供的版本）查成绩，而不是 llmfit 的 `name`（2026-12-16 修复）：llmfit 的名称对 phi3 / phi3:14b（4k 而不是 128k）和 command-r（v01 而不是 08-2024）指向的是更旧的版本。现在 phi3 和 phi3:14b 用的是 128k 版的成绩；command-r 08-2024 没有榜单成绩。

## 文件

| 文件 | 内容 |
|---|---|
| `rank.py` | 生成 output/rankings.json（每个模型的质量、每台 Mac 的排名、速度校准、输入版本） |
| `quality.py`、`speed.py`、`common.py` | 公式和输入处理 |
| `compare.py` | 我们的排名和 llmfit 的对比 |
| `tests/` | 公式的单元测试，以及对输出的检查 |
| `data/whichllm_index_2026-12-15.json.gz` | whichllm 每日索引的固定副本（榜单成绩、模型数据）；只在本地，不放进 git |
| `data/speed_measurements_m4_16gb.csv` | 校准用的速度实测数据 |
| `data/moe_active_params.json` | whichllm 索引里缺少的 MoE 模型的激活参数 |
| `data/old_models.json` | whichllm 没有打折的老模型，以及我们给它们的折扣 |
| `rank_windows.py`、`output/rankings_windows.json` | Windows 显卡的同一套排名（网站在选择 Windows 时显示） |
| `data/base_models.json` | 方案 B：没有榜单证据的模型对应的基础模型（附来源） |
| `data/ollama_quant.json`、`tools/fetch_quant.py` | 每个条目的真实量化格式，读自 Ollama 仓库 |
| `tools/fetch_whichllm_index.py` | 下载 whichllm 的榜单索引（不放进 git） |
| `tools/dump_mlx_config.py` | 保存 MLX 版本的原始配置（用来找出 NVFP4/MXFP8 混合的版本） |
| `whichllm_test/` | 本地草稿，不放进 git：第一次 whichllm 测试（2026-12-16）、whichllm 源码副本、MLX 原始配置 |
