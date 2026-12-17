[English](README.md) | 中文

# 本地模型配置助手（Local Model Config Helper）

课程项目 *A Scientific Approach to interactive AI Agent* 的一部分。

**找到适合你电脑（Mac 或 Windows）的本地模型，再为它设置合适的上下文长度。**

本地模型的上下文长度常常设得不对：要么太小（在 16 GB 的 Mac 上，Ollama 对 llama.cpp 模型默认只有 4,096 个 token，我们测试时更长的输入直接报错），要么太大（浪费内存、回答变慢，还会有一部分模型被挤到 CPU 上运行）。本工具告诉你哪些模型能装进你的电脑，以及每种上下文长度实际要花多少内存，让你选一个刚好够任务用、又不浪费的设置。

**它是一个网页：不用安装，也不会读取你电脑上的任何信息。** 你选择自己的电脑（Mac：芯片和内存；Windows：显卡和显存），其余数据都来自我们的数据文件。

> **不要直接把 num_ctx 设成 128K。** 模型宣传的上下文长度，并不是它真正用得好的长度。NVIDIA 的[RULER 测试](https://github.com/NVIDIA/RULER)用合成任务（比如在长文本里找某个事实）测试模型，把得分仍高于 85.6%（Llama-2-7B 在 4K 时的得分）的最长长度叫作*有效长度*。在它的结果表里（2026-12-10 查看，最长测到 128K），44 个模型中6 个达到了宣传的长度，5 个因为宣传长度超过 128K、而在 128K 时仍然通过，所以无法判断，**33 个没达到**。例如**InternLM2.5 7B** 宣传 1M token，有效长度只有 **4K**；**Llama 3.1 8B** 宣传 128K，有效长度是 **32K**。（这两个模型是在 [RULER 论文](https://arxiv.org/abs/2404.06654)发表后加入结果表的。）合成任务不等于你的任务，但设得太大还会多占内存、让每次回答都变慢。num_ctx 设得刚好够你的任务用就好。

## 怎么用

- **在线：** <https://maishi226.github.io/local-model-config-helper/>（GitHub Pages，来自 `main` 分支的 `docs/` 文件夹）。网页右上角可以切换中文和英文。
- **在自己电脑上：** 运行 `python3 -m http.server -d docs 8000`，然后打开 `http://localhost:8000`。（直接双击打开 `docs/index.html` 不行：浏览器会阻止它读取数据文件。）

## 两个页面

**第 1 页 · 找模型**

1. **你的电脑**：先选 **Mac** 或 **Windows**（一开始都不选）。Mac 选芯片和内存大小；Windows 先选 NVIDIA 或 AMD，再选台式或笔记本、显卡型号和显存。不确定的话，点链接会弹出窗口教你怎么查（Mac 看“关于本机”，Windows 看任务管理器）。页面会显示内存、GPU 能用多少（约 74%，见“主要局限”）和内存带宽，每一项都注明来源。
2. **你的电脑装得下的模型**：主流发布方（Qwen、Llama、Gemma、DeepSeek、Mistral、Phi、gpt-oss、Granite 等）的模型，要求能完全放在这台电脑的 GPU 上、并至少放得下 4K token 的上下文，并排显示这台电脑上的两个排名：**我们的评分**（以榜单质量为主，速度只在太慢时扣分，见 [`model_rank/`](model_rank/README.zh-CN.md)）和 [llmfit](https://github.com/AlexsJones/llmfit) 的评分，模型按我们的评分排序，llmfit 的评分和名次列在旁边作对比。Windows 上只列 129 个 llama.cpp 条目（MLX 只能在 Mac 上运行）。每一行显示精确的下载大小和最长能放的上下文。**下载哪个由你决定**；网页自己从不下载模型。点某一行的**选择**，就会带着这个模型进入第 2 页。

**第 2 页 · 设置上下文长度**（页面最上面显示你选的模型）

3. **设置**，命令放在最前面。llama.cpp 模型：选一个任务类型，或填一次请求需要多少 token（输入 + 输出），就会得到推荐的上下文长度（Ollama 里叫 `num_ctx`），以及**一条命令**：粘贴到“终端”（Mac）或 PowerShell（Windows）里运行，它会检查 Ollama 是否已安装并在运行，下载模型，再生成一个设好这个 num_ctx 的副本（例如 `qwen3:8b-16k`）。这条命令不会改 Ollama 本身的设置：如果推荐需要 q8_0 或 q4_0 KV 缓存，网页会提示，并给出手动步骤。MLX 模型什么都不用设：不需要设置上下文长度（但长输入仍然占内存、花时间，页面会提醒），页面直接给出命令（只下载模型）（见 [方法说明](METHODOLOGY.zh-CN.md#局限)）。
4. **更多信息**（想了解的人再看）：4K、8K、16K、32K、64K、128K token 时，分别用 f16、q8_0、q4_0 KV 缓存的总内存（模型 + KV 缓存 + 运行开销），以及你的电脑放不放得下；MLX 模型则显示我们的实测数据。技术性的说明都折叠起来，点开才显示。

## Mac 和 Windows 有什么差别

**内存大小决定能装下多大的模型，内存带宽主要决定生成得多快。**

| | Mac（统一内存） | Windows 电脑（独立显卡） |
|---|---|---|
| GPU 能用的内存 | **大**：和整个系统共用，总共 8–512 GB | **小**：只能用显卡自己的显存，4–32 GB |
| 带宽 | **通常较小**：68–614 GB/s（Ultra 芯片是 800–1,200） | **通常较大**：128–1,792 GB/s，一半的显卡在 384 以上（含 384） |
| 所以 | 能装下更大的模型，但通常生成较慢 | 通常生成更快，但装不下很大的模型 |

数字是我们数据里的 Mac、NVIDIA 和 AMD 显卡的规格。谁快谁慢是按带宽推算的，我们没有测试过 Windows 电脑。

## 主要局限

- **按 Mac 内存的约 74% 估计 GPU 可用内存。** 只在一台 Mac（M4，16 GB）上实测过；其他 Mac 都是未经测试的建议值，页面上也会注明。
- **Windows 完全没有测试过。** 每张显卡的显存也按 74% 计算；能不能放下、速度和排名都是算出来的，PowerShell 命令也没有在 Windows 电脑上试过。目前只支持 NVIDIA GeForce RTX 30、40、50 系和 AMD Radeon RX 6000、7000、9000 系显卡，不支持 Intel 显卡和没有这类显卡的电脑。
- **很多 AMD 显卡不在 Ollama 的 Windows 名单里**（2026-12-17 查看：只有台式的 RX 7600、7600 XT、7700 XT、7800 XT、7900 GRE、7900 XT、7900 XTX 在）。其他的应该可以通过 Vulkan 使用；页面上会写明是哪些卡。
- **只对 llama.cpp（GGUF）模型预测内存。** MLX 模型显示我们自己的实测数据（一台 16 GB 的 M4），有数据的才显示；超过约 8K token 后，MLX 的内存就不再符合公式。
- **公式只在两个 llama.cpp 模型上核对过**，对比的是 Ollama 报告的大小，每个设置只测了一次。
- **两个排名都不决定模型装不装得下。** llmfit（1.1.22，为每种 Mac 和显卡预先算好）偏爱小模型，估算时用的量化版本也比 Ollama 下载的更高。我们的评分（[`model_rank/`](model_rank/README.zh-CN.md)）用的是 whichllm 合并的公开榜单成绩；没有榜单成绩的模型不打分，而且还没用我们自己的实验验证过。
- **只看内存，不看回答质量**：模型能放下 128K token，不代表在这个长度下还答得好。

细节、数据来源和全部假设见 [METHODOLOGY.zh-CN.md](METHODOLOGY.zh-CN.md)。每项测量的原始数据和脚本在 [`experiments/`](experiments/README.zh-CN.md)。

## 文件

| 文件 | 作用 |
|---|---|
| `docs/index.html`、`docs/app.js` | 网页（两个页面，中英文） |
| `docs/calc.js` | 网页的计算：哪些模型装得下、各上下文长度的内存、num_ctx |
| `docs/data/` | 网页用的数据副本（由 `tools/build_site.py` 生成，不要手动改） |
| `data/models.json` | 我们整理的模型列表 |
| `data/mac_hardware/` | 每种 Apple 芯片 Mac 配置的数据（附来源），以及对应的 llmfit 说明书 |
| `data/llmfit_rankings.json` | 每种 Mac 配置的 llmfit 评分（由 `tools/rank_all_macs.py --merge` 从 `llmfit_rankings_llamacpp.json` 和 `llmfit_rankings_mlx.json` 合并而成） |
| `tools/rank_all_macs.py` | 为每种 Mac 配置运行一次 llmfit |
| `data/windows_hardware/` | NVIDIA RTX 30、40、50 系和 AMD RX 6000、7000、9000 系显卡的数据（103 种型号 + 显存组合，附来源），以及对应的 llmfit 说明书 |
| `data/llmfit_rankings_windows.json`、`tools/rank_all_windows.py` | 每种显卡的 llmfit 评分，以及生成它的脚本 |
| `tools/build_site.py` | 把 `data/` 复制到 `docs/data/` |
| `tools/check_calc.py` | 检查 `docs/calc.js` 和 Python 公式的结果是否完全一致 |
| `ctx_planner.py` | 内存和 KV 缓存公式，以及网页计算逻辑的 Python 版本（`docs/calc.js` 的参考实现） |
| `ollama_registry.py` | 从 Ollama 官方仓库读取模型大小和 KV 结构（用于生成模型列表） |
| `.github/workflows/check.yml` | 每次 push 自动运行：检查 Mac 和显卡配置文件、`docs/data/` 是否最新，以及 `tools/check_calc.py` |
| [`experiments/`](experiments/README.zh-CN.md) | 实验的原始数据和脚本 |
| [`model_rank/`](model_rank/README.zh-CN.md) | 我们自己的模型排名（以榜单质量为主，速度只作门槛），并与 llmfit 的排名对比；结果就是第 1 页的“我们的评分”一列 |
| `METHODOLOGY.md`、`METHODOLOGY.zh-CN.md` | 怎么判断装不装得下、怎么算内存和排序；数据来源；局限和假设 |
| `LICENSE`、`THIRD_PARTY_NOTICES.md` | MIT 协议；llmfit 和 whichllm 相关内容的版权声明 |

早先的本地版（一个读取 Mac 硬件和已下载模型的 Python 服务器，以及一个命令行工具）已于 2026-12-14 删除；在 git 历史中，提交 504e172 及之前的版本都还能找到。

## 致谢

- [llmfit](https://github.com/AlexsJones/llmfit)（MIT）：两个排名之一，以及模型名称。
- [whichllm](https://github.com/Andyyyy64/whichllm)（MIT）：我们自己排名用的榜单数据和质量公式；榜单成绩本身来自 [Artificial Analysis](https://artificialanalysis.ai/)、[LiveBench](https://livebench.ai/)、Open LLM Leaderboard 和 Chatbot Arena。
- [contextwindowvramcalculator.com](https://contextwindowvramcalculator.com/methodology)：逐层计算 KV 缓存的方法。
- [RULER](https://github.com/NVIDIA/RULER)：有效上下文长度的测试结果。

## 协议

[MIT](LICENSE)，© 2026 James M Huang。来自 llmfit 和 whichllm（都是 MIT）的内容见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
