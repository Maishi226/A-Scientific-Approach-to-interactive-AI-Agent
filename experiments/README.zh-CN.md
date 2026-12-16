[English](README.md) | 中文

# 实验

本地模型配置助手里“实测”说法背后的原始数据和脚本。所有实验都在**一台 Mac 上进行：Apple M4，16 GB 统一内存**，在 Apple Silicon 上运行 Ollama。日期取自文件。

当时没有记录、之后还要补上的：每次运行时具体的 macOS 版本和 Ollama 版本。

这里是副本，不是原件：作者 Mac 上的原始文件夹没有改动。含有作者主目录的文件路径都换成了 `~`。

大多数实验每个设置只跑了**一到两次**。请把它们当作在一台机器上的初步测量，而不是普遍结论。

## 总览

| 文件夹 | 日期 | 问题 | 模型 | 在本地模型配置助手里的用途 |
|---|---|---|---|---|
| `calibration/` | 2026-11-29 | 随着 num_ctx（llama.cpp）或输入（MLX）增大，KV 公式和 Ollama 实际占用的内存是否一致？ | llama3.2:3b、deepseek-r1:14b（llama.cpp）；qwen3.5:4b、qwen3.5:9b、gemma4:12b（MLX） | README“主要局限”里的公式检查 |
| `mlx_memory/` | 2026-12-09 | MLX 模型每个输入 token 占多少内存？MLX 理不理会 num_ctx？ | gemma4:12b、qwen3.5:4b、qwen3.5:9b（MLX） | `data/models.json` 里的 `ctx.mlx_measured`；“MLX 忽略 num_ctx” |
| `mlx_kv_cache_type/` | 2026-12-09 | `OLLAMA_KV_CACHE_TYPE`（q8_0 / q4_0）会不会改变 MLX 模型的内存？ | qwen3.5:9b（MLX） | “KV 缓存设置对 MLX 无效” |
| `models_json_build/` | 2026-12-09 | 哪些 llmfit 模型在 Ollama 里有，它们的精确大小和 KV 结构是什么？ | 128 个模型 | 生成 `data/models.json` |
| `week3_context_window/` | 2026-11-25/26 | 同样的输入，num_ctx 更大会不会改变等待时间、速度和内存？放在输入中间的事实还能不能找到？ | gemma4:12b、qwen3.5:4b、qwen3.5:9b、llama3.2:3b、deepseek-r1:14b、hf.co Gemma 4 12B GGUF | 第 2 页 deepseek-r1:14b 变慢的例子 |
| `week3_gpu_threads/` | 2026-11-25/26 | GPU 层数（num_gpu）和 CPU 线程数（num_thread）如何影响速度？ | llama3.2:1b/3b、qwen3.5:4b/9b、gemma4:12b、deepseek-r1:14b、hf.co Gemma 4 12B GGUF | 仅作背景 |
| `week4_window_memory/` | 2026-11-28 | 内存如何随窗口大小变化，以及在固定 16K 窗口下如何随输入长度变化？ | 同上，另加 hf.co Qwen3.5 9B GGUF | llama.cpp 和 MLX 内存行为的背景 |
| `week4_runner_defaults_gemma4-12b/` | 2026-12-03/04 | 同一个模型（Gemma 4 12B）在三种运行器里用默认设置：Ollama MLX、Ollama GGUF、llama-server | Gemma 4 12B | 背景：不同运行器的默认 num_ctx 不同 |
| `week4_ruler/` | 2026-12-02 | Gemma 4 12B（Unsloth Q4_K_M）的 RULER 测试，2K 到 16K | Gemma 4 12B | 仅作背景 |

## 主要发现：llama.cpp 和 MLX 处理 num_ctx 的方式不同

Ollama 运行模型时，要么用 llama.cpp（GGUF 版本），要么用 MLX（Apple 芯片上的 MLX 版本）。两者表现不同，所以网站让你为 llama.cpp 模型设置 num_ctx，而说 MLX 模型不用操心这个。全部在一台 16 GB 的 M4 上测得；大多数设置跑 1 到 2 次。

| 测了什么 | llama.cpp（GGUF） | MLX | 数据 |
|---|---|---|---|
| 同样的短提示，num_ctx 增大时的内存（Ollama 报告的大小） | 随 num_ctx 增大：llama3.2:3b 2.32 → 6.05 GB，deepseek-r1:14b 8.44 → 15.82 GB（num_ctx 2K → 32K） | 不变：gemma4:12b 7.65、qwen3.5:9b 7.73、qwen3.5:4b 4.07 GB，num_ctx 从 2K 到 32K 都一样 | `week4_window_memory/window_test_20261128_140119.csv` |
| 输入变长时的内存 | 一开始就按整个 num_ctx 预留 | 随对话里的 token 数增长（qwen3.5:9b 从约 1K 到约 15.5K token，7.18 → 7.78 GiB） | `mlx_kv_cache_type/kv_f16.csv`、`mlx_memory/` |
| 输入比 num_ctx 长 | Gemma 4 12B 什么都不设置（num_ctx 4,096）：约 6,900 和约 20,700 token 的输入被 HTTP 400 拒绝，16 次里 0 次回答；num_ctx 设为 32,768：8 次全对 | Gemma 4 12B 什么都不设置：同样约 6,900 和约 20,700 token 的输入完整读入，16 次全对；num_ctx 设为 2048 时，gemma4:12b、qwen3.5:4b 和 qwen3.5:9b 仍然完整读入约 4,000 token 的输入（3,844 / 3,861 / 3,898 token） | `week4_runner_defaults_gemma4-12b/`、`mlx_memory/mlx_mem_summary.csv` |
| KV 缓存类型（`OLLAMA_KV_CACHE_TYPE` q8_0 / q4_0） | 用更少的内存存 KV 缓存（这里没测） | 没有效果：qwen3.5:9b 在约 4K / 8K / 16K token 时为 7.335 / 7.467 / 7.778 GiB，f16、q8_0、q4_0 都一样 | `mlx_kv_cache_type/` |

所以对 llama.cpp 模型来说，num_ctx 既决定模型加载时占多少内存，也决定输入最长能有多长；它应该刚好够这个任务用。对 MLX 模型来说，num_ctx 没有作用：只有对话的长度决定内存。

## 细节和已知局限

### `calibration/`
- `ctx_calibration.csv`：每个设置一行，预测的内存和 Ollama 报告的大小（`ollama ps`）对比。这个大小是 Ollama 自己的数字，不是真实占用的内存（deepseek-r1:14b 在 2K 时为 7.86 GiB，比它 8.37 GiB 的模型文件还小）。`ctx_calibration_summary.csv`：每个模型的斜率（每 token 多少 KiB）和公式对比。
- llama.cpp 的行：num_ctx 为 2K、4K、8K、16K、32K，用短提示。MLX 的行：num_ctx 固定为 36,864，输入从约 800 到约 32,750 token 变化。
- 每个设置跑一次。
- 两个 `hf.co/unsloth/...` 的 GGUF 模型读数不可能正确（例如 12B 模型只有 0.65 GB），可能是测量出了问题；没有在任何地方使用。
- deepseek-r1:14b 在 16K 和 32K 时有一部分跑在 CPU 上（GPU 分别为 94% 和 73%）。
- 脚本：`calibrate_ctx.py`（2026-12-14 公开；注释是中文）。在装有 Ollama 的 Mac 上运行：`python3 calibrate_ctx.py --models llama3.2:3b`，会在当前文件夹写出 `ctx_calibration.csv` 和 `ctx_calibration_summary.csv`。它逐个加载模型，记录 Ollama 报告的大小（`/api/ps`）和 macOS 已用内存的变化，并和公式对比。

### `mlx_memory/`
- `mlx_mem_experiment.py`：长度随机排序，每次请求前卸载模型，每次请求后记录 `ollama ps` 的大小、所有 Ollama 进程在 macOS 上的内存占用、交换内存和空闲内存；拟合一条直线并给出 95% 置信区间；还检查一次 num_ctx 会不会截断输入。它会导入 `ollama_local.py` 和 `probe_manifests.py`，这两个文件 2026-12-14 已从主文件夹删除（网站不再读取电脑上的信息）；要重新运行，请从 commit 504e172 取回。
- `mlx_mem_raw.csv`：两轮共 58 次请求（第 1 轮：三个模型，1K 到 16K，各重复 2 次；第 2 轮：gemma4:12b 和 qwen3.5:4b，8K 到 24K，各重复 2 次）。
- 内存是在每次请求**之后**测的，不是读入输入时的峰值。
- gemma4:12b 有几次运行出现了交换内存（16 GB 对它来说比较紧）。
- gemma4:12b：同样长度的重复测量有时正好相差 0.3125 GiB（例如约 9,760 token 时 7.90 对 8.22 GiB；约 19,460 和 23,350 token 时也是），所以它的内存是一级一级跳的。

### `mlx_kv_cache_type/`
- qwen3.5:9b（MLX），1K / 4K / 8K / 16K，每种 KV 缓存类型各跑一次；换文件之间用 `OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=<类型>` 重启 Ollama。
- 每个设置跑一次。没有在日志里确认服务器真的用新设置重启了。

### `models_json_build/`
- `llmfit_candidates.txt`：主流发布方的候选模型。`llmfit_ollama_names.py` 对每个模型调用 `llmfit info --json`（输出 `llmfit_ollama_names.json`）。
- `ollama_sizes.py` / `ollama_sizes_mlx.py`：从 Ollama 仓库读取精确大小和 KV 结构（只读清单和文件头，不下载模型），分别针对 GGUF 和 MLX 版本。
- 脚本假设项目文件夹在 `~/Desktop/ctx_tool`。
- 在这些输出之上的手工修正，写在 `data/models.json` 里（`sources`、`removed`）。
- `verify_models.py`：检查每个 `hf_name` 在 HuggingFace 上是否存在，以及 HuggingFace 和 Ollama 的参数量是否相差在 10% 以内（带视觉部分的模型跳过）；只读，写出 `verify_report.csv`。它分不清同样大小的不同发布版本；见主 README。

### `week3_context_window/`
- `Context-size.py` → `ctx_needle_results.csv`：把一个暗号放在填充文本中间，num_ctx 从 4K 到 64K，输入填到 50% 或 90%，每个设置一次。`ctx_needle_results_original.csv` 是更早的一次运行：其中 gemma4:12b 的前两行（num_ctx 4K）实际加载的上下文是 65,536（`ollama ps` 显示），而不是 4,096，并且多了 2 行 gemma4:12b。之后的 `ctx_needle_results.csv` 这几行的上下文是对的，另加了 hf.co Gemma 4 12B Q4_K_M 模型（7 行），表头前面多了一行。
- `SameInput-DiffCnx.py` → `window_only_results.csv`：同样约 3,000 token 的输入，num_ctx 从 4K 到 64K，每个一次。第 2 页 deepseek-r1:14b 的例子来自这里（每行一次）。
- 长度是从短到长依次跑的，所以发热和长度的影响没有分开。

### `week3_gpu_threads/`
- `GPU_Thread.py` → `gpu_thread_results.csv`：(A) GPU 层数 0 / 25 / 50 / 100%，(B) 线程数 1 到 10，(C) 只用 CPU 时的线程数。
- `thread_order_check.py` → `thread_order_check.csv`：线程数 1 和 10 交替运行，中间停 60 秒，检查线程结果是否由顺序（发热）造成。

### `week4_window_memory/`
- `window_test.py` → `window_test_*.csv`：窗口 2K 到 32K，短提示，每个跑 2 次。
- `prompt-memory-test.py` → `prompt_memory_16k_*.csv`：窗口固定为 16K，输入为 10%、50%、90%。

### `week4_runner_defaults_gemma4-12b/`
- `runner_defaults_test.py` → `results.csv`：短问题（A），长文档开头处的事实（B、C），每种运行器都用默认设置。`defaults_*.json`：每种运行器报告的默认值。`llama.log`：llama-server 的日志。
- `updated-code-result/`：之后用更新过的脚本对 Ollama GGUF 版本又跑了一次，包括输入超过默认 4K 上下文时 Ollama 返回的错误，以及 num_ctx 为 32K 的一次运行。

### `week4_ruler/`
- `leaderboard.md`：Gemma 4 12B（Unsloth Q4_K_M）到 16K 的 RULER 结果表。用 NVIDIA 的 [RULER](https://github.com/NVIDIA/RULER) 代码运行（这里没有包含）。

## 没有包含的
会议记录和录音、周报（.docx）、截图、第 3 周编程测试里模型写出的 HTML 页面，以及 RULER 的源代码。
