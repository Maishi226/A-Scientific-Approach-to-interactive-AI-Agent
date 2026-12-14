#!/usr/bin/env python3
"""校准测试: 自动识别每个模型的 runner, 按 runner 的特点选择测法, 结果写入 CSV。

  llamacpp : KV cache 在加载时按 num_ctx 预分配  -> 改变 num_ctx, 看内存怎么变 (ctx 扫描)
  mlx      : KV cache 随实际 prompt 增长         -> num_ctx 固定, 改变 prompt 长度, 看内存怎么变 (prompt 扫描)

runner 怎么识别: 先加载一次小 ctx, 然后读 /api/ps (有 runner 字段就用), 没有就解析 `ollama ps` 的 RUNNER 列。

内存读两个数, 互相印证 (取测试期间的峰值):
  actual_gib    = /api/ps 里的 SIZE (Ollama 自己报的)
  sys_delta_gib = 系统已用内存相比"加载前"多出来多少 (不依赖 Ollama 的报告; 受其他程序干扰, 请关掉大程序)
注意: 我不确定 MLX 的 SIZE 会不会随 prompt 更新, 所以才同时记 sys_delta_gib。

用法:
    python3 calibrate_ctx.py                       # 测 MODELS 里全部模型, 自动选测法
    python3 calibrate_ctx.py --models qwen3.5:4b   # 只测名字包含这些字样的模型
    python3 calibrate_ctx.py --mode both           # 两种测法都做 (默认 auto: 按 runner 选)
    python3 calibrate_ctx.py --runner mlx          # 识别不出来时手动指定
    python3 calibrate_ctx.py --ctxs 4096 16384     # ctx 扫描的档位
    python3 calibrate_ctx.py --prompts 1024 8192   # prompt 扫描的长度 (tokens)
    python3 calibrate_ctx.py --dump-info 模型名     # 打印模型结构信息 (排查用)

已测过的组合会自动跳过, 可以中断后继续。默认全部都测 (不跳过预测会超预算的组合)。
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

GIB = 1024 ** 3

# 要测试的模型 (名字要和 `ollama list` 里完全一致)。想临时只测几个, 用 --models 覆盖。
MODELS = [
    "llama3.2:3b",
    "qwen3.5:4b",
    "qwen3.5:9b",
    "hf.co/unsloth/Qwen3.5-9B-GGUF:Q4_K_M",
    "gemma4:12b",
    "hf.co/unsloth/gemma-4-12b-it-GGUF:Q4_K_M",
    "deepseek-r1:14b",
]

NOTE_KEYS = ("sliding", "interval", "ssm", "linear", "expert_count", "full_attention")
SKIP_PARTS = ("vision", "clip", "audio", "projector", "mm.")

FIELDS = ["model", "runner", "mode", "setting", "num_ctx", "prompt_tokens", "status",
          "weights_gib", "kv_per_token_kib", "kv_pred_gib", "pred_total_gib",
          "actual_gib", "vram_gib", "gpu_pct", "sys_delta_gib", "ps_context",
          "implied_overhead_gib", "error_gib", "error_pct", "load_s", "arch_notes"]

VOCAB = ("the of and to in is that it for with as was on are by this from or an be at which have not "
         "but had his they you were their one all we can her has there been if more when will would who "
         "so no she other its may these two like him into time up out about than then them could "
         "system memory model window token cache context prompt value query layer weight").split()


# ---------------- Ollama API ----------------
def api(host: str, path: str, payload: dict | None = None, timeout: int = 600) -> dict:
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(host + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read() or b"{}")


def unload_all(host: str) -> None:
    for m in api(host, "/api/ps").get("models", []):
        try:
            api(host, "/api/generate", {"model": m["name"], "keep_alive": 0}, timeout=60)
        except Exception:
            pass
    for _ in range(30):
        if not api(host, "/api/ps").get("models"):
            return
        time.sleep(1)


def find_ps_entry(host: str, model: str) -> dict | None:
    loaded = api(host, "/api/ps").get("models", [])
    for m in loaded:
        if model in (m.get("name"), m.get("model")):
            return m
    return loaded[0] if len(loaded) == 1 else None


# ---------------- 系统内存 ----------------
def used_gib() -> float:
    """系统已用内存 (总量 − 可用)。读不到返回 0。"""
    try:
        import psutil
        vm = psutil.virtual_memory()
        return (vm.total - vm.available) / GIB
    except ImportError:
        pass
    if sys.platform == "darwin":
        try:
            out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=10).stdout
            total = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout)
            page = int(re.search(r"page size of (\d+)", out).group(1))
            avail = sum(int(re.search(rf"{k}:\s+(\d+)", out).group(1)) for k in ("Pages free", "Pages inactive", "Pages speculative"))
            return (total - avail * page) / GIB
        except Exception:
            return 0.0
    return 0.0


# ---------------- runner 识别 ----------------
def norm_runner(s: str) -> str:
    s = str(s).strip().lower()
    return "mlx" if "mlx" in s else "llamacpp" if "llama" in s else (s or "unknown")


def detect_runner(ps_entry: dict | None, name: str) -> str:
    for k, v in (ps_entry or {}).items():
        if isinstance(v, str) and any(t in k.lower() for t in ("runner", "engine", "backend")):
            return norm_runner(v)
    try:   # 兜底: 解析 `ollama ps` 的 RUNNER 列
        out = subprocess.run(["ollama", "ps"], capture_output=True, text=True, timeout=15).stdout
    except Exception:
        return "unknown"
    lines = [l for l in out.splitlines() if l.strip()]
    if len(lines) < 2:
        return "unknown"
    cols = re.split(r"\s{2,}", lines[0].strip())
    if "RUNNER" not in cols:
        return "unknown"
    idx = cols.index("RUNNER")
    rows = [re.split(r"\s{2,}", l.strip()) for l in lines[1:]]
    rows = [r for r in rows if len(r) > idx]
    match = [r for r in rows if r[0] == name] or (rows if len(rows) == 1 else [])
    return norm_runner(match[0][idx]) if match else "unknown"


# ---------------- 模型结构 -> KV 预测 ----------------
def find(info: dict, name: str):
    arch = info.get("general.architecture", "")
    v = info.get(f"{arch}.{name}")
    if v is not None:
        return v
    for k, val in info.items():
        if k.endswith("." + name) and not any(p in k for p in SKIP_PARTS):
            return val
    return None


def kv_elems_per_token(info: dict) -> int:
    """每个 token 的 KV 元素个数。缺必要的键时抛 KeyError。head_count_kv 是数组时按总和算。"""
    arch = info.get("general.architecture", "?")

    def need(name):
        v = find(info, name)
        if v is None:
            raise KeyError(f"model_info 里找不到 '{name}' (架构 {arch})")
        return v

    n_layers = int(need("block_count"))
    n_heads = need("attention.head_count")
    nh = max(int(x) for x in n_heads) if isinstance(n_heads, list) else int(n_heads)
    kv = find(info, "attention.head_count_kv")
    kv = n_heads if kv is None else kv
    kv_sum = sum(int(x) for x in kv) if isinstance(kv, list) else int(kv) * n_layers
    key_len = find(info, "attention.key_length")
    key_len = int(key_len) if key_len is not None else int(need("embedding_length")) // nh
    val_len = int(find(info, "attention.value_length") or key_len)
    return (key_len + val_len) * kv_sum


def native_ctx(info: dict) -> int | None:
    v = find(info, "context_length")
    return int(v) if v is not None else None


def arch_notes(info: dict) -> str:
    arch = info.get("general.architecture", "")
    return ";".join(f"{k[len(arch) + 1:]}={v}" for k, v in info.items()
                    if k.startswith(arch + ".") and any(p in k for p in NOTE_KEYS)
                    and isinstance(v, (int, float, str, bool)))


def show_keys(info: dict, only_relevant: bool = True) -> None:
    for k, v in info.items():
        if k.startswith("tokenizer."):
            continue
        if only_relevant and not any(p in k for p in ("attention", "block_count", "embedding", "context", "architecture", "head")):
            continue
        sv = str(v)
        print(f"    {k} = {sv[:90]}{'...' if len(sv) > 90 else ''}")


# ---------------- 一次测量 ----------------
def measure(host: str, name: str, num_ctx: int, prompt: str, timeout: int) -> dict:
    """卸载所有模型 -> 记基线 -> 用 num_ctx + prompt 发一次请求, 期间不断采样, 返回峰值。"""
    unload_all(host)
    time.sleep(2)
    base = statistics.median([(time.sleep(0.3), used_gib())[1] for _ in range(3)])
    box: dict = {}

    def work():
        try:
            box["resp"] = api(host, "/api/generate", {"model": name, "prompt": prompt, "stream": False,
                              "keep_alive": "10m", "options": {"num_ctx": num_ctx, "num_predict": 1}}, timeout)
        except Exception as e:
            box["err"] = e

    t0 = time.time()
    th = threading.Thread(target=work, daemon=True)
    th.start()
    peak_ps, peak_vram, peak_sys, last_ps = 0, 0, 0.0, None
    while th.is_alive():
        th.join(0.5)
        try:
            p = find_ps_entry(host, name)
            if p:
                last_ps = p
                peak_ps, peak_vram = max(peak_ps, p.get("size", 0)), max(peak_vram, p.get("size_vram", 0))
        except Exception:
            pass
        peak_sys = max(peak_sys, used_gib() - base)
    load_s = time.time() - t0
    if "err" in box:
        raise box["err"]
    p = find_ps_entry(host, name) or last_ps
    if not p:
        raise RuntimeError("请求结束后 /api/ps 里找不到该模型")
    peak_ps, peak_vram = max(peak_ps, p.get("size", 0)), max(peak_vram, p.get("size_vram", 0))
    return {"ps": p, "ps_gib": peak_ps / GIB, "vram_gib": peak_vram / GIB, "sys_gib": peak_sys,
            "prompt_tokens": box["resp"].get("prompt_eval_count"), "load_s": load_s}


def make_prompt(words: int) -> str:
    return " ".join(VOCAB[i % len(VOCAB)] for i in range(max(words, 1)))


# ---------------- CSV ----------------
def fnum(x, nd=3):
    return "" if x is None else round(x, nd)


def ffloat(x):
    return float(x) if x not in ("", None) else None


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def prepare_csv(path: Path) -> None:
    """旧版本的 CSV 列不一样, 直接追加会错位: 改名备份, 重新开始。"""
    if not path.exists():
        return
    with path.open(newline="") as f:
        header = next(csv.reader(f), [])
    if header != FIELDS:
        bak = path.with_name(path.stem + f"_old_{int(time.time())}.csv")
        path.rename(bak)
        print(f"(旧格式的 {path.name} 已备份为 {bak.name}, 本次写新文件)\n")


def dash(v) -> str:
    return '-' if v == '' else str(v)


def slope(xs: list[float], ys: list[float]) -> tuple[float, float]:
    mx, my = statistics.mean(xs), statistics.mean(ys)
    s = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return s, my - s * mx


# ---------------- 汇总 ----------------
def summarize(rows: list[dict], out: Path) -> None:
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        if r["status"] == "ok":
            groups.setdefault((r["model"], r["mode"]), []).append(r)

    summary = []
    for (model, mode), rs in groups.items():
        xk = "num_ctx" if mode == "ctx" else "prompt_tokens"
        rs = [r for r in rs if ffloat(r[xk]) is not None]
        xs = [float(r[xk]) for r in rs]
        if len(set(xs)) < 2:
            continue
        s_ps, ic_ps = slope(xs, [float(r["actual_gib"]) * GIB for r in rs])
        sys_ys = [ffloat(r["sys_delta_gib"]) for r in rs]
        s_sys = slope(xs, [v * GIB for v in sys_ys])[0] if all(v is not None for v in sys_ys) else None
        weights = float(rs[0]["weights_gib"])
        pred = ffloat(rs[0]["kv_per_token_kib"])
        errs = [abs(v) for v in (ffloat(r["error_pct"]) for r in rs) if v is not None]
        summary.append({
            "model": model, "runner": rs[0]["runner"], "mode": mode, "n_points": len(rs),
            "x_min": int(min(xs)), "x_max": int(max(xs)),
            "ps_kib_per_token": fnum(s_ps / 1024, 1),
            "sys_kib_per_token": fnum(s_sys / 1024, 1) if s_sys is not None else "",
            "pred_kib_per_token": fnum(pred, 1),
            "ps_over_pred": fnum(s_ps / 1024 / pred, 2) if pred else "",
            "weights_gib": fnum(weights, 2),
            "fit_overhead_gib": fnum(ic_ps / GIB - weights, 2),
            "mean_abs_error_pct": fnum(statistics.mean(errs), 1) if errs else "",
        })

    if not summary:
        print("\n(数据点不足, 无法汇总: 每个模型/测法至少需要 2 个不同取值的成功测量)")
        return
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)

    print("\n=== 汇总 ===  (每 token 多占多少 KiB; ctx 测法横轴是 num_ctx, prompt 测法横轴是实际 prompt tokens)")
    print(f"{'model':<42}{'runner':<9}{'测法':<7}{'SIZE斜率':>9}{'系统斜率':>9}{'预测':>8}{'拟合开销GiB':>12}")
    for s in summary:
        print(f"{s['model']:<42}{s['runner']:<9}{s['mode']:<7}{s['ps_kib_per_token']:>9}"
              f"{dash(s['sys_kib_per_token']):>9}{dash(s['pred_kib_per_token']):>8}{s['fit_overhead_gib']:>12}")
    print(f"\n汇总已写入 {out}")
    print("怎么看: 斜率≈0 说明内存基本不随这个变量变化。SIZE斜率是 Ollama 报的, 系统斜率是系统内存的实际变化;\n"
          "如果 MLX 的 SIZE 斜率是 0 而系统斜率 >0, 说明 Ollama 的 SIZE 没有反映 MLX 的动态内存, 应以系统斜率为准。")


# ---------------- 主流程 ----------------
def main() -> None:
    ap = argparse.ArgumentParser(description="按 runner 校准内存预测")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--models", nargs="*", help="只测名字包含这些字样的模型 (覆盖脚本里的 MODELS)")
    ap.add_argument("--mode", choices=["auto", "ctx", "prompt", "both"], default="auto")
    ap.add_argument("--runner", choices=["auto", "llamacpp", "mlx"], default="auto", help="手动指定 runner")
    ap.add_argument("--ctxs", nargs="*", type=int, default=[2048, 4096, 8192, 16384, 32768])
    ap.add_argument("--prompts", nargs="*", type=int, default=[1024, 4096, 8192, 16384, 32768], help="prompt 扫描的目标长度 (tokens)")
    ap.add_argument("--overhead", type=float, default=0.5, help="预测时使用的固定开销 GiB")
    ap.add_argument("--kv-bytes", type=float, default=2.0, help="KV 每元素字节 (f16=2, q8_0≈1.06)")
    ap.add_argument("--timeout", type=int, default=900, help="单次请求超时秒数")
    ap.add_argument("--dump-info", metavar="MODEL", help="只打印这个模型的 model_info 键然后退出")
    ap.add_argument("--out", default="ctx_calibration.csv")
    ap.add_argument("--summary-out", default="ctx_calibration_summary.csv")
    a = ap.parse_args()

    out, sum_out = Path(a.out), Path(a.summary_out)
    if a.dump_info:
        show_keys(api(a.host, "/api/show", {"model": a.dump_info, "name": a.dump_info})["model_info"], only_relevant=False)
        return
    try:
        tags = api(a.host, "/api/tags")["models"]
    except Exception as e:
        sys.exit(f"连不上 Ollama ({e})。请先打开 Ollama 应用或运行 `ollama serve`。")

    if a.models:
        tags = [m for m in tags if any(s.lower() in m["name"].lower() for s in a.models)]
    else:
        by_name = {m["name"]: m for m in tags}
        for n in MODELS:
            if n not in by_name:
                print(f"⚠ 没找到模型 {n} (请对照 `ollama list`), 已跳过")
        tags = [by_name[n] for n in MODELS if n in by_name]
    if not tags:
        sys.exit("没有匹配的模型。")

    prepare_csv(out)
    done = {(r["model"], r["mode"], int(r["setting"])) for r in read_rows(out) if r["status"] in ("ok", "skipped_over_native")}
    new_file = not out.exists()
    f = out.open("a", newline="")
    w = csv.DictWriter(f, fieldnames=FIELDS)
    if new_file:
        w.writeheader()

    def emit(row: dict) -> None:
        w.writerow({k: row.get(k, "") for k in FIELDS})
        f.flush()

    print(f"测试 {len(tags)} 个模型, 结果 -> {out}\n")
    for m in tags:
        name, weights_gib = m["name"], m["size"] / GIB
        try:
            info = api(a.host, "/api/show", {"model": name, "name": name})["model_info"]
        except Exception as e:
            print(f"[{name}] 读取模型信息失败: {type(e).__name__}: {e}")
            emit({"model": name, "status": f"error_info:{type(e).__name__}"})
            continue
        native, notes = native_ctx(info), arch_notes(info)
        try:
            kv_per_tok = kv_elems_per_token(info) * a.kv_bytes
            kv_txt = f"公式预测 KV {kv_per_tok / 1024:.0f} KiB/token"
        except Exception as e:
            kv_per_tok, kv_txt = None, "无法用公式预测 KV (只做实测)"
            print(f"[{name}] ⚠ {type(e).__name__}: {e}")

        # --- 探测 runner: 小 ctx 加载一次 ---
        try:
            probe = measure(a.host, name, 2048, "Hi", a.timeout)
        except Exception as e:
            print(f"[{name}] 探测加载失败: {type(e).__name__}: {e}")
            emit({"model": name, "status": f"error_probe:{type(e).__name__}"})
            continue
        runner = a.runner if a.runner != "auto" else detect_runner(probe["ps"], name)
        modes = ["ctx", "prompt"] if a.mode == "both" else [a.mode] if a.mode != "auto" else \
                (["prompt"] if runner == "mlx" else ["ctx"])
        how = {"ctx": "改 num_ctx", "prompt": "改 prompt 长度"}
        print(f"[{name}] runner={runner} | 权重 {weights_gib:.2f} GiB | {kv_txt} | 原生 ctx {native or '未知'}"
              f"{' | ' + notes if notes else ''}\n   测法: {' + '.join(how[x] for x in modes)}"
              + ("   (没识别出 runner, 按 llamacpp 的测法; 可用 --runner 指定)" if runner == "unknown" and a.mode == "auto" else ""))

        prompt_num_ctx = -(-int(max(a.prompts) * 1.1 + 512) // 1024) * 1024
        if native:
            prompt_num_ctx = min(prompt_num_ctx, native)

        for mode in modes:
            tok_per_word = 1.3
            for setting in (a.ctxs if mode == "ctx" else a.prompts):
                if (name, mode, setting) in done:
                    print(f"   {mode} {setting:>6}  已测过, 跳过")
                    continue
                if mode == "ctx":
                    num_ctx, prompt = setting, "Hi"
                else:
                    num_ctx, prompt = prompt_num_ctx, make_prompt(int(setting / tok_per_word))
                base = {"model": name, "runner": runner, "mode": mode, "setting": setting, "num_ctx": num_ctx,
                        "weights_gib": fnum(weights_gib), "arch_notes": notes,
                        "kv_per_token_kib": fnum(kv_per_tok / 1024, 2) if kv_per_tok is not None else ""}
                if native and (setting if mode == "ctx" else setting + 256) > native:
                    print(f"   {mode} {setting:>6}  超过模型原生 {native}, 跳过")
                    emit({**base, "status": "skipped_over_native"})
                    continue
                try:
                    r = measure(a.host, name, num_ctx, prompt, a.timeout)
                except Exception as e:
                    print(f"   {mode} {setting:>6}  失败: {type(e).__name__}: {e}")
                    emit({**base, "status": f"error:{type(e).__name__}"})
                    continue

                ptok = r["prompt_tokens"]
                if mode == "prompt" and ptok:
                    tok_per_word = ptok / max(len(prompt.split()), 1)
                    if ptok < 0.8 * setting:
                        print(f"      ⚠ 实际 prompt 只有 {ptok} tokens (目标 {setting}), 可能被截断或估算偏差, 汇总以实际值为准")
                kv_tokens = num_ctx if mode == "ctx" else ((ptok or setting) + 1)
                kv_gib = kv_tokens * kv_per_tok / GIB if kv_per_tok is not None else None
                pred = weights_gib + kv_gib + a.overhead if kv_gib is not None else None
                actual = r["ps_gib"]
                row = {**base, "status": "ok", "prompt_tokens": ptok if ptok is not None else "",
                       "kv_pred_gib": fnum(kv_gib), "pred_total_gib": fnum(pred),
                       "actual_gib": fnum(actual), "vram_gib": fnum(r["vram_gib"]),
                       "gpu_pct": fnum(100 * r["vram_gib"] / actual, 0) if actual else "",
                       "sys_delta_gib": fnum(r["sys_gib"]), "ps_context": r["ps"].get("context_length", ""),
                       "implied_overhead_gib": fnum(actual - weights_gib - kv_gib) if kv_gib is not None else "",
                       "error_gib": fnum(actual - pred) if pred is not None else "",
                       "error_pct": fnum(100 * (actual - pred) / actual, 1) if pred is not None else "",
                       "load_s": fnum(r["load_s"], 1)}
                emit(row)
                cmp_txt = (f"预测 {pred:5.2f} 实际 {actual:5.2f} ({row['error_pct']}%)" if pred is not None
                           else f"SIZE {actual:5.2f}")
                label = f"num_ctx={num_ctx}" if mode == "ctx" else f"prompt≈{ptok}tok"
                print(f"   {label:<18} {cmp_txt} GiB | 系统内存 +{r['sys_gib']:.2f} GiB | GPU {row['gpu_pct']}% | {r['load_s']:.0f}s")

    try:
        unload_all(a.host)
    except Exception:
        pass
    f.close()
    summarize(read_rows(out), sum_out)
    print(f"\n原始数据: {out}")


if __name__ == "__main__":
    main()
