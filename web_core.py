"""Logic behind the ctx_tool website. No web framework in here: app.py only exposes these
functions over HTTP, so everything can be tested without a server.

Everything is reused from the existing ctx_tool modules:
  hw_fit_mac.py      chip, memory, GPU memory limit (read from macOS / Metal, as Ollama does)
  ollama_local.py    model details from the files Ollama downloaded (registry as fallback)
  ctx_planner.py     per-layer KV cache formula (full / sliding-window / fixed-state layers)
  bench_ctx.py       the speed test (requests, calibration, GPU share)
  probe_manifests.py the list of downloaded models
  catalog.py         our curated model list (data/models.json)
  llmfit_bridge.py   llmfit's ranking of models for this computer
  whichllm_bridge.py whichllm's ranking (benchmark results), the other choice of ranking
"""
import math
import random
import statistics
import threading
from typing import Optional

import bench_ctx
import catalog
import llmfit_bridge
import whichllm_bridge
import probe_manifests
from ctx_planner import GB, KV_TYPES, describe_layout, kv_bytes, layout_from_config, layout_from_gguf, \
    max_tokens, round_down, round_up
from hw_fit_mac import detect
from ollama_local import get_model_info
from ollama_registry import RegistryError

TABLE_LENGTHS = [4096, 8192, 16384, 32768, 65536, 131072]   # memory table: 4K to 128K
DEFAULT_LEVELS = [4096, 8192, 16384]                         # speed test default
HEADROOM = 0.9                                               # 10% of the KV budget kept spare
LLMFIT_URL = "https://github.com/AlexsJones/llmfit"

_bench_lock = threading.Lock()


class UserError(Exception):
    """A problem the user can fix; shown on the page as is."""


def _clean(value):
    """Make a result safe for JSON: NaN / infinity become None."""
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


def fmt_k(tokens: int) -> str:
    return bench_ctx.fmt_k(int(tokens))


# ---------------- this Mac ----------------
def _hardware():
    try:
        return detect()
    except SystemExit as error:                                # detect() exits off macOS
        raise UserError(str(error) or "This tool needs a Mac with Apple Silicon.")


def _gpu_source(hw) -> str:
    return hw.gpu_limit_source or "read from macOS"


def system_info() -> dict:
    hw = _hardware()
    return _clean({
        "chip": hw.chip,
        "memory_gb": round(hw.ram_total_gb, 1),
        "available_gb": round(hw.ram_available_gb, 1),
        "gpu_limit_gb": round(hw.gpu_limit_gb, 1),
        "gpu_limit_source": _gpu_source(hw),
        "bandwidth_gbs": hw.bandwidth_gbs,
        "llmfit_url": LLMFIT_URL,
    })


# ---------------- downloaded models ----------------
def _downloaded() -> list:
    try:
        return sorted({name for name, _ in probe_manifests.list_manifests()})
    except SystemExit:                                         # no Ollama model folder
        return []


def list_models() -> dict:
    """Models Ollama has downloaded on this Mac (read from its model folder; Ollama need not run).

    `models` stays a plain list of names (as before); `details` adds the llmfit name of each
    model that is in our curated list.
    """
    names = _downloaded()
    details = []
    for name in names:
        entry = catalog.by_ollama(name)
        details.append({"name": name, "llmfit_name": entry["name"] if entry else None,
                        "hf_name": entry.get("hf_name") if entry else None,
                        "in_catalog": entry is not None})
    return {"models": names, "details": details, "folder": str(probe_manifests.ROOT), "llmfit_url": LLMFIT_URL}


# ---------------- recommended models (llmfit + our list) ----------------
MIN_USEFUL_CTX = 4096          # a model must hold at least this many tokens fully on the GPU to be recommended


RANKERS = ("llmfit", "whichllm")
WHICHLLM_URL = "https://github.com/Andyyyy64/whichllm"


def recommend(overhead: float = 0.5, ranker: str = "llmfit") -> dict:
    """Models from our curated list that fit this Mac's GPU, ranked by llmfit or whichllm.

    Fit is decided by our own algorithm: exact download size (weights, from the Ollama registry)
    + runtime overhead + our KV estimate must stay within the GPU memory limit read from macOS
    (Metal, the value Ollama uses), for at least MIN_USEFUL_CTX tokens with the default f16 cache.
    The ranker only supplies the order (its score); models it did not score come last, by size.
    """
    if ranker not in RANKERS:
        raise UserError(f"Unknown ranking {ranker!r}: choose llmfit or whichllm.")
    hw = _hardware()
    downloaded = {catalog.normalize(n) for n in _downloaded()}
    bridge = llmfit_bridge if ranker == "llmfit" else whichllm_bridge
    rank = bridge.ranking()
    ranked = rank.get("ranked", {})
    bpe = dict(KV_TYPES)["f16"]

    fits, too_big = [], 0
    for m in catalog.models():
        c = m.get("ctx") or {}
        layout = catalog.layout_of(m)
        weights_gb = c.get("weights_gib")
        if layout is None or weights_gb is None:
            continue
        # The vision projector is loaded onto the GPU together with the model, so it counts too.
        weights_gb = weights_gb + (c.get("projector_gib") or 0.0)
        native = c.get("native_context") or layout.native or None
        runner = c.get("runner") or "llamacpp"
        if runner == "mlx":
            # MLX memory is not predicted (it grew faster than the formula above ~8K tokens), so no
            # context is predicted: the model is listed when the model itself (exact size) + overhead fits.
            if hw.gpu_limit_gb - weights_gb - overhead <= 0:
                too_big += 1
                continue
            max_ctx = None
        else:
            kv_budget = (hw.gpu_limit_gb - weights_gb - overhead) * HEADROOM * GB
            max_ctx = round_down(max_tokens(layout, kv_budget, bpe, native)) if kv_budget > 0 else 0
            if max_ctx < MIN_USEFUL_CTX:
                too_big += 1
                continue
        r = ranked.get(m["name"], {})
        fits.append({
            "name": m["name"], "hf_name": m.get("hf_name") or m["name"],
            "family": m.get("family"), "provider": m.get("provider"),
            "parameter_count": m.get("parameter_count"), "ollama_name": m["ollama_name"],
            "runner": runner,
            "based_on": c.get("based_on"),
            "download_gb": m.get("download_gb"), "native_ctx": native, "max_ctx": max_ctx,
            "max_ctx_is_low_estimate": max_ctx is not None and "overestimates" in (layout.note or ""),
            # MLX: no prediction, only what we measured ourselves (longest input tested), if any
            "mlx_measured_top": _measured_top(c) if runner == "mlx" else None,
            # only what llmfit itself says right now (models.json keeps no unchecked use_case)
            "use_case": r.get("use_case"),
            "score": r.get("score"),
            "downloaded": catalog.normalize(m["ollama_name"]) in downloaded,
            "pull": f"ollama pull {m['ollama_name']}",
        })
    fits.sort(key=lambda x: (x["score"] is None, -(x["score"] or 0), -(x["download_gb"] or 0)))
    fit_total = len(fits)
    scored = sum(1 for x in fits if x["score"] is not None)
    if ranker == "whichllm" and rank.get("ok"):
        # whichllm only scores models it has benchmark results for: show only those (decided by Maishi)
        fits = [x for x in fits if x["score"] is not None]
    return _clean({
        "models": fits, "fit_total": fit_total, "too_big": too_big, "catalog_size": len(catalog.models()),
        "gpu_limit_gb": round(hw.gpu_limit_gb, 1), "gpu_source": _gpu_source(hw),
        "min_ctx": MIN_USEFUL_CTX,
        "ranker": {"name": ranker, "ok": rank.get("ok", False), "installed": rank.get("installed", False),
                   "error": rank.get("error"), "version": rank.get("version"),
                   "scored": scored, "only_scored": ranker == "whichllm" and bool(rank.get("ok")),
                   "install": bridge.INSTALL_HINT,
                   "url": LLMFIT_URL if ranker == "llmfit" else WHICHLLM_URL},
        "catalog_version": catalog.load().get("version"),
    })


# ---------------- memory plan ----------------
def _layout(info):
    if info.runner == "mlx":
        if not info.config:
            raise UserError("This MLX model has no config.json, so its memory cannot be estimated.")
        layout = layout_from_config(info.config)
    else:
        if not info.meta:
            raise UserError("Could not read this model's GGUF header.")
        layout = layout_from_gguf(info.meta)
    if not layout.native:
        layout.native = info.native_ctx or 0
    return layout


def _apply_steps(model: str, num_ctx: int, kv: str, runner: str) -> list:
    steps = [
        {"title": "In an interactive session",
         "code": f"ollama run {model}\n/set parameter num_ctx {num_ctx}"},
        {"title": "In a Modelfile (then run ollama create)",
         "code": f"FROM {model}\nPARAMETER num_ctx {num_ctx}"},
        {"title": "In an API request body",
         "code": f'"options": {{"num_ctx": {num_ctx}}}'},
    ]
    if kv != "f16" and runner == "llamacpp":
        steps.insert(0, {"title": f"First, restart Ollama with a {kv} KV cache",
                         "code": f"OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE={kv} ollama serve"})
    return steps


def plan(model: str, need: Optional[int] = None, overhead: float = 0.5) -> dict:
    """Memory for 4K..128K with each KV cache type, and a num_ctx recommendation if `need` is given."""
    if not model:
        raise UserError("Choose a model first.")
    if need is not None and need <= 0:
        raise UserError("The task size must be a positive number of tokens.")
    if overhead < 0 or not math.isfinite(overhead):
        raise UserError("Runtime overhead must be zero or more.")
    hw = _hardware()
    try:
        info, source = get_model_info(model)
    except (RegistryError, ValueError, OSError, KeyError) as error:
        raise UserError(f"Could not read {model}: {error}")
    try:
        layout = _layout(info)
    except (KeyError, TypeError, ValueError) as error:
        raise UserError(f"Could not read the layer layout of {model}: {error}")

    weights_gb = info.weights_bytes / GB
    if info.runner == "mlx":
        return _plan_mlx(model, source, info, layout, hw, weights_gb, overhead, need)
    # The vision projector is loaded onto the GPU together with the model, so it is counted as
    # part of the model in every memory figure below.
    projector_gb = (info.projector_bytes or 0) / GB
    model_gb = weights_gb + projector_gb
    kv_budget = (hw.gpu_limit_gb - model_gb - overhead) * HEADROOM * GB
    # Ollama's KV cache types (q8_0 / q4_0) apply to the llama.cpp engine only. For MLX models we
    # show f16 alone: measured on 2026-12-09, OLLAMA_KV_CACHE_TYPE=q8_0 / q4_0 left the memory of
    # qwen3.5:9b (MLX) unchanged (7.778 GiB at 16K input with f16, q8_0 and q4_0).
    kv_names = [name for name, _ in KV_TYPES] if info.runner == "llamacpp" else ["f16"]
    bpe = dict(KV_TYPES)
    capacity = {k: round_down(max_tokens(layout, kv_budget, bpe[k])) if kv_budget > 0 else 0 for k in kv_names}

    table = []
    for tokens in TABLE_LENGTHS:
        cells = {}
        for k in kv_names:
            kv_gb = kv_bytes(layout, tokens, bpe[k]) / GB
            cells[k] = {"kv_gb": round(kv_gb, 2), "total_gb": round(model_gb + overhead + kv_gb, 2),
                        "fits": kv_budget > 0 and tokens <= capacity[k]}
        table.append({"tokens": tokens, "label": fmt_k(tokens),
                      "beyond_native": bool(layout.native and tokens > layout.native), "cells": cells})

    notes = []
    if kv_budget <= 0:
        notes.append("The model itself does not fit in the GPU memory budget, so no context length fits. "
                     "Pick a smaller or more compressed model (llmfit can help).")
    if layout.native and layout.native < TABLE_LENGTHS[-1]:
        notes.append(f"This model supports up to {layout.native:,} tokens. Longer rows are shown for memory "
                     "only; the model cannot use that much input.")
    if info.runner == "mlx":
        notes.append("Ollama's KV cache setting has no effect on MLX models (measured): with "
                     "OLLAMA_KV_CACHE_TYPE set to q8_0 or q4_0, qwen3.5:9b (MLX) used exactly the same memory "
                     "as with the default 16-bit cache, so only 16-bit is shown.")
    else:
        notes.append("q8_0 and q4_0 store the KV cache in less memory, but Ollama only uses them when "
                     "started with OLLAMA_FLASH_ATTENTION=1 and OLLAMA_KV_CACHE_TYPE. They may lower "
                     "answer quality on long inputs. Their memory figures follow llama.cpp's storage format "
                     "(1.0625 and 0.5625 bytes per value instead of 2) but have not been checked by measurement yet.")
    if projector_gb:
        notes.append(f"The vision part of this model ({projector_gb:.2f} GiB) is included in the model size: "
                     "Ollama loads it onto the GPU together with the model.")

    recommendation = None
    if need is not None:
        num_ctx = round_up(need)
        if layout.native and num_ctx > layout.native:
            recommendation = {"need": need, "fits": False,
                              "message": f"The task needs about {fmt_k(num_ctx)} tokens, but this model "
                                         f"supports at most {layout.native:,}. Shorten the input "
                                         "(split it, summarise it, or retrieve only the relevant parts)."}
        else:
            kv = next((k for k in kv_names if capacity[k] >= num_ctx), None)
            if kv is None:
                recommendation = {"need": need, "fits": False,
                                  "message": f"The task needs about {fmt_k(num_ctx)} tokens, more than this Mac "
                                             f"can hold for this model (at most {max(capacity.values()):,} "
                                             "tokens). Shorten the input or use a smaller model."}
            else:
                kv_gb = kv_bytes(layout, num_ctx, bpe[kv]) / GB
                if info.runner == "mlx":
                    message = (f"Set num_ctx to {num_ctx:,}: enough for {need:,} tokens. With MLX, memory is not "
                               f"reserved up front: it grows only as the conversation grows, and reaches the "
                               f"memory shown here when a request actually holds {num_ctx:,} tokens.")
                elif kv == "f16":
                    message = (f"Set num_ctx to {num_ctx:,}: enough for {need:,} tokens, and no bigger. llama.cpp "
                               "reserves the whole window when the model loads, so every extra token of num_ctx "
                               "costs memory even if you never use it.")
                else:
                    message = (f"Set num_ctx to {num_ctx:,} with a {kv} KV cache (the {kv} memory figures follow "
                               "llama.cpp's storage format but have not been checked by measurement yet): with "
                               "the default f16 cache it "
                               "would not fit.")
                recommendation = {
                    "need": need, "fits": True, "num_ctx": num_ctx, "kv_type": kv,
                    "kv_gb": round(kv_gb, 2), "total_gb": round(model_gb + overhead + kv_gb, 2),
                    "message": message,
                    "steps": _apply_steps(model, num_ctx, kv, info.runner),
                }

    entry = catalog.by_ollama(model)
    return _clean({
        "model": model, "source": source, "runner": info.runner,
        "llmfit_name": entry["name"] if entry else None,
        "hf_name": entry.get("hf_name") if entry else None,
        "weights_gb": round(weights_gb, 2), "projector_gb": round(projector_gb, 2), "overhead_gb": overhead,
        "native_ctx": layout.native,
        "memory_predicted": True,
        "layout": {"lines": describe_layout(layout, bpe["f16"], "16-bit" if info.runner == "mlx" else "f16"),
                   "full_layers": layout.n_full, "window_layers": layout.n_swa,
                   "fixed_layers": layout.n_fixed, "window": layout.window,
                   "kib_per_token": {k: round(bpe[k] * layout.full / 1024, 1) for k in kv_names}},
        "gpu": {"limit_gb": round(hw.gpu_limit_gb, 1), "source": _gpu_source(hw),
                "kv_budget_gb": round(max(0.0, kv_budget / GB), 2)},
        "kv_types": kv_names, "capacity": capacity, "table": table,
        "notes": notes, "recommendation": recommendation,
    })


MLX_NOT_PREDICTED = ("MLX memory cannot be predicted yet. In our measurements (gemma4:12b, qwen3.5:4b, qwen3.5:9b) "
                     "it followed the formula up to about 8K tokens of input. Above 8K it no longer did: qwen3.5 grew 1.2 to 1.3 times faster than the formula, and gemma4:12b jumped in steps of 0.3125 GiB (320 MiB): repeats at the same length sometimes landed on different steps, e.g. 7.90 vs 8.22 GiB at about 9,760 tokens; between the steps it grew about as the formula says. We have not pinned down why, so we show no predicted "
                     "figures rather than wrong ones. Where we measured a model ourselves, the measurements are shown "
                     "below. Run the speed test below to see the real memory use on your Mac.")


MLX_NUM_CTX = ("Ollama's MLX engine ignores num_ctx (measured): sent a ~4,000-token input with num_ctx 2048, "
               "gemma4:12b, qwen3.5:4b and qwen3.5:9b read the whole input (3,844 to 3,898 tokens). num_ctx neither "
               "cuts the input nor changes the memory, so the only way to limit memory is to keep the input short.")


def _measured_top(ctx: dict) -> Optional[dict]:
    """The longest input we measured for an MLX model (from models.json ctx.mlx_measured), or None."""
    rows = ((ctx or {}).get("mlx_measured") or {}).get("rows") or []
    if not rows:
        return None
    top = max(rows, key=lambda r: r["input_tokens"])
    return {"input_tokens": top["input_tokens"], "max_gb": top["max_gb"], "max_gib": top["max_gib"],
            "device": ctx["mlx_measured"].get("device")}


def _plan_mlx(model, source, info, layout, hw, weights_gb, overhead, need) -> dict:
    """An MLX model: exact model size, no memory prediction, and no num_ctx advice (MLX ignores num_ctx)."""
    notes = [MLX_NOT_PREDICTED, MLX_NUM_CTX,
             "Ollama's KV cache setting has no effect on MLX models (measured): with OLLAMA_KV_CACHE_TYPE set to "
             "q8_0 or q4_0, qwen3.5:9b (MLX) used exactly the same memory as with the default 16-bit cache."]
    recommendation = None
    if need is not None:
        num_ctx = round_up(need)
        if layout.native and num_ctx > layout.native:
            recommendation = {"need": need, "fits": False,
                              "message": f"The task needs about {fmt_k(num_ctx)} tokens, but this model supports at "
                                         f"most {layout.native:,}. Shorten the input (split it, summarise it, or "
                                         "retrieve only the relevant parts)."}
        else:
            recommendation = {
                "need": need, "fits": True, "mlx": True, "num_ctx": None,
                "message": (f"Ollama's MLX engine ignores num_ctx (measured), so a {need:,}-token "
                            "input is read whole whatever num_ctx is. Memory grows with the tokens actually in the "
                            "conversation and cannot be predicted yet: run the speed test below at your input length "
                            "to see the real memory and waiting time."),
            }
    entry = catalog.by_ollama(model)
    return _clean({
        "model": model, "source": source, "runner": info.runner,
        "llmfit_name": entry["name"] if entry else None,
        "hf_name": entry.get("hf_name") if entry else None,
        "weights_gb": round(weights_gb, 2), "overhead_gb": overhead,
        "native_ctx": layout.native,
        "memory_predicted": False,
        "mlx_measured": ((entry or {}).get("ctx") or {}).get("mlx_measured"),
        "layout": {"lines": [], "full_layers": layout.n_full, "window_layers": layout.n_swa,
                   "fixed_layers": layout.n_fixed, "window": layout.window, "kib_per_token": {}},
        "gpu": {"limit_gb": round(hw.gpu_limit_gb, 1), "source": _gpu_source(hw), "kv_budget_gb": None},
        "kv_types": ["f16"], "capacity": {}, "table": [],
        "notes": notes, "recommendation": recommendation,
    })


# ---------------- speed test ----------------
def _secs(x: float) -> str:
    return f"{x:.1f}s" if x < 10 else f"{x:.0f}s"


def _summary(rows: list) -> list:
    """Plain-language findings, same as the WHAT THIS MEANS block of bench_ctx.py."""
    lines = []
    first, last = rows[0], rows[-1]
    if len(rows) > 1 and first["tokens"] > 0 and first["ttft"] and first["ttft"] > 0:
        lines.append(f"Input {last['tokens'] / first['tokens']:.1f}x longer ({fmt_k(first['tokens'])} -> "
                     f"{fmt_k(last['tokens'])}) made the wait {last['ttft'] / first['ttft']:.1f}x longer "
                     f"({_secs(first['ttft'])} -> {_secs(last['ttft'])}).")
        if first["decode"] and last["decode"]:
            drop = 100 * (1 - last["decode"] / first["decode"])
            if drop >= 5:
                lines.append(f"Writing speed fell {drop:.0f}% ({first['decode']:.1f} -> {last['decode']:.1f} tok/s) "
                             "as the input grew.")
            else:
                lines.append(f"Writing speed stayed about the same ({first['decode']:.1f} -> "
                             f"{last['decode']:.1f} tok/s).")
    if last["ttft"] is not None:
        lines.append(f"At {fmt_k(last['tokens'])} input you wait about {_secs(last['ttft'])} before the first word appears.")
    partial = [r for r in rows if r["gpu"] is not None and r["gpu"] < 99.5]
    if partial:
        lines.append(f"Warning: from {fmt_k(partial[0]['tokens'])} only {partial[0]['gpu']:.0f}% of the model is on "
                     "the GPU; the rest runs on the CPU and is much slower.")
    elif all(r["gpu"] is not None for r in rows):
        lines.append("The model stayed fully on the GPU at every length.")
    lines.append("Keep the input as short as the task allows: every extra token costs waiting time.")
    return lines


ANSWER_ROOM = 1024     # tokens kept for the answer when suggesting num_ctx from a wait limit


def wait_advice(rows: list, budget: Optional[float], limit: Optional[int],
                limit_is_memory: bool = True, mlx: bool = False) -> Optional[dict]:
    """Advice for a user who said how long they accept to wait for the first token.

    Uses only the measured rows: inside the tested range it interpolates linearly between the
    two lengths around the limit; below the shortest length it extends the line through the two
    shortest lengths (waiting time = fixed part + time per token), because simply scaling the
    shortest row down ignores the fixed part and overestimates the input that fits; the smaller of
    the two is used, and it is labelled as a rough estimate. Above the longest it does not extrapolate.
    """
    if not budget or budget <= 0:
        return None
    pts = [(r["tokens"], r["ttft"], r["label"]) for r in rows if r.get("ttft") is not None and r["tokens"] > 0]
    if not pts:
        return None
    over = next((i for i, (_, s, _) in enumerate(pts) if s > budget), None)
    lines = []
    if over is None:
        t, s, label = pts[-1]
        kind, max_input = "all", t
        lines.append(f"Every tested length starts answering within {budget:g}s; the longest, {label}, "
                     f"took {s:.1f}s. Test longer lengths to see how far you can go.")
    elif over == 0:
        t, s, label = pts[0]
        estimate = t * budget / s                    # proportional: ignores the fixed part, so too high
        if len(pts) >= 2 and pts[1][0] > t and pts[1][1] > s:
            per_token = (pts[1][1] - s) / (pts[1][0] - t)
            fixed = s - per_token * t                # waiting time that does not depend on the input
            estimate = min(estimate, (budget - fixed) / per_token)
        kind, max_input = "below", int(max(0, estimate))
        if max_input < 256:
            kind = "none"
            lines.append(f"Even the shortest tested input ({label}) took {s:.1f}s, and the results suggest that "
                         f"even a very short input may take longer than {budget:g}s with this model. "
                         "Try a smaller model, or accept a longer wait.")
        else:
            lines.append(f"Even the shortest tested input ({label}) took {s:.1f}s. To wait at most {budget:g}s, "
                         f"keep the input under roughly {max_input // 256 * 256:,} tokens (a rough estimate, "
                         "below the tested range).")
    else:
        (t0, s0, l0), (t1, s1, l1) = pts[over - 1], pts[over]
        max_input = int(t0 + (budget - s0) * (t1 - t0) / (s1 - s0)) if s1 > s0 else t0
        kind = "between"
        lines.append(f"Inputs up to about {max(256, max_input // 256 * 256):,} tokens should start answering within "
                     f"{budget:g}s (estimated between the {l0} result, {s0:.1f}s, and the {l1} result, {s1:.1f}s).")
    if kind == "none":              # no input length fits the limit: suggest no setting
        return _clean({"budget": budget, "kind": kind, "max_input": 0, "num_ctx": None, "capped": False,
                       "mlx": mlx, "none": True,
                       "within": {r["label"]: (r.get("ttft") is not None and r["ttft"] <= budget) for r in rows},
                       "lines": lines})
    max_input = max(256, max_input // 256 * 256)
    if mlx:                         # Ollama's MLX engine ignores num_ctx: only the input length matters
        lines.append("Ollama's MLX engine ignores num_ctx, so there is no num_ctx to set: keep the input "
                     f"{'within the tested lengths' if kind == 'all' else f'under about {max_input:,} tokens'} instead.")
        if kind != "all":
            lines.append("If your task needs a longer input than this, shorten it (summarise, split it, or retrieve "
                         "only the relevant parts) or accept a longer wait.")
        return _clean({"budget": budget, "kind": kind, "max_input": max_input, "num_ctx": None, "capped": False,
                       "mlx": True,
                       "within": {r["label"]: (r.get("ttft") is not None and r["ttft"] <= budget) for r in rows},
                       "lines": lines})
    num_ctx = round_up(max_input + ANSWER_ROOM)
    capped = bool(limit and num_ctx >= limit)
    if capped:
        num_ctx = round_down(limit)
        what = "the most this Mac's memory holds for this model" if limit_is_memory else "the most this model supports"
        lines.append(f"Suggested num_ctx: {num_ctx:,}, {what} "
                     f"(including room for an answer of about {ANSWER_ROOM:,} tokens).")
    else:
        lines.append(f"Suggested num_ctx: {'at least ' if kind == 'all' else ''}{num_ctx:,} (that input plus room for "
                     f"an answer of about {ANSWER_ROOM:,} tokens).")
    if kind != "all":
        lines.append("If your task needs a longer input than this, shorten it (summarise, split it, or retrieve only "
                     "the relevant parts) or accept a longer wait.")
    return _clean({"budget": budget, "kind": kind, "max_input": max_input, "num_ctx": num_ctx, "capped": capped,
                   "within": {r["label"]: (r.get("ttft") is not None and r["ttft"] <= budget) for r in rows},
                   "lines": lines})


def bench_events(model: str, levels=None, runs: int = 1, kv_cache: str = "f16",
                 output_tokens: int = 128, overhead: float = 0.5, seed: Optional[int] = None,
                 max_wait: Optional[float] = None):
    """Run the speed test and yield progress events (dicts) for the page to show live."""
    levels = sorted(set(levels or DEFAULT_LEVELS))
    if kv_cache not in dict(KV_TYPES):
        yield {"type": "error", "message": f"Unknown KV cache type {kv_cache}."}
        return
    if max_wait is not None and (not math.isfinite(max_wait) or max_wait <= 0):
        yield {"type": "error", "message": "The longest acceptable wait must be a positive number of seconds."}
        return
    if not 1 <= runs <= 5 or not 16 <= output_tokens <= 1024 or any(lv < 256 or lv > 1_048_576 for lv in levels):
        yield {"type": "error", "message": "Runs must be 1-5, output 16-1024 tokens, lengths 256 to 1M tokens."}
        return
    if not _bench_lock.acquire(blocking=False):
        yield {"type": "error", "message": "A speed test is already running. Wait for it to finish."}
        return
    try:
        yield {"type": "status", "message": "Checking Ollama..."}
        try:
            bench_ctx.check_server(model)
        except SystemExit as error:
            yield {"type": "error", "message": str(error)}
            return
        try:
            hw = _hardware()
        except UserError as error:
            yield {"type": "error", "message": str(error)}
            return

        caps, layout, weights_gb, shown = bench_ctx.memory_capacity(model, overhead, hw, None)
        try:
            is_mlx = get_model_info(model)[0].runner == "mlx"
        except (RegistryError, ValueError, OSError, KeyError):
            is_mlx = False
        if is_mlx:                                # MLX memory cannot be predicted yet: test every length
            caps = {}
        capacity = caps.get(kv_cache)
        native = layout.native if layout else None
        margin = output_tokens + 512
        limit = min(x for x in (capacity, native) if x) if (capacity or native) else None
        skipped = [lv for lv in levels if limit and round_up(lv + margin) > limit]
        testing = [lv for lv in levels if lv not in skipped]

        suggestion = None
        if skipped and capacity is not None:
            names = [n for n, _ in KV_TYPES]
            need = round_up(max(skipped) + margin)
            fits = next((n for n in names[names.index(kv_cache) + 1:] if caps[n] >= need), None)
            if fits:
                suggestion = {"kv_type": fits, "capacity": caps[fits],
                              "command": f"OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE={fits} ollama serve"}
        yield _clean({
            "type": "fit", "kv_cache": kv_cache, "capacity": capacity, "limit": limit,
            "layout": describe_layout(layout, dict(KV_TYPES)[kv_cache], kv_cache) if layout and not is_mlx else [],
            "mlx": is_mlx,
            "gpu_limit_gb": round(hw.gpu_limit_gb, 1), "gpu_source": _gpu_source(hw),
            "weights_gb": round(weights_gb, 2) if weights_gb else None,
            "testing": [fmt_k(x) for x in testing],
            "skipped": [{"label": fmt_k(lv), "needs": fmt_k(round_up(lv + margin))} for lv in skipped],
            "suggestion": suggestion,
        })
        if not testing:
            yield {"type": "error", "message": f"No length fits the estimated limit of {limit:,} tokens."}
            return

        num_ctx = round_up(max(testing) + margin)
        rng = random.Random(seed)
        yield {"type": "status", "message": f"Loading {model} and calibrating (num_ctx {num_ctx:,})..."}
        try:
            a, b = bench_ctx.calibrate(model, num_ctx, rng, None)
        except Exception as error:                                # Ollama errors come as many types
            yield {"type": "error", "message": f"Ollama could not run {model}: {error}"}
            return

        rows = []
        for level in testing:
            results = []
            for i in range(runs):
                yield {"type": "progress", "level": fmt_k(level), "run": i + 1, "runs": runs,
                       "done": len(rows), "total": len(testing)}
                try:
                    results.append(bench_ctx.generate(model, bench_ctx.make_prompt(bench_ctx.words_for(level, a, b), rng),
                                                      num_ctx, output_tokens, None))
                except Exception as error:
                    yield {"type": "error", "message": f"The {fmt_k(level)} run failed: {error}"}
                    return
            gpu, size_gib, _ = bench_ctx.gpu_share(model)
            med = lambda key: statistics.median(r[key] for r in results)
            row = _clean({"tokens": int(med("prompt_tokens")), "label": fmt_k(int(med("prompt_tokens"))),
                          "ttft": med("ttft"), "prefill": med("prefill"), "decode": med("decode"),
                          "gpu": gpu, "memory_gb": size_gib})
            rows.append(row)
            base = rows[0]["ttft"]
            row["times"] = round(row["ttft"] / base, 1) if base and row["ttft"] is not None else None
            yield {"type": "row", "row": row}

        yield _clean({"type": "done", "model": model, "chip": hw.chip, "memory_gb": round(hw.ram_total_gb),
                      "num_ctx": num_ctx, "runs": runs, "rows": rows, "summary": _summary(rows),
                      "wait_advice": wait_advice(rows, max_wait, limit, mlx=is_mlx,
                                                limit_is_memory=capacity is not None and not (native and native < capacity))})
    finally:
        _bench_lock.release()
