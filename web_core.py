"""Logic behind the ctx_tool website. No web framework in here: app.py only exposes these
functions over HTTP, so everything can be tested without a server.

Everything is reused from the existing ctx_tool modules:
  hw_fit_mac.py      chip, memory, GPU memory limit (read from macOS / Metal, as Ollama does)
  ollama_local.py    model details from the files Ollama downloaded (registry as fallback)
  ctx_planner.py     per-layer KV cache formula (full / sliding-window / fixed-state layers)
  probe_manifests.py the list of downloaded models
  catalog.py         our curated model list (data/models.json)
  llmfit_bridge.py   llmfit's ranking of models for this computer
"""
import math
from typing import Optional

import catalog
import llmfit_bridge
import probe_manifests
from ctx_planner import GB, KV_TYPES, describe_layout, kv_bytes, layout_from_config, layout_from_gguf, \
    max_tokens, round_down, round_up
from hw_fit_mac import detect
from ollama_local import get_model_info
from ollama_registry import RegistryError

TABLE_LENGTHS = [4096, 8192, 16384, 32768, 65536, 131072]   # memory table: 4K to 128K
HEADROOM = 0.9                                               # 10% of the KV budget kept spare
LLMFIT_URL = "https://github.com/AlexsJones/llmfit"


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
    """4096 -> "4K", 6144 -> "6K", 1536 -> "1.5K"."""
    return f"{int(tokens) / 1024:.1f}K".replace(".0K", "K")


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


def recommend(overhead: float = 0.5) -> dict:
    """Models from our curated list that fit this Mac's GPU, ranked by llmfit.

    Fit is decided by our own algorithm: exact download size (weights, from the Ollama registry)
    + runtime overhead + our KV estimate must stay within the GPU memory limit read from macOS
    (Metal, the value Ollama uses), for at least MIN_USEFUL_CTX tokens with the default f16 cache.
    llmfit only supplies the order (its score); models it did not score come last, by size.
    """
    hw = _hardware()
    downloaded = {catalog.normalize(n) for n in _downloaded()}
    rank = llmfit_bridge.ranking()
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
    return _clean({
        "models": fits, "fit_total": fit_total, "too_big": too_big, "catalog_size": len(catalog.models()),
        "gpu_limit_gb": round(hw.gpu_limit_gb, 1), "gpu_source": _gpu_source(hw),
        "min_ctx": MIN_USEFUL_CTX,
        "ranker": {"name": "llmfit", "ok": rank.get("ok", False), "installed": rank.get("installed", False),
                   "error": rank.get("error"), "version": rank.get("version"),
                   "scored": scored, "install": llmfit_bridge.INSTALL_HINT, "url": LLMFIT_URL},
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
                     "below.")


MLX_NUM_CTX = ("Why num_ctx is not needed (measured): with num_ctx 2048, gemma4:12b, qwen3.5:4b and qwen3.5:9b "
               "still read a ~4,000-token input whole, and their memory did not change with num_ctx.")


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
                "message": (f"Ollama's MLX engine reads your whole {need:,}-token input. "
                            "There is nothing to set."),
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
