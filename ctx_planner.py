"""Memory formulas of Local Model Config Helper (Python reference).

The website computes the same things in docs/calc.js; the Python version of the website's logic is
fit_list (page 2) and plan (page 3) at the end of this file, and tools/check_calc.py checks that both
give exactly the same results. The layout readers (layout_from_gguf / layout_from_config) are used by the scripts in
experiments/models_json_build/ to fill the KV layouts in data/models.json.

KV cache method (same as contextwindowvramcalculator.com): each kind of layer is counted separately.
  full-attention layers  : grow with every token               -> T
  sliding-window layers  : grow until the window W, then stop  -> min(T, W)
  linear/recurrent layers: keep a fixed-size state             -> 0 per token
  KV(T) = bytes_per_value * (FULL * T + SWA * min(T, W))
FULL / SWA = KV heads x (key length + value length), summed over those layers.
"""

from dataclasses import dataclass
from typing import Optional

GB = 1024 ** 3


def round_down(n: int, step: int = 1024) -> int:
    return (n // step) * step


def round_up(n: int, step: int = 1024) -> int:
    return -(-n // step) * step


# ---------------- per-layer KV layout ----------------
@dataclass
class KVLayout:
    full: int            # KV values per token, summed over full-attention layers
    swa: int             # KV values per token, summed over sliding-window layers
    window: int          # sliding window in tokens (0 = none)
    n_full: int
    n_swa: int
    n_fixed: int         # linear / recurrent layers (fixed-size state)
    native: int
    note: str = ""       # why the layout is conservative, if it is


def _per_layer(value, n: int) -> list:
    if isinstance(value, list):
        return [int(x) for x in value][:n] + [int(value[-1])] * max(0, n - len(value))
    return [int(value)] * n


def _build(kinds, kv_heads, dims, window, native, note) -> KVLayout:
    full = sum(h * d for k, h, d in zip(kinds, kv_heads, dims) if k == "full")
    swa = sum(h * d for k, h, d in zip(kinds, kv_heads, dims) if k == "swa")
    return KVLayout(full, swa, window if swa else 0, kinds.count("full"), kinds.count("swa"),
                    kinds.count("fixed"), native, note)


def layout_from_gguf(meta: dict) -> KVLayout:
    """Read the layer layout from GGUF metadata (llama.cpp models)."""
    arch = meta["general.architecture"]
    get = lambda key, default=None: meta.get(f"{arch}.{key}", default)
    n = int(get("block_count"))
    heads = get("attention.head_count")
    n_heads = max(_per_layer(heads, n))
    kv_heads = _per_layer(get("attention.head_count_kv", heads), n)
    key_len = int(get("attention.key_length", int(get("embedding_length")) // n_heads))
    val_len = int(get("attention.value_length", key_len))
    window = int(get("attention.sliding_window", 0) or 0)
    pattern = get("attention.sliding_window_pattern")
    interval = int(get("full_attention_interval", 0) or 0)

    kinds = []
    for i in range(n):
        if kv_heads[i] == 0 or (interval and (i + 1) % interval != 0):
            kinds.append("fixed")
        elif window and isinstance(pattern, list) and i < len(pattern) and bool(pattern[i]):
            kinds.append("swa")
        else:
            kinds.append("full")
    note = ""
    if window and not isinstance(pattern, list):
        note = (f"The model has a {window:,}-token sliding window, but its file does not say which layers"
                " use it, so every layer is counted as full attention (this overestimates memory).")
    return _build(kinds, kv_heads, [key_len + val_len] * n, window, int(get("context_length", 0) or 0), note)


def layout_from_config(config: dict) -> KVLayout:
    """Read the layer layout from a Hugging Face / MLX config.json."""
    c = config.get("text_config", config)
    n = int(c["num_hidden_layers"])
    heads = int(c["num_attention_heads"])
    kv = int(c.get("num_key_value_heads") or heads)
    head_dim = int(c.get("head_dim") or int(c["hidden_size"]) // heads)
    g_kv = int(c.get("num_global_key_value_heads") or kv)          # some models use other sizes
    g_dim = int(c.get("global_head_dim") or head_dim)              # on their full-attention layers
    window = int(c.get("sliding_window") or 0)
    types = c.get("layer_types")
    interval = int(c.get("full_attention_interval") or 0)
    every = c.get("sliding_window_pattern")

    kinds = []
    for i in range(n):
        t = str(types[i]).lower() if isinstance(types, list) and i < len(types) else ""
        if t:
            kinds.append("fixed" if any(w in t for w in ("linear", "mamba", "recurrent", "ssm", "conv"))
                         else "swa" if ("sliding" in t or "local" in t) and window else "full")
        elif interval:
            kinds.append("full" if (i + 1) % interval == 0 else "fixed")
        elif window and isinstance(every, int) and every > 1:
            kinds.append("full" if (i + 1) % every == 0 else "swa")
        else:
            kinds.append("full")
    note = ""
    if window and "swa" not in kinds and not types and not every:
        note = (f"The model has a {window:,}-token sliding window, but its config does not say which layers"
                " use it, so every layer is counted as full attention (this overestimates memory).")
    kv_heads = [g_kv if k == "full" else kv for k in kinds]
    dims = [2 * (g_dim if k == "full" else head_dim) for k in kinds]
    native = int(c.get("max_position_embeddings") or config.get("max_position_embeddings") or 0)
    return _build(kinds, kv_heads, dims, window, native, note)


def kv_bytes(layout: KVLayout, tokens: int, bpe: float) -> float:
    """KV cache bytes for `tokens` tokens."""
    return bpe * (layout.full * tokens + layout.swa * min(tokens, layout.window))


def max_tokens(layout: KVLayout, budget_bytes: float, bpe: float, cap: Optional[int] = None) -> int:
    """Largest context whose KV cache fits in budget_bytes (solves kv_bytes for T), capped."""
    cap = cap or layout.native or 10 ** 9
    if budget_bytes <= 0:
        return 0
    if layout.swa and layout.window:
        at_window = kv_bytes(layout, layout.window, bpe)
        if budget_bytes <= at_window:
            tokens = budget_bytes / (bpe * (layout.full + layout.swa))
        elif layout.full:
            tokens = layout.window + (budget_bytes - at_window) / (bpe * layout.full)
        else:
            tokens = cap
    elif layout.full:
        tokens = budget_bytes / (bpe * layout.full)
    else:
        tokens = cap                                  # nothing grows with the input
    return int(min(tokens, cap))


def describe_layout(layout: KVLayout, bpe: float, kv_name: str = "f16") -> list:
    """Plain-language lines about which layers grow with the input."""
    total = layout.n_full + layout.n_swa + layout.n_fixed
    if layout.n_swa or layout.n_fixed:
        parts = [f"{layout.n_full} of {total} layers keep notes for every input token"]
        if layout.n_swa:
            parts.append(f"{layout.n_swa} keep notes only for the last {layout.window:,} tokens")
        if layout.n_fixed:
            parts.append(f"{layout.n_fixed} keep a fixed-size state that does not grow")
        lines = ["; ".join(parts) + "."]
    else:
        lines = [f"All {total} layers keep notes for every input token."]
    lines.append(f"Each extra token costs about {bpe * layout.full / 1024:,.0f} KiB ({kv_name} KV cache)"
                 " once the input is long.")
    if layout.note:
        lines.append(layout.note)
    return lines


# KV cache formats and estimated bytes per element.
# Lower precision allows a longer context within the same budget and may affect quality.
KV_TYPES = [("f16", 2.0), ("q8_0", 1.0625), ("q4_0", 0.5625)]


# ---------------- the website's logic (Python reference for docs/calc.js) ----------------
# Fed from data/models.json and a Mac configuration's GPU-usable memory (GiB).
# tools/check_calc.py checks that docs/calc.js gives exactly the same results.
HEADROOM, OVERHEAD, MIN_USEFUL_CTX = 0.9, 0.5, 4096
TABLE_LENGTHS = [4096, 8192, 16384, 32768, 65536, 131072]


def fmt_k(tokens):
    return f"{tokens / 1024:.1f}K".replace(".0K", "K")


def layout_from_entry(m):
    """The KV layout of one model entry of data/models.json, or None."""
    c = m.get("ctx") or {}
    kv = c.get("kv_layout")
    if not kv:
        return None
    return KVLayout(full=kv["full"], swa=kv["swa"], window=kv["window"], n_full=kv["n_full"], n_swa=kv["n_swa"],
                    n_fixed=kv["n_fixed"], native=c.get("native_context") or kv.get("native") or 0,
                    note=kv.get("note") or "")


def fit_list(models, usable, scores):
    """Page 2: (Ollama name, longest context on the GPU) of the models that fit, in the website's order."""
    bpe = dict(KV_TYPES)["f16"]
    fits = []
    for m in models:
        c = m.get("ctx") or {}
        layout = layout_from_entry(m)
        if layout is None or c.get("weights_gib") is None:
            continue
        model_gb = c["weights_gib"] + (c.get("projector_gib") or 0.0)
        native = c.get("native_context") or layout.native or None
        if (c.get("runner") or "llamacpp") == "mlx":
            if usable - model_gb - OVERHEAD <= 0:
                continue
            max_ctx = None
        else:
            budget = (usable - model_gb - OVERHEAD) * HEADROOM * GB
            max_ctx = round_down(max_tokens(layout, budget, bpe, native)) if budget > 0 else 0
            if max_ctx < MIN_USEFUL_CTX:
                continue
        score = (scores.get(m["ollama_name"]) or {}).get("score")
        fits.append({"name": m["ollama_name"], "max_ctx": max_ctx, "score": score, "download_gb": m.get("download_gb")})
    fits.sort(key=lambda x: (x["score"] is None, -(x["score"] or 0), -(x["download_gb"] or 0)))
    return [(f["name"], f["max_ctx"]) for f in fits]


def plan(m, usable, need):
    """Page 3: capacity per KV cache type, the memory table and the num_ctx recommendation."""
    c = m["ctx"]
    layout = layout_from_entry(m)
    if (c.get("runner") or "llamacpp") == "mlx":
        if need is None:
            return {"mlx": True}
        num_ctx = round_up(need)
        if layout.native and num_ctx > layout.native:
            return {"mlx": True, "fits": False, "message": f"The task needs about {fmt_k(num_ctx)} tokens, but this "
                    f"model supports at most {layout.native:,}. Shorten the input (split it, summarise it, or "
                    "retrieve only the relevant parts)."}
        return {"mlx": True, "fits": True,
                "message": f"Ollama's MLX engine takes your whole {need:,}-token request (input + output). There is nothing to set."}
    model_gb = c["weights_gib"] + (c.get("projector_gib") or 0.0)
    kv_budget = (usable - model_gb - OVERHEAD) * HEADROOM * GB
    bpe = dict(KV_TYPES)
    names = [k for k, _ in KV_TYPES]
    capacity = {k: round_down(max_tokens(layout, kv_budget, bpe[k])) if kv_budget > 0 else 0 for k in names}
    table = []
    for t in TABLE_LENGTHS:
        for k in names:
            kv_gb = kv_bytes(layout, t, bpe[k]) / GB
            table.append((t, k, kv_gb, model_gb + OVERHEAD + kv_gb, kv_budget > 0 and t <= capacity[k],
                          bool(layout.native and t > layout.native)))
    out = {"capacity": capacity, "table": table, "lines": describe_layout(layout, bpe["f16"], "f16")}
    if need is not None:
        num_ctx = round_up(need)
        if layout.native and num_ctx > layout.native:
            out["rec"] = (False, None, None)
        else:
            kv = next((k for k in names if capacity[k] >= num_ctx), None)
            out["rec"] = (False, None, None) if kv is None else \
                (True, num_ctx, kv, model_gb + OVERHEAD + kv_bytes(layout, num_ctx, bpe[kv]) / GB)
    return out
