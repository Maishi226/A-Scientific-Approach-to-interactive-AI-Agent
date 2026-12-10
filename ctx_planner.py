"""Choose a llama.cpp context window or an MLX KV cache limit from a memory budget.

KV cache method (same as contextwindowvramcalculator.com): each kind of layer is counted
separately.
  full-attention layers  : grow with every token               -> T
  sliding-window layers  : grow until the window W, then stop  -> min(T, W)
  linear/recurrent layers: keep a fixed-size state             -> 0 per token
  KV(T) = bytes_per_value * (FULL * T + SWA * min(T, W))
FULL / SWA = KV heads x (key length + value length), summed over those layers.
When a ModelSpec has no layout, every layer is treated as full attention (the old formula).

Example usage with hw_fit_mac.py:
    usable = hw.gpu_limit_gb
    plan = plan_ctx(usable, overhead_gb, spec, runner="llamacpp", need_tokens=6000)
"""

from dataclasses import dataclass
from typing import Optional

GB = 1024 ** 3


@dataclass
class ModelSpec:
    weights_gb: float  # Size of the GGUF file or MLX weights, in GiB.
    n_layers: int
    n_kv_heads: int
    head_dim: int
    native_ctx: int  # Maximum context length supported by the model, in tokens.
    layout: Optional["KVLayout"] = None  # Per-layer KV layout; None = every layer is full attention.


@dataclass
class CtxPlan:
    fits: bool
    ctx: int  # llama.cpp context size or MLX KV cache limit, in tokens.
    max_ctx_by_memory: int  # Estimated capacity, capped at the model's native context.
    kv_gb_at_ctx: float  # Reserved KV size for llama.cpp or estimated request KV size for MLX.
    total_gb: float
    kv_type: str
    note: str


def kv_bytes_per_token(s: ModelSpec, bytes_per_elem: float) -> float:
    return 2 * s.n_layers * s.n_kv_heads * s.head_dim * bytes_per_elem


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


def _capacity(spec: ModelSpec, budget_bytes: float, bpe: float) -> int:
    if spec.layout is not None:
        return max_tokens(spec.layout, budget_bytes, bpe, spec.native_ctx)
    return min(max(0, int(budget_bytes / kv_bytes_per_token(spec, bpe))), spec.native_ctx)


def _kv_gb(spec: ModelSpec, tokens: int, bpe: float) -> float:
    if spec.layout is not None:
        return kv_bytes(spec.layout, tokens, bpe) / GB
    return tokens * kv_bytes_per_token(spec, bpe) / GB


# KV cache formats and estimated bytes per element.
# Lower precision allows a longer context within the same budget and may affect quality.
KV_TYPES = [("f16", 2.0), ("q8_0", 1.0625), ("q4_0", 0.5625)]


def plan_ctx(
    usable_gb: float,
    overhead_gb: float,
    spec: ModelSpec,
    runner: str = "llamacpp",
    need_tokens: Optional[int] = None,
    min_ctx: int = 2048,
    headroom: float = 0.9,
    *,
    prompt_tokens: Optional[int] = None,
    output_tokens: int = 0,
    kv_type: Optional[str] = "f16",
) -> CtxPlan:
    """Estimate a context window or KV cache limit for the selected runner.

    usable_gb: GPU memory budget in GiB, typically hw.gpu_limit_gb.
    overhead_gb: Memory reserved for runtime overhead, in GiB.
    need_tokens: Total input and output tokens needed. Use None to maximize context.
    min_ctx: Minimum acceptable context capacity, in tokens.
    headroom: Fraction of remaining memory available to the KV cache.
        The default uses 90% and leaves 10% as a safety margin.
    kv_type: KV cache type for llama.cpp: "f16" (default, what Ollama uses unless started with
        OLLAMA_FLASH_ATTENTION=1 and OLLAMA_KV_CACHE_TYPE), "q8_0" or "q4_0". None tries f16 first
        and switches to q8_0 / q4_0 when f16 is not enough (the old behaviour).
    fits is False when need_tokens is given and does not fit.
    """
    if runner not in ("llamacpp", "mlx"):
        raise ValueError("Unknown runner")
    if prompt_tokens is not None or output_tokens:
        if runner != "mlx" or prompt_tokens is None or need_tokens is not None:
            raise ValueError("Use prompt_tokens with MLX and omit need_tokens")
        if prompt_tokens <= 0 or output_tokens < 0:
            raise ValueError("Expected a positive prompt length and nonnegative output length")
        need_tokens = prompt_tokens + output_tokens

    if runner == "mlx":
        if need_tokens is not None and need_tokens <= 0:
            raise ValueError("Expected a positive request length")
        base = spec.weights_gb + overhead_gb
        capacity = _capacity(spec, (usable_gb - base) * headroom * GB, 2.0)
        kv = _kv_gb(spec, need_tokens or 0, 2.0)
        fits = capacity >= (need_tokens or 1)
        note = ("Full-history request fits." if fits else "Insufficient full-history capacity.")
        if need_tokens is None and fits:
            note = "Idle estimate before processing a request."
        return CtxPlan(fits, capacity, capacity, kv, base + kv, "f16", note)

    kv_budget_gb = (usable_gb - overhead_gb - spec.weights_gb) * headroom
    if kv_budget_gb <= 0:
        return CtxPlan(
            False, 0, 0, 0, spec.weights_gb + overhead_gb, "-",
            "The weights and runtime overhead leave no room for the KV cache. "
            "Use a smaller model or more heavily quantized weights.",
        )

    # One KV type (f16 by default, as Ollama uses unless told otherwise). With kv_type=None, try
    # f16 first and reduce KV precision if the requested capacity exceeds the budget.
    if kv_type is not None and kv_type not in dict(KV_TYPES):
        raise ValueError(f"Unknown KV cache type {kv_type!r}")
    types = [(kv_type, dict(KV_TYPES)[kv_type])] if kv_type else KV_TYPES
    target = need_tokens or spec.native_ctx
    chosen = None
    for name, bpe in types:
        max_ctx = _capacity(spec, kv_budget_gb * GB, bpe)
        chosen = (name, bpe, max_ctx)
        if max_ctx >= max(target, min_ctx):
            break

    name, bpe, max_ctx = chosen
    max_ctx = round_down(max_ctx)

    if max_ctx < min_ctx:
        return CtxPlan(
            False, 0, max_ctx, 0, spec.weights_gb + overhead_gb, name,
            f"Even with a {name} KV cache, the estimated capacity is "
            f"{max_ctx} tokens, below the minimum of {min_ctx}.",
        )

    # llama.cpp allocates KV cache for the configured context at startup.
    ctx = min(round_up(need_tokens), max_ctx) if need_tokens else max_ctx
    note = "Startup memory estimate includes weights, KV cache, and runtime overhead."
    fits = True
    if need_tokens and round_up(need_tokens) > max_ctx:
        fits = False                    # the task does not fit: never report it as fitting
        note += f" The task needs {need_tokens} tokens, but the limit is {max_ctx} with a {name} KV cache."
    kv_gb = _kv_gb(spec, ctx, bpe)

    return CtxPlan(
        fits, ctx, max_ctx, kv_gb,
        spec.weights_gb + kv_gb + overhead_gb, name, note,
    )


def launch_hint(plan: CtxPlan, runner: str) -> str:
    if not plan.fits:
        return ""

    kv = plan.kv_type
    if runner == "llamacpp":
        command = f"llama-server -c {plan.ctx}"
        if kv != "f16":
            command += f" -fa on --cache-type-k {kv} --cache-type-v {kv}"

        command += f"\n# Ollama: num_ctx={plan.ctx}"
        if kv != "f16":
            command += f" (also set OLLAMA_FLASH_ATTENTION=1 and OLLAMA_KV_CACHE_TYPE={kv})"
        return command

    command = f"mlx_lm.server --max-kv-size {plan.ctx}"
    if kv != "f16":
        command += " --kv-bits 8" if kv == "q8_0" else " --kv-bits 4"
    return command


if __name__ == "__main__":
    # Example: an 8B model on a 16 GiB M4 Mac, whose GPU limit read from macOS (Metal) is 11.84 GiB.
    llama8b = ModelSpec(
        weights_gb=4.9,
        n_layers=32,
        n_kv_heads=8,
        head_dim=128,
        native_ctx=131072,
    )

    for runner in ("llamacpp", "mlx"):
        for need in (6000, None):
            p = plan_ctx(11.84, 1.0, llama8b, runner, need)
            print(
                f"[{runner}] requested={need}, context={p.ctx} tokens "
                f"(capacity: {p.max_ctx_by_memory} tokens), "
                f"KV cache={p.kv_gb_at_ctx:.2f} GiB, "
                f"total={p.total_gb:.1f} GiB, KV format={p.kv_type}\n"
                f"    {p.note}"
            )
            print("   ", launch_hint(p, runner).replace("\n", "\n    "))

    # Example: the model weights exceed the available memory.
    print(plan_ctx(11.84, 1.0, ModelSpec(19.2, 64, 8, 128, 131072)).note)