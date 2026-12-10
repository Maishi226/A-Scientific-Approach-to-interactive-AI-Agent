"""Plan an Ollama context window on a Mac.

Model information is read from the model Ollama has already downloaded on this Mac
(ollama_local.py: no internet needed, works for hf.co/... models too). If the model is not
downloaded, it is read from the Ollama registry instead, so planning works before downloading.
The runner is read first (gguf -> llamacpp, safetensors -> mlx), then the parameters
that belong to that runner:

  llamacpp: predict the context window (num_ctx) from the memory budget.
  mlx:      no memory prediction and no num_ctx advice: Ollama's MLX engine ignores num_ctx
            (measured). Measured memory from data/models.json is shown when we have it.

Usage:
    python3 run_plan.py llama3.2:3b              # Find the largest estimated context
    python3 run_plan.py llama3.2:3b --need 6000  # Plan for 6,000 input and output tokens combined
    python3 run_plan.py qwen3.5:9b               # MLX model: no num_ctx; measured memory if any

Requirements:
    hw_fit_mac.py, ctx_planner.py, ollama_registry.py and ollama_local.py in the same directory
    as this script. Ollama itself does not need to be running. Internet is only needed for
    models that are not downloaded yet (hf.co/... models must be downloaded first).
"""

import argparse
import json
import math
from pathlib import Path

from ctx_planner import KV_TYPES, ModelSpec, describe_layout, layout_from_config, layout_from_gguf, plan_ctx
from hw_fit_mac import detect
import ollama_registry
from ollama_registry import RegistryError, fetch_model_info
from ollama_local import get_model_info


GIB = 1024 ** 3
MLX_DEFAULT_WINDOW = 8192   # MLX: only a fallback when the native context cannot be read


def first_int(value) -> int:
    """Use the largest head count when the model reports a value per layer."""
    return int(max(value)) if isinstance(value, list) else int(value)


def build_spec(info: dict, size_bytes: int) -> ModelSpec:
    arch = info["general.architecture"]

    def get(key, default=None):
        return info.get(f"{arch}.{key}", default)

    n_layers = int(get("block_count"))
    n_heads = first_int(get("attention.head_count"))
    n_kv_heads = first_int(get("attention.head_count_kv", n_heads))
    embedding_length = int(get("embedding_length"))
    head_dim = int(get("attention.key_length", embedding_length // n_heads))

    try:                                       # per-layer layout (sliding window, linear layers)
        layout = layout_from_gguf(info)
    except (KeyError, TypeError, ValueError):
        layout = None                          # fall back to: every layer is full attention
    return ModelSpec(
        weights_gb=size_bytes / GIB,
        n_layers=n_layers,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        native_ctx=int(get("context_length")),
        layout=layout,
    )


def mlx_spec(folder: Path) -> ModelSpec:
    config = json.loads((folder / "config.json").read_text())
    index = folder / "model.safetensors.index.json"
    if index.exists():
        names = set(json.loads(index.read_text())["weight_map"].values())
    else:
        names = {"model.safetensors"}
    size = sum((folder / name).stat().st_size for name in names)
    return config_spec(config, size)


def config_spec(config, size):
    config = config.get("text_config", config)
    heads = int(config["num_attention_heads"])
    spec = ModelSpec(size / GIB, int(config["num_hidden_layers"]),
                     int(config.get("num_key_value_heads", heads)),
                     max(int(config.get("head_dim") or int(config["hidden_size"]) // heads),
                         int(config.get("global_head_dim") or 0)),
                     int(config["max_position_embeddings"]))
    if min(size, heads, spec.n_layers, spec.n_kv_heads, spec.head_dim, spec.native_ctx) <= 0:
        raise ValueError("Invalid model dimensions or empty weights")
    try:
        spec.layout = layout_from_config(config)
    except (KeyError, TypeError, ValueError):
        spec.layout = None
    return spec


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Estimate local Ollama or MLX model memory."
    )
    parser.add_argument(
        "model",
        nargs="?",
        help="Ollama model name (read from the Ollama registry) or local MLX model directory",
    )
    parser.add_argument(
        "--need",
        type=int,
        help="Total tokens needed for the input and expected output combined",
    )
    parser.add_argument(
        "--overhead",
        type=float,
        default=0.5,
        help="Memory reserved for runtime overhead in GiB (default: 0.5)",
    )
    parser.add_argument("--runner", choices=("cpp", "llamacpp", "mlx"), help="Optional expected planning branch")
    parser.add_argument("--debug", action="store_true", help="Print what the Ollama registry returned")
    parser.add_argument("--prompt-tokens", type=int)
    parser.add_argument("--output-tokens", type=int)
    args = parser.parse_args()
    ollama_registry.DEBUG = args.debug
    if not math.isfinite(args.overhead) or args.overhead < 0:
        parser.error("Expected nonnegative finite overhead")
    try:
        run(args)
    except (ValueError, KeyError, TypeError, OSError, ZeroDivisionError, RegistryError) as error:
        parser.exit(1, f"Planning failed: {error}\n")


def run(args):
    if args.model and Path(args.model).expanduser().is_dir():
        calculate(args, mlx_spec(Path(args.model).expanduser()), "mlx", "local MLX directory")
        return

    if not args.model:
        print("Usage: python3 run_plan.py <model-name> [--need TOKENS]")
        print("  The model is read from this Mac if downloaded, otherwise from the Ollama registry.")
        print("  Example: python3 run_plan.py llama3.2:3b --need 6000")
        return

    prefer = {"cpp": "llamacpp"}.get(args.runner, args.runner)   # --runner chooses the variant when a tag has several
    info, source = get_model_info(args.model, prefer=prefer)     # 1. runner first, 2. then the parameters of that runner
    if source == "this Mac":
        print(f"Read {args.model} from this Mac (downloaded files; no internet needed).")
        print(f"Variants downloaded: {', '.join(info.variants)} -> using {info.runner} ({info.chosen_because})")
    else:
        print(f"{args.model} is not downloaded on this Mac; read it from the Ollama registry.")
        print(f"Variants available on the registry: {', '.join(info.variants)} -> using {info.runner} ({info.chosen_because})")
    if info.runner == "mlx":
        spec = ModelSpec(info.weights_bytes / GIB, 1, 1, 1, info.native_ctx or MLX_DEFAULT_WINDOW)
    else:
        # the vision projector (if any) is loaded onto the GPU together with the model
        spec = build_spec(info.meta, info.weights_bytes + (info.projector_bytes or 0))
    label = "gguf" if info.runner == "llamacpp" else "safetensors"
    calculate(args, spec, info.runner, label, info)


def calculate_mlx(args, spec, label, hw, info):
    """MLX: memory is not predicted, and there is no num_ctx to recommend.

    Measured on 2026-12-09 (gemma4:12b, qwen3.5:4b, qwen3.5:9b): Ollama's MLX engine reads the whole
    input whatever num_ctx is, and its memory does not change with num_ctx. Where we measured a model
    ourselves, the measurements stored in data/models.json (ctx.mlx_measured) are printed.
    """
    print(f"Chip: {hw.chip} | Unified memory: {hw.ram_total_gb:.0f} GiB | "
          f"GPU memory budget: {hw.gpu_limit_gb:.1f} GiB")
    print(f"Model: {args.model} | Weights: {spec.weights_gb:.1f} GiB | "
          f"Native context: {spec.native_ctx:,} tokens")
    print(f"Runner: {label} | Planning branch: mlx")
    print("-" * 60)
    needed = args.need
    if args.prompt_tokens is not None:
        needed = args.prompt_tokens + (args.output_tokens or 0)
    if spec.weights_gb + args.overhead > hw.gpu_limit_gb:
        raise ValueError(f"The weights ({spec.weights_gb:.1f} GiB) plus overhead do not fit in the "
                         f"GPU memory budget ({hw.gpu_limit_gb:.1f} GiB)")
    print(f"Weights fit: {spec.weights_gb:.1f} GiB + {args.overhead:g} GiB overhead "
          f"<= {hw.gpu_limit_gb:.1f} GiB budget")
    if info and info.notes:
        print(f"Architecture notes: {info.notes}")
    print("No num_ctx to set: Ollama's MLX engine ignores num_ctx (measured). It reads the whole input, and")
    print("memory grows with the tokens actually in the conversation. The only way to limit memory is to")
    print("keep the input short. Memory is not predicted for MLX models.")
    if needed is not None and spec.native_ctx and needed > spec.native_ctx:
        print(f"Note: the task needs {needed:,} tokens, more than this model supports ({spec.native_ctx:,}).")
    measured = None
    try:
        import catalog
        entry = catalog.by_ollama(args.model)
        measured = ((entry or {}).get("ctx") or {}).get("mlx_measured")
    except (ImportError, OSError, ValueError):
        measured = None
    if measured and measured.get("rows"):
        print(f"\nMeasured memory (not a prediction; {measured.get('device')}, {measured.get('date')}):")
        print(f"  {'Input tokens':>12}  {'Memory (highest run)':>20}  {'Runs':>4}")
        for row in sorted(measured["rows"], key=lambda r: r["input_tokens"]):
            print(f"  {row['input_tokens']:>12,}  {row['max_gib']:>16.2f} GiB  {row['runs']:>4}")
        print("  Memory right after the request, not the peak while the input was read (may be higher).")
        if measured.get("swap_note"):
            print(f"  {measured['swap_note']}")
        print("  Other Macs may give different numbers. Longer inputs were not tested.")
    else:
        print("\nNo measurements for this model.")


def calculate(args, spec, runner, label, info=None):
    if args.runner and {"cpp": "llamacpp"}.get(args.runner, args.runner) != runner:
        raise ValueError("Requested runner conflicts with model metadata")
    if args.output_tokens is not None and args.prompt_tokens is None:
        raise ValueError("--output-tokens requires --prompt-tokens")
    if args.need is not None and args.need <= 0:
        raise ValueError("--need must be positive")
    hw = detect()
    if runner == "mlx":
        calculate_mlx(args, spec, label, hw, info)
        return
    maximum = plan_ctx(hw.gpu_limit_gb, args.overhead, spec, runner, headroom=1.0)
    options = dict(prompt_tokens=args.prompt_tokens, output_tokens=args.output_tokens or 0)
    recommended = plan_ctx(hw.gpu_limit_gb, args.overhead, spec, runner, args.need, **options)
    needed = args.need
    if args.prompt_tokens is not None:
        needed = args.prompt_tokens + (args.output_tokens or 0)
    f16_plan = recommended
    if runner == "llamacpp" and needed is not None and not recommended.fits:
        # Same as the website: if the default f16 KV cache is not enough, recommend the first
        # smaller KV cache type that fits, and say clearly that Ollama must be restarted for it.
        for kv in ("q8_0", "q4_0"):
            other = plan_ctx(hw.gpu_limit_gb, args.overhead, spec, runner, args.need, kv_type=kv)
            if other.fits:
                recommended = other
                break

    print(f"Chip: {hw.chip} | Unified memory: {hw.ram_total_gb:.0f} GiB | "
          f"GPU memory budget: {hw.gpu_limit_gb:.1f} GiB")
    print(f"Model: {args.model} | Estimated weights: {spec.weights_gb:.1f} GiB | "
          f"{spec.n_layers} layers, {spec.n_kv_heads} KV heads, head dimension {spec.head_dim} | "
          f"Native context: {spec.native_ctx:,} tokens")
    print(f"Runner: {label} | Planning branch: {runner}")
    if info and info.notes:
        print(f"Architecture notes: {info.notes}")
    if spec.layout is not None:
        for line in describe_layout(spec.layout, dict(KV_TYPES)["f16"]):
            print(f"KV layout: {line}")
    print("-" * 60)
    fits_task = needed is not None and recommended.fits and recommended.ctx >= needed
    if needed is not None:
        print(f"Task needs: {needed:,} tokens")
    if runner == "mlx":
        print("Context setting: keep the runner default.")
    elif fits_task:
        size = recommended.ctx
        print(f"Recommended num_ctx: {size}")
    print(f"Estimated context capacity: {f16_plan.max_ctx_by_memory:,} tokens "
          f"({f16_plan.kv_type}, 10% KV budget margin; the same number the website shows)")
    print(f"Estimated maximum: {maximum.max_ctx_by_memory:,} tokens "
          f"({maximum.kv_type}, no KV budget margin)")
    for kv in ("q8_0", "q4_0"):         # only with Ollama started with these settings
        other = plan_ctx(hw.gpu_limit_gb, args.overhead, spec, runner, kv_type=kv)
        print(f"  With a {kv} KV cache (only if Ollama is started with OLLAMA_FLASH_ATTENTION=1 "
              f"OLLAMA_KV_CACHE_TYPE={kv}): {other.max_ctx_by_memory:,} tokens")
    print("  Note: the q8_0 / q4_0 figures follow llama.cpp's storage format (1.0625 and 0.5625 bytes per value) but have not been checked by measurement yet.")
    print(f"Estimated KV cache: {recommended.kv_gb_at_ctx:.2f} GiB ({recommended.kv_type}) | "
          f"Estimated total memory: {recommended.total_gb:.1f} GiB")
    print(recommended.note)
    if runner == "mlx":
        print("KV grows with processed tokens; mixed attention is estimated as full history.")
    if not recommended.fits:
        if needed is not None and recommended.max_ctx_by_memory > 0:
            raise ValueError(f"No num_ctx fits {needed:,} tokens on this Mac, not even with a q4_0 KV cache "
                             f"(f16: up to {f16_plan.max_ctx_by_memory:,} tokens). Shorten the task or use a "
                             "smaller model.")
        raise ValueError("Insufficient capacity within the planning budget")
    if needed is not None and recommended.kv_type != "f16":
        print(f"\nWith the default f16 KV cache, {needed:,} tokens do not fit (limit {f16_plan.max_ctx_by_memory:,}).")
        print(f"They fit with a {recommended.kv_type} KV cache, which stores the KV cache in less memory but may")
        print("lower answer quality on long inputs. Ollama uses it only after a restart with these settings:")
        print(f"  1. Quit Ollama, then start it with:")
        print(f"       OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE={recommended.kv_type} ollama serve")
        print("     (This applies to every model until Ollama is started normally again.)")
        print("  Note: the q8_0 / q4_0 figures follow llama.cpp's storage format (1.0625 and 0.5625 bytes per value) but have not been checked by measurement yet.")
    if runner == "mlx":
        if needed is None:
            print("For a request memory estimate, supply --need INPUT_PLUS_OUTPUT.")
        return
    if needed is None:
        print("For a task-specific recommendation, supply --need INPUT_PLUS_OUTPUT.")
        return
    if not fits_task:
        raise ValueError(f"No recommended context fits {needed:,} tokens within the planning budget")

    print("\nHow to apply the setting" + (" (after the restart above):" if recommended.kv_type != "f16" else ":"))
    print(f"  1. Interactive session: run `ollama run {args.model}`, then enter:")
    print(f"       /set parameter num_ctx {size}")
    print("  2. Modelfile: add the following lines, then run `ollama create`:")
    print(f"       FROM {args.model}")
    print(f"       PARAMETER num_ctx {size}")
    print("  3. API: include this field in the request body:")
    print(f'       "options": {{"num_ctx": {size}}}')


if __name__ == "__main__":
    main()
