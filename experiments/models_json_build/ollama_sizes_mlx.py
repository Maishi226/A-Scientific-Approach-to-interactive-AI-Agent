#!/usr/bin/env python3
"""Some Ollama models have two builds under one name: GGUF (llama.cpp) and MLX.
On an Apple Silicon Mac, Ollama downloads the MLX build (e.g. qwen3.5:9b = 7.6 GB, not 6.6 GB).

This reads, for every model in ctx_tool/data/models.json that has both builds, BOTH builds from
the Ollama registry: total download size (as `ollama list` shows it) and the KV layout.
Read-only: nothing is downloaded except small manifest/config pieces; models.json is not changed.
Output: ollama_sizes_mlx.json next to this script.
"""
import dataclasses
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CTX = os.path.expanduser("~/Desktop/ctx_tool")
sys.path.insert(0, CTX)

import ollama_registry as reg  # noqa: E402
import ctx_planner             # noqa: E402

GB = 1024 ** 3


def as_dict(obj):
    return dataclasses.asdict(obj) if dataclasses.is_dataclass(obj) else dict(vars(obj))


def one(tag, runner):
    namespace, repo, ref = reg.parse_model_name(tag)
    manifest, got, variants, reason = reg.select_manifest(namespace, repo, ref, runner)
    if got != runner:
        return {"error": "no %s build (got %s)" % (runner, got)}
    total = sum(l.get("size", 0) for l in manifest.get("layers", [])) + (manifest.get("config") or {}).get("size", 0)
    info = reg.fetch_model_info(tag, prefer=runner)
    out = {"runner": info.runner, "total_bytes": total, "weights_gib": round(info.weights_bytes / GB, 2),
           "projector_gib": round(info.projector_bytes / GB, 2), "native_context": info.native_ctx}
    if info.runner == "llamacpp" and info.meta:
        out["kv_layout"] = as_dict(ctx_planner.layout_from_gguf(info.meta))
    elif info.config:
        out["kv_layout"] = as_dict(ctx_planner.layout_from_config(info.config))
    return out


def main():
    data = json.load(open(os.path.join(CTX, "data", "models.json")))
    tags = [m["ollama_name"] for m in data["models"] if len(m["ctx"].get("ollama_variants") or []) > 1]
    print("Reading both builds of %d models..." % len(tags))
    results = {}
    for i, tag in enumerate(tags, 1):
        results[tag] = {}
        for runner in ("mlx", "llamacpp"):
            try:
                results[tag][runner] = one(tag, runner)
            except Exception as e:  # noqa: BLE001
                results[tag][runner] = {"error": str(e)[:300]}
        print("  %d / %d  %s" % (i, len(tags), tag))
    path = os.path.join(HERE, "ollama_sizes_mlx.json")
    json.dump(results, open(path, "w"), indent=1, default=str)
    print("Saved to", path)


if __name__ == "__main__":
    main()
