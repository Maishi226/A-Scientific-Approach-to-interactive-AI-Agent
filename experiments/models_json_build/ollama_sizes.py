#!/usr/bin/env python3
"""For every model in ctx_tool/data/models.json, read from the Ollama registry:
  - the exact download size (weights, and the vision projector if any)
  - the KV layout, from the GGUF file header (only the first few MB are read)

Read-only: nothing is downloaded except small header pieces; models.json is not changed.
Uses the existing ctx_tool code (ollama_registry.py, ctx_planner.py) without changing it.
Output: ollama_sizes.json next to this script.
"""
import dataclasses
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
CTX = os.path.expanduser("~/Desktop/ctx_tool")
sys.path.insert(0, CTX)

import ollama_registry  # noqa: E402
import ctx_planner      # noqa: E402

GB = 1024 ** 3


def as_dict(obj):
    if obj is None:
        return None
    if dataclasses.is_dataclass(obj):
        return dataclasses.asdict(obj)
    if hasattr(obj, "_asdict"):
        return obj._asdict()
    return dict(vars(obj))


def one(tag):
    try:
        info = ollama_registry.fetch_model_info(tag, prefer="llamacpp")
    except Exception as e:  # noqa: BLE001
        return tag, {"error": str(e)[:300]}
    out = {
        "runner": info.runner,
        "weights_gb": round(info.weights_bytes / GB, 2) if hasattr(info, "weights_bytes") else None,
        "projector_gb": round(getattr(info, "projector_bytes", 0) / GB, 2),
        "native_context": getattr(info, "native_ctx", None),
        "variants": list(getattr(info, "variants", ()) or ()),
    }
    try:
        if info.runner == "llamacpp" and getattr(info, "meta", None):
            out["kv_layout"] = as_dict(ctx_planner.layout_from_gguf(info.meta))
        elif getattr(info, "config", None):
            out["kv_layout"] = as_dict(ctx_planner.layout_from_config(info.config))
    except Exception as e:  # noqa: BLE001
        out["kv_error"] = str(e)[:300]
    return tag, out


def main():
    data = json.load(open(os.path.join(CTX, "data", "models.json")))
    tags = sorted({m["ollama_name"] for m in data["models"]})
    print("Reading %d Ollama models from the registry (headers only, no downloads)..." % len(tags))
    results = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(one, t) for t in tags]
        for i, f in enumerate(as_completed(futures), 1):
            tag, res = f.result()
            results[tag] = res
            if i % 10 == 0 or i == len(tags):
                errs = sum(1 for v in results.values() if "error" in v)
                print("  %d / %d done (%d errors)" % (i, len(tags), errs))
    path = os.path.join(HERE, "ollama_sizes.json")
    with open(path, "w") as fh:
        json.dump(results, fh, indent=1, ensure_ascii=False, default=str)
    print("Saved to", path)


if __name__ == "__main__":
    main()
