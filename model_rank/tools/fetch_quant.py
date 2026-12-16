"""Read each Ollama entry's real quantization type from the Ollama registry -> data/ollama_quant.json.

    python3 tools/fetch_quant.py                 # needs internet (registry.ollama.ai); run on the Mac
    python3 tools/fetch_quant.py --offline       # only what ctx_tool's verify_report.csv already has

What is read (with ctx_tool's own registry code, ollama_registry.py, unchanged):
- every entry: `file_type` in the manifest's config file (GGUF: e.g. Q4_K_M; MLX: e.g. nvfp4, mxfp8,
  sometimes empty),
- MLX entries: the `quantization` block of the model's config.json (bits, group size, mode), used when
  file_type is empty.
The build is the one a Mac gets (MLX when the tag has an MLX variant), as in verify_models.py.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import common  # noqa: E402


def from_report(ctx: Path) -> dict:
    path = ctx / "experiments" / "models_json_build" / "verify_report.csv"
    if not path.exists():
        return {}
    return {r["ollama_name"]: (r.get("ollama_file_type") or "").strip()
            for r in csv.DictReader(open(path))}


def compact(q: dict | None) -> dict | None:
    """Keep only what says the type.

    - mlx-lm style: {"bits": 4, "mode": "nvfp4", ...} (+ per-layer overrides)
    - NVIDIA ModelOpt style: "quantized_layers" with a quant_algo per layer. Names like W4A16_NVFP4 count
      as NVFP4. One kind -> quant_algo is that kind; several kinds -> quant_algo "MIXED" (+ the counts).
    """
    if not isinstance(q, dict):
        return None
    out = {k: q[k] for k in ("bits", "mode", "group_size", "quant_method") if k in q}
    per_layer = [v for v in q.values() if isinstance(v, dict) and ("bits" in v or "mode" in v)]
    if per_layer:
        kinds = [str(v.get("mode") or f"{v.get('bits')}bit") for v in per_layer]
        out["per_layer"] = {k: kinds.count(k) for k in sorted(set(kinds))}
    layers = q.get("quantized_layers")
    if isinstance(layers, dict) and layers:
        algos = [str(v.get("quant_algo")).split("_")[-1].upper() for v in layers.values()
                 if isinstance(v, dict) and v.get("quant_algo")]
        if algos:
            counts = {k: algos.count(k) for k in sorted(set(algos))}
            out["quant_algos"] = counts
            out["quant_algo"] = algos[0] if len(counts) == 1 else "MIXED"
    return out or None


def fetch(reg, name: str, runner: str) -> dict:
    namespace, repo, tag = reg.parse_model_name(name)
    manifest, got_runner, _, _ = reg.select_manifest(namespace, repo, tag, runner)
    cfg = reg.read_json_blob(namespace, repo, manifest["config"]["digest"])
    out = {"runner": got_runner, "file_type": (cfg.get("file_type") or "").strip(), "mlx_quantization": None}
    if got_runner == "mlx":
        layer = next((x for x in manifest.get("layers", []) if x.get("name") == "config.json"), None)
        if layer:
            conf = reg.read_json_blob(namespace, repo, layer["digest"])
            # NVIDIA ModelOpt configs keep the real per-layer types in quantization_config; "quantization"
            # then only holds a default (seen: mxfp8 on builds that are mostly NVFP4).
            qc, q = conf.get("quantization_config"), conf.get("quantization")
            if isinstance(qc, dict) and qc.get("quantized_layers"):
                out["mlx_quantization"] = compact(qc)
            else:
                out["mlx_quantization"] = compact(q if isinstance(q, dict) else qc)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ctx-tool")
    ap.add_argument("--offline", action="store_true", help="no registry access: use verify_report.csv only")
    a = ap.parse_args()
    ctx = common.ctx_tool_dir(a.ctx_tool)
    sys.path.insert(0, str(ctx))
    models = common.load_models(ctx)
    report = from_report(ctx)
    reg = None
    if not a.offline:
        import ollama_registry as reg  # noqa: F811
    out, errors = {}, []
    for m in models:
        name, runner = m["ollama_name"], (m.get("ctx") or {}).get("runner") or "llamacpp"
        if reg is None:
            ft = report.get(name, "")
            out[name] = {"runner": runner, "file_type": ft, "mlx_quantization": None,
                         "source": "ctx_tool verify_report.csv" if ft else "unknown (offline)"}
            continue
        try:
            r = fetch(reg, name, runner)
            r["source"] = "Ollama registry"
            out[name] = r
            print(f"{name:34} {r['runner']:9} {r['file_type'] or '-':8} {r['mlx_quantization'] or ''}")
        except Exception as e:  # keep going, report at the end
            errors.append(f"{name}: {e}")
            out[name] = {"runner": runner, "file_type": report.get(name, ""), "mlx_quantization": None,
                         "source": "ctx_tool verify_report.csv (registry failed)"}
    doc = {"about": "Real quantization type of every Ollama entry (tools/fetch_quant.py).",
           "read": datetime.date.today().isoformat(), "offline": a.offline, "errors": errors, "models": out}
    (common.DATA / "ollama_quant.json").write_text(json.dumps(doc, indent=1) + "\n")
    known = sum(1 for v in out.values() if v["file_type"] or v["mlx_quantization"])
    print(f"wrote data/ollama_quant.json: {known} of {len(out)} entries with a known type; {len(errors)} errors")
    for e in errors:
        print("  ", e)


if __name__ == "__main__":
    main()
