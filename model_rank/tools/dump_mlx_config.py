"""Save the raw config.json (and Ollama's config file) of MLX builds, to look at how they are quantized.

    python3 tools/dump_mlx_config.py qwen3.5:9b gemma4:26b qwen4:35b-a3b
Writes whichllm_test/mlx_config_<name>.json (scratch).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import common  # noqa: E402

ctx = common.ctx_tool_dir(None)
sys.path.insert(0, str(ctx))
import ollama_registry as reg  # noqa: E402

for name in sys.argv[1:]:
    ns, repo, tag = reg.parse_model_name(name)
    manifest, runner, _, _ = reg.select_manifest(ns, repo, tag, "mlx")
    out = {"runner": runner, "ollama_config": reg.read_json_blob(ns, repo, manifest["config"]["digest"]),
           "layers": [{k: x.get(k) for k in ("name", "mediaType", "size")} for x in manifest.get("layers", [])]}
    layer = next((x for x in manifest.get("layers", []) if x.get("name") == "config.json"), None)
    out["config_json"] = reg.read_json_blob(ns, repo, layer["digest"]) if layer else None
    path = ROOT / "whichllm_test" / f"mlx_config_{name.replace(':', '_').replace('/', '_')}.json"
    path.write_text(json.dumps(out, indent=1))
    print("wrote", path)
