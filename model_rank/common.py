"""Shared helpers: paths, input files, parameter counts, whichllm import.

model_rank lives in the model_rank/ folder of Local Model Config Helper (ctx_tool). It reads ctx_tool's
data files and never changes them. ctx_tool = the parent folder (override with --ctx-tool or CTX_TOOL).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUT = ROOT / "output"
GIB = 1024 ** 3

WHICHLLM_INDEX = DATA / "whichllm_index_2026-12-15.json.gz"   # frozen copy of whichllm's daily index (not in git)
WHICHLLM_INDEX_SHA256 = "ce6a24e8fb00d24f2b070e7ac34098524de39b3187d5f43b91bb8e685f65230b"
WHICHLLM_INDEX_URL = "https://andyyyy64.github.io/whichllm/index/v1/index.json.gz"
WHICHLLM_VERSION = "0.6.10"                                    # the version whose code and index we use
SPEED_MEASUREMENTS = DATA / "speed_measurements_m4_16gb.csv"
MOE_ACTIVE = DATA / "moe_active_params.json"
OLD_MODELS = DATA / "old_models.json"           # old models whichllm does not discount
BASE_MODELS = DATA / "base_models.json"
OLLAMA_QUANT = DATA / "ollama_quant.json"


def ctx_tool_dir(arg: str | None = None) -> Path:
    for cand in (arg, os.environ.get("CTX_TOOL"), str(ROOT.parent),     # model_rank lives inside ctx_tool
                 str(Path.home() / "Desktop" / "ctx_tool")):
        if cand and (Path(cand) / "data" / "models.json").exists():
            return Path(cand)
    sys.exit("ctx_tool not found: pass --ctx-tool PATH (the folder that has data/models.json)")


def load_models(ctx: Path) -> list[dict]:
    return json.loads((ctx / "data" / "models.json").read_text())["models"]


def load_macs(ctx: Path) -> list[dict]:
    return json.loads((ctx / "docs" / "data" / "macs.json").read_text())["configs"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def params_b(text: str | None) -> float | None:
    """'11.96B' -> 11.96, '494M' -> 0.494, '40B' -> 40.0."""
    m = re.match(r"\s*([\d.]+)\s*([BM])", text or "")
    if not m:
        return None
    return float(m.group(1)) / (1000.0 if m.group(2) == "M" else 1.0)


def import_whichllm():
    """Import the installed whichllm, or the copy in WHICHLLM_SRC (a folder that contains 'whichllm/')."""
    src = os.environ.get("WHICHLLM_SRC")
    if src:
        sys.path.insert(0, src)
    try:
        import whichllm  # noqa: F401
        from whichllm.models import benchmark_index, benchmark_lookup
        from whichllm.constants import QUANT_BYTES_PER_WEIGHT, QUANT_QUALITY_PENALTY
        from whichllm.engine.quantization import _NON_GGUF_QUALITY_PENALTY, quant_table_key
    except ImportError as e:
        sys.exit(f"whichllm {WHICHLLM_VERSION} is needed (pip install whichllm=={WHICHLLM_VERSION}), "
                 f"or set WHICHLLM_SRC to a folder containing its source: {e}")
    try:
        from importlib.metadata import version
        installed = version("whichllm")
    except Exception:
        installed = None
    penalty = {"table": QUANT_QUALITY_PENALTY, "non_gguf": _NON_GGUF_QUALITY_PENALTY, "key": quant_table_key}
    return benchmark_index, benchmark_lookup, QUANT_BYTES_PER_WEIGHT, penalty, installed
