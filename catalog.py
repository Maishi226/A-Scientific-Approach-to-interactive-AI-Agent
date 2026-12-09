"""Our curated model list: data/models.json.

Only models from major publishers that can be downloaded with Ollama. Names follow llmfit
(HuggingFace names); each entry also has its Ollama name, its exact download size and its KV
layout, both read from the Ollama registry. See data/models.json for where every field comes from.
"""
import json
from functools import lru_cache
from pathlib import Path
from typing import Optional

from ctx_planner import KVLayout

CATALOG_FILE = Path(__file__).resolve().parent / "data" / "models.json"


def normalize(ollama_name: str) -> str:
    """'phi4' and 'phi4:latest' are the same model in Ollama."""
    name = ollama_name.strip()
    return name if ":" in name else name + ":latest"


@lru_cache(maxsize=1)
def load() -> dict:
    with open(CATALOG_FILE, encoding="utf-8") as fh:
        return json.load(fh)


def models() -> list:
    return load()["models"]


@lru_cache(maxsize=1)
def _by_ollama() -> dict:
    return {normalize(m["ollama_name"]): m for m in models()}


def by_ollama(ollama_name: str) -> Optional[dict]:
    """The catalog entry for a model name as Ollama shows it (e.g. 'qwen3.5:9b'), or None."""
    return _by_ollama().get(normalize(ollama_name))


def layout_of(entry: dict) -> Optional[KVLayout]:
    """The KV layout stored in the catalog (read from the GGUF header), or None."""
    kv = (entry.get("ctx") or {}).get("kv_layout")
    if not kv:
        return None
    return KVLayout(full=kv["full"], swa=kv["swa"], window=kv["window"], n_full=kv["n_full"],
                    n_swa=kv["n_swa"], n_fixed=kv["n_fixed"], native=kv.get("native") or 0,
                    note=kv.get("note") or "")
