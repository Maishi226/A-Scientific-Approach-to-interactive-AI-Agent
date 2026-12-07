"""Read model information from the models Ollama has already downloaded on this Mac.

No internet and no running Ollama are needed. It reads the same things ollama_registry.py
reads from the registry, but from Ollama's local model folder instead:
  1. the model's manifest   ~/.ollama/models/manifests/<host>/<namespace>/<model>/<tag>
  2. the runner, from the manifest's config file (gguf -> llamacpp, safetensors -> mlx)
  3. the parameters:
       llamacpp: the header of the local GGUF file
       mlx:      the local config.json listed in the manifest

Works for hf.co/... models too, since they are stored the same way.
Set OLLAMA_MODELS if Ollama keeps its models somewhere else.

Returns an ollama_registry.ModelInfo, so the rest of the tool does not care where it came from.
"""
import json
import os
import struct
from pathlib import Path
from typing import Optional

import ollama_registry as reg
from ollama_registry import ModelInfo, RegistryError


def models_root() -> Path:
    return Path(os.environ.get("OLLAMA_MODELS") or Path.home() / ".ollama" / "models").expanduser()


def manifest_path(name: str, root: Optional[Path] = None) -> Path:
    """Where Ollama stores the manifest for a model name such as llama3.2:3b or hf.co/user/repo:tag."""
    root = root or models_root()
    name = name.strip()
    for prefix in ("https://", "http://"):
        if name.startswith(prefix):
            name = name[len(prefix):]
    tag = "latest"
    last = name.rsplit("/", 1)[-1]
    if ":" in last:
        name, tag = name.rsplit(":", 1)
    parts = name.split("/")
    if "." in parts[0] and len(parts) >= 2:           # a host: hf.co/..., registry.ollama.ai/...
        host, rest = parts[0], parts[1:]
        if host == "huggingface.co":
            host = "hf.co"
    else:
        host, rest = "registry.ollama.ai", parts
    if host == "registry.ollama.ai" and len(rest) == 1:
        rest = ["library", rest[0]]
    return root / "manifests" / host / Path(*rest) / tag


def blob_path(digest: str, root: Optional[Path] = None) -> Path:
    return (root or models_root()) / "blobs" / digest.replace(":", "-")


def read_json_file(path: Path, limit: int = 16 * 1024 * 1024) -> dict:
    if not path.exists():
        raise RegistryError(f"Missing local file {path}")
    if path.stat().st_size > limit:
        raise RegistryError(f"Local file is unexpectedly large: {path}")
    return json.loads(path.read_bytes())


# ---------------- GGUF header from a local file ----------------
class FileReader:
    """Same interface as ollama_registry.RangeReader (read, skip), but for a local file."""

    def __init__(self, path: Path, max_bytes: int = reg.MAX_HEADER):
        self.f = open(path, "rb")
        self.pos, self.max_bytes = 0, max_bytes

    def read(self, count: int) -> bytes:
        if self.pos + count > self.max_bytes:
            raise RegistryError("GGUF header is larger than the allowed limit")
        data = self.f.read(count)
        if len(data) < count:
            raise RegistryError("Unexpected end of the GGUF file")
        self.pos += count
        return data

    def skip(self, count: int) -> None:
        if self.pos + count > self.max_bytes:
            raise RegistryError("GGUF header is larger than the allowed limit")
        self.f.seek(count, 1)
        self.pos += count

    def close(self) -> None:
        self.f.close()


def parse_gguf_file(path: Path) -> dict:
    """Same result as ollama_registry.parse_gguf_header, read from disk."""
    reader = FileReader(path)
    try:
        if reader.read(4) != b"GGUF":
            raise RegistryError("Not a GGUF file")
        version = struct.unpack("<I", reader.read(4))[0]
        if version < 2:
            raise RegistryError(f"GGUF version {version} is not supported")
        reader.read(8)                                            # tensor count
        kv_count = struct.unpack("<Q", reader.read(8))[0]
        meta: dict = {}
        for _ in range(kv_count):
            key = reg._read_string(reader)
            vtype = struct.unpack("<I", reader.read(4))[0]
            is_tokenizer = key.startswith("tokenizer.")
            value = reg._read_value(reader, vtype, keep=not is_tokenizer)
            if not is_tokenizer and value is not None:
                meta[key] = value
            if is_tokenizer and reg._has_needed(meta):
                break
        return meta
    finally:
        reader.close()


# ---------------- manifest -> runner ----------------
def _runner_of(manifest: dict, root: Path) -> Optional[str]:
    config_ref = manifest.get("config") or {}
    if config_ref.get("digest"):
        try:
            runner = reg._norm_runner(read_json_file(blob_path(config_ref["digest"], root)).get("model_format"))
            if runner:
                return runner
        except (RegistryError, ValueError, OSError):
            pass
    kinds = [reg._kind(layer) for layer in manifest.get("layers", [])]
    if any(k.endswith("image.tensor") for k in kinds):
        return "mlx"
    if any(k.endswith("image.model") for k in kinds):
        return "llamacpp"
    return None


def _pick_variant(top: dict, root: Path, prefer: Optional[str]):
    """A manifest list (several variants): use the one whose files are on this Mac."""
    prefer = prefer or reg.default_runner()
    found = []
    for child in top.get("manifests") or []:
        path = blob_path(child.get("digest", ""), root)
        if not path.exists():
            continue
        try:
            manifest = read_json_file(path)
        except (RegistryError, ValueError, OSError):
            continue
        runner = _runner_of(manifest, root)
        layers = manifest.get("layers", [])
        if runner and layers and all(blob_path(l["digest"], root).exists() for l in layers if l.get("digest")):
            found.append((runner, manifest))
    if not found:
        raise RegistryError("None of this tag's variants is fully downloaded on this Mac")
    chosen = next((f for f in found if f[0] == prefer), found[0])
    variants = tuple(dict.fromkeys(r for r, _ in found))
    reason = ("downloaded variant" if len(found) == 1
              else f"preferred runner ({prefer}) is downloaded" if chosen[0] == prefer
              else f"no downloaded {prefer} variant; using {chosen[0]}")
    return chosen[1], chosen[0], variants, reason


# ---------------- put it together ----------------
def find_local_model(name: str, prefer: Optional[str] = None) -> Optional[ModelInfo]:
    """ModelInfo for a model already downloaded by Ollama, or None if it is not on this Mac."""
    root = models_root()
    path = manifest_path(name, root)
    if not path.is_file():
        return None
    top = read_json_file(path)
    if "layers" in top:
        manifest, runner, variants, reason = top, _runner_of(top, root), None, "downloaded on this Mac"
        if runner is None:
            raise RegistryError(f"Could not tell the runner of {name} from its local manifest")
        variants = (runner,)
    else:
        manifest, runner, variants, reason = _pick_variant(top, root, prefer)

    layers = manifest.get("layers", [])
    model_layers = [l for l in layers if reg._kind(l).endswith("image.model")]
    tensor_layers = [l for l in layers if reg._kind(l).endswith("image.tensor")]
    projector_layers = [l for l in layers if reg._kind(l).endswith("image.projector")]

    if runner == "llamacpp":
        if not model_layers:
            raise RegistryError(f"No GGUF model file listed in the local manifest of {name}")
        main = max(model_layers, key=lambda l: l.get("size", 0))
        meta = parse_gguf_file(blob_path(main["digest"], root))
        arch = meta.get("general.architecture", "")
        native = meta.get(f"{arch}.context_length")
        return ModelInfo(name, runner, sum(l.get("size", 0) for l in model_layers),
                         int(native) if native else None, meta=meta,
                         notes=reg._notes_from(meta, arch + "."),
                         projector_bytes=sum(l.get("size", 0) for l in projector_layers),
                         variants=variants, chosen_because=reason)

    config_layer = next((l for l in layers if l.get("name") == "config.json"), None)
    config = read_json_file(blob_path(config_layer["digest"], root)) if config_layer else None
    native = None
    if config:
        text = config.get("text_config", config)
        native = text.get("max_position_embeddings") or config.get("max_position_embeddings")
    weights = sum(l.get("size", 0) for l in tensor_layers) or sum(l.get("size", 0) for l in layers)
    return ModelInfo(name, runner, weights, int(native) if native else None, config=config,
                     notes=reg._notes_from(config.get("text_config", config)) if config else "",
                     variants=variants, chosen_because=reason)


def get_model_info(name: str, prefer: Optional[str] = None):
    """Local first, then the Ollama registry. Returns (ModelInfo, where it was read from)."""
    try:
        local = find_local_model(name, prefer)
    except (RegistryError, ValueError, OSError, KeyError) as error:
        reg.debug(f"local read failed: {error}")
        local = None
    if local is not None:
        return local, "this Mac"
    return reg.fetch_model_info(name, prefer=prefer), "the Ollama registry"
