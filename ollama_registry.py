"""Read model information directly from the Ollama registry.

The model does NOT need to be installed. Steps:
  1. Download the model's manifest (a small JSON listing every file and its size).
  2. Read the runner from the manifest's config file:
       model_format = gguf         -> llamacpp
       model_format = safetensors  -> mlx
  3. Then read the parameters, which live in different places for each runner:
       llamacpp: the header at the start of the GGUF file (partial download via HTTP Range, a few MB)
       mlx:      the small config.json file listed in the manifest

A tag can have SEVERAL variants (for example qwen3.5:9b has an MLX one and a GGUF one). Ollama picks
the variant that matches the runner it uses. On a Mac with Apple Silicon that is MLX when the tag has one,
so this module does the same (see `prefer`).

Only models on registry.ollama.ai are supported (including user/model names).
hf.co/... models are not supported yet.

Set the environment variable OLLAMA_REGISTRY to use a different registry address.
"""
import json
import os
import platform
import struct
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Optional

REGISTRY = os.environ.get("OLLAMA_REGISTRY", "https://registry.ollama.ai").rstrip("/")
MANIFEST_ACCEPT = ("application/vnd.ollama.manifest.list.v2+json, "
                   "application/vnd.docker.distribution.manifest.v2+json")
DEBUG = False                  # set to True (run_plan.py --debug) to print what the registry returned
MIB = 1024 ** 2
FIRST_CHUNK = 8 * MIB          # first piece of the GGUF file to download
MAX_HEADER = 128 * MIB         # give up if the GGUF header is larger than this
NOTE_KEYS = ("sliding", "interval", "ssm", "linear", "expert_count", "full_attention", "layer_types")


class RegistryError(Exception):
    pass


def debug(message: str) -> None:
    if DEBUG:
        print(f"[debug] {message}")


def default_runner() -> str:
    """The runner Ollama would use here: MLX on Apple Silicon, otherwise llama.cpp."""
    return "mlx" if platform.system() == "Darwin" and platform.machine() == "arm64" else "llamacpp"


@dataclass
class ModelInfo:
    name: str
    runner: str                      # "llamacpp" or "mlx"
    weights_bytes: int               # size of the files that are loaded
    native_ctx: Optional[int]
    meta: Optional[dict] = None      # llamacpp: GGUF metadata, keys like "llama.block_count"
    config: Optional[dict] = None    # mlx: config.json
    notes: str = ""                  # architecture hints that make the standard KV formula inaccurate
    projector_bytes: int = 0         # vision projector (GGUF), not counted in weights_bytes
    variants: tuple = ()             # runners this tag is available for, e.g. ("mlx", "llamacpp")
    chosen_because: str = ""


# ---------------- HTTP ----------------
def http_get(url: str, headers: Optional[dict] = None, limit: Optional[int] = None, timeout: int = 60):
    request = urllib.request.Request(url, headers=headers or {})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = response.read(limit) if limit else response.read()
            return response.status, data
    except urllib.error.HTTPError as error:
        raise RegistryError(f"HTTP {error.code} from {url}")
    except urllib.error.URLError as error:
        raise RegistryError(f"Could not reach {url}: {error.reason}")


# ---------------- names, manifest, blobs ----------------
def parse_model_name(name: str):
    name = name.strip()
    for prefix in ("registry.ollama.ai/", "https://registry.ollama.ai/"):
        if name.startswith(prefix):
            name = name[len(prefix):]
    if name.split("/")[0] in ("hf.co", "huggingface.co"):
        raise RegistryError("hf.co models are not supported yet (only models on registry.ollama.ai)")
    tag = "latest"
    if ":" in name:
        name, tag = name.rsplit(":", 1)
    parts = name.split("/")
    if len(parts) == 1:
        return "library", parts[0], tag
    if len(parts) == 2:
        return parts[0], parts[1], tag
    raise RegistryError(f"Unrecognized model name: {name}")


def get_manifest(namespace: str, repo: str, ref: str) -> dict:
    _, body = http_get(f"{REGISTRY}/v2/{namespace}/{repo}/manifests/{ref}", {"Accept": MANIFEST_ACCEPT})
    return json.loads(body)


def blob_url(namespace: str, repo: str, digest: str) -> str:
    return f"{REGISTRY}/v2/{namespace}/{repo}/blobs/{digest}"


def read_json_blob(namespace: str, repo: str, digest: str) -> dict:
    _, body = http_get(blob_url(namespace, repo, digest), limit=4 * MIB)
    return json.loads(body)


# ---------------- GGUF header (partial download) ----------------
class RangeReader:
    """Reads a remote file from the start, downloading more pieces only when needed."""

    def __init__(self, url: str, first_chunk: int = FIRST_CHUNK, max_bytes: int = MAX_HEADER):
        self.url, self.max_bytes = url, max_bytes
        self.next_size = first_chunk
        self.buf = b""
        self.pos = 0

    def _fetch_more(self) -> None:
        size = min(self.next_size, self.max_bytes - len(self.buf))
        if size <= 0:
            raise RegistryError("GGUF header is larger than the allowed limit")
        offset = len(self.buf)
        status, data = http_get(self.url, {"Range": f"bytes={offset}-{offset + size - 1}"}, limit=size)
        if status == 200 and offset > 0:
            raise RegistryError("The server ignored the Range request")
        if not data:
            raise RegistryError("Unexpected end of the GGUF file")
        self.buf += data
        self.next_size = min(self.next_size * 2, 32 * MIB)

    def _ensure(self, count: int) -> None:
        while len(self.buf) < self.pos + count:
            self._fetch_more()

    def read(self, count: int) -> bytes:
        self._ensure(count)
        out = self.buf[self.pos:self.pos + count]
        self.pos += count
        return out

    def skip(self, count: int) -> None:
        self._ensure(count)
        self.pos += count


_FIXED = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def _unpack(reader: RangeReader, vtype: int):
    fmt = _FIXED[vtype]
    return struct.unpack(fmt, reader.read(struct.calcsize(fmt)))[0]


def _read_string(reader: RangeReader) -> str:
    return reader.read(struct.unpack("<Q", reader.read(8))[0]).decode("utf-8", "replace")


def _read_value(reader: RangeReader, vtype: int, keep: bool):
    if vtype == 8:
        if keep:
            return _read_string(reader)
        reader.skip(struct.unpack("<Q", reader.read(8))[0])
        return None
    if vtype == 9:
        elem_type = struct.unpack("<I", reader.read(4))[0]
        count = struct.unpack("<Q", reader.read(8))[0]
        if elem_type == 9:
            raise RegistryError("Nested arrays in the GGUF header are not supported")
        if elem_type == 8:                                       # array of strings (e.g. the tokenizer)
            keep_it = keep and count <= 4096
            values = []
            for _ in range(count):
                length = struct.unpack("<Q", reader.read(8))[0]
                if keep_it:
                    values.append(reader.read(length).decode("utf-8", "replace"))
                else:
                    reader.skip(length)
            return values if keep_it else None
        size = struct.calcsize(_FIXED[elem_type])
        if keep and count <= 4096:
            return [_unpack(reader, elem_type) for _ in range(count)]
        reader.skip(count * size)
        return None
    return _unpack(reader, vtype)


def _has_needed(meta: dict) -> bool:
    arch = meta.get("general.architecture")
    return bool(arch) and all(f"{arch}.{key}" in meta for key in ("block_count", "context_length", "attention.head_count"))


def parse_gguf_header(url: str, first_chunk: int = FIRST_CHUNK) -> dict:
    reader = RangeReader(url, first_chunk)
    if reader.read(4) != b"GGUF":
        raise RegistryError("Not a GGUF file")
    version = struct.unpack("<I", reader.read(4))[0]
    if version < 2:
        raise RegistryError(f"GGUF version {version} is not supported")
    reader.read(8)                                                # tensor count
    kv_count = struct.unpack("<Q", reader.read(8))[0]
    meta: dict = {}
    for _ in range(kv_count):
        key = _read_string(reader)
        vtype = struct.unpack("<I", reader.read(4))[0]
        is_tokenizer = key.startswith("tokenizer.")
        value = _read_value(reader, vtype, keep=not is_tokenizer)
        if not is_tokenizer and value is not None:
            meta[key] = value
        if is_tokenizer and _has_needed(meta):                    # everything we need was before the tokenizer
            break
    return meta


# ---------------- put it together ----------------
def _notes_from(source: dict, prefix: str = "") -> str:
    out = []
    for key, value in source.items():
        if prefix and not key.startswith(prefix):
            continue
        if any(token in key for token in NOTE_KEYS) and isinstance(value, (int, float, str, bool)):
            out.append(f"{key[len(prefix):]}={value}")
    return "; ".join(out)


def _kind(layer: dict) -> str:
    return str(layer.get("mediaType", ""))


def _norm_runner(text) -> Optional[str]:
    text = str(text or "").lower()
    if "mlx" in text or "safetensors" in text:
        return "mlx"
    if "llama" in text or "gguf" in text or "ggml" in text:
        return "llamacpp"
    return None


def classify_manifest(namespace: str, repo: str, manifest: dict) -> str:
    """Which runner is this (single) manifest for? Uses the model_format in its config file, then the layer types."""
    layers = manifest.get("layers", [])
    config_ref = manifest.get("config") or {}
    if config_ref.get("digest"):
        try:
            runner = _norm_runner(read_json_blob(namespace, repo, config_ref["digest"]).get("model_format"))
            if runner:
                return runner
        except (RegistryError, ValueError):
            pass
    if any(_kind(layer).endswith("image.tensor") for layer in layers):
        return "mlx"
    if any(_kind(layer).endswith("image.model") for layer in layers):
        return "llamacpp"
    raise RegistryError("Could not tell the runner from the manifest")


def fetch_child_manifest(namespace: str, repo: str, digest: str) -> dict:
    """A variant listed in a manifest list. The registry answers 404 for /manifests/<digest>,
    so also try the blob address (Ollama stores the variants as blobs)."""
    errors = []
    for url in (f"{REGISTRY}/v2/{namespace}/{repo}/manifests/{digest}", blob_url(namespace, repo, digest)):
        try:
            _, body = http_get(url, {"Accept": MANIFEST_ACCEPT}, limit=16 * MIB)
            manifest = json.loads(body)
            debug(f"fetched variant manifest from {url.replace(REGISTRY, '')[:80]}")
            return manifest
        except (RegistryError, ValueError) as error:
            errors.append(str(error))
    raise RegistryError("Could not fetch the variant manifest: " + " | ".join(errors))


def select_manifest(namespace: str, repo: str, tag: str, prefer: Optional[str]):
    """Returns (manifest, runner, variants, reason). Handles tags that have several variants."""
    prefer = prefer or default_runner()
    top = get_manifest(namespace, repo, tag)
    debug(f"manifest keys: {sorted(top)}")
    if "layers" in top:                                            # a normal, single manifest
        runner = classify_manifest(namespace, repo, top)
        return top, runner, (runner,), "only variant returned by the registry"
    children = top.get("manifests") or []
    if not children:
        raise RegistryError("The registry returned neither layers nor a list of manifests")

    # Each entry in the list normally says which runner it is for ("runner" / "format").
    entries = []                                                   # [(runner or None, list entry)]
    for child in children:
        debug("list entry: " + json.dumps({k: v for k, v in child.items() if k != "digest"})[:300])
        entries.append((_norm_runner(child.get("runner")) or _norm_runner(child.get("format")), child))
    for index, (runner, child) in enumerate(entries):              # no hint: read the variant to find out
        if runner is None:
            manifest = fetch_child_manifest(namespace, repo, child["digest"])
            entries[index] = (classify_manifest(namespace, repo, manifest), child)
    variants = tuple(dict.fromkeys(runner for runner, _ in entries))

    chosen = next(((r, c) for r, c in entries if r == prefer), entries[0])
    reason = (f"preferred runner ({prefer}) is available" if chosen[0] == prefer
              else f"no {prefer} variant; using {chosen[0]}")
    manifest = fetch_child_manifest(namespace, repo, chosen[1]["digest"])      # only the variant we use
    try:
        runner = classify_manifest(namespace, repo, manifest)
    except RegistryError:
        runner = chosen[0]
    return manifest, runner, variants, reason


def fetch_model_info(name: str, first_chunk: int = FIRST_CHUNK, prefer: Optional[str] = None) -> ModelInfo:
    namespace, repo, tag = parse_model_name(name)
    # 1. the runner (and which variant of the tag to use)
    manifest, runner, variants, reason = select_manifest(namespace, repo, tag, prefer)
    layers = manifest.get("layers", [])
    model_layers = [layer for layer in layers if _kind(layer).endswith("image.model")]
    tensor_layers = [layer for layer in layers if _kind(layer).endswith("image.tensor")]
    projector_layers = [layer for layer in layers if _kind(layer).endswith("image.projector")]
    debug(f"runner={runner} variants={variants} model layers={len(model_layers)} tensor layers={len(tensor_layers)}")

    # 2. the parameters, read from the place that belongs to this runner
    if runner == "llamacpp":
        if not model_layers:
            raise RegistryError(f"No GGUF model file listed in the manifest of {name}")
        main_layer = max(model_layers, key=lambda layer: layer.get("size", 0))
        meta = parse_gguf_header(blob_url(namespace, repo, main_layer["digest"]), first_chunk)
        arch = meta.get("general.architecture", "")
        native = meta.get(f"{arch}.context_length")
        return ModelInfo(name, runner, sum(layer.get("size", 0) for layer in model_layers),
                         int(native) if native else None, meta=meta,
                         notes=_notes_from(meta, arch + "."),
                         projector_bytes=sum(layer.get("size", 0) for layer in projector_layers),
                         variants=variants, chosen_because=reason)

    config_layer = next((layer for layer in layers if layer.get("name") == "config.json"), None)
    config = read_json_blob(namespace, repo, config_layer["digest"]) if config_layer else None
    native = None
    if config:
        text = config.get("text_config", config)
        native = text.get("max_position_embeddings") or config.get("max_position_embeddings")
    weights = sum(layer.get("size", 0) for layer in tensor_layers) or sum(layer.get("size", 0) for layer in layers)
    return ModelInfo(name, runner, weights, int(native) if native else None, config=config,
                     notes=_notes_from(config.get("text_config", config)) if config else "",
                     variants=variants, chosen_because=reason)
