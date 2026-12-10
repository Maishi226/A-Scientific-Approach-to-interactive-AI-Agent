"""Read the Mac's chip, memory and the GPU memory limit on Apple Silicon Macs.

The GPU memory limit is read, not estimated: it is Metal's recommendedMaxWorkingSetSize, the
same number Ollama uses to decide whether a model fits on the GPU (it logs it as
`library=Metal ... total="11.8 GiB"`). Checked on an M4 with 16 GB on 2026-12-10: Metal gave
12,713,115,648 bytes (11.84 GiB) and Ollama's log said 11.8 GiB; deepseek-r1:14b with num_ctx
14,336 then ran 100% on the GPU. If the value cannot be read, there is no guessed fallback.
"""
import argparse
import functools
import glob
import os
import platform
import re
import subprocess
from dataclasses import dataclass
from typing import Optional

GB = 1024 ** 3

# Provisional (runtime overhead, KV cache reserve) in GB.
RUNNER_RESERVES = {
    "llamacpp": (0.5, 2.0),
    "mlx": (0.5, 2.0),
}

BANDWIDTH = [
    ("M4 Max", 546), ("M4 Pro", 273), ("M4", 120),
    ("M3 Ultra", 819), ("M3 Max", 400), ("M3 Pro", 150), ("M3", 100),
    ("M2 Ultra", 800), ("M2 Max", 400), ("M2 Pro", 200), ("M2", 100),
    ("M1 Ultra", 800), ("M1 Max", 400), ("M1 Pro", 200), ("M1", 68),
]

@dataclass
class MacHardware:
    chip: str
    ram_total_gb: float
    ram_available_gb: float
    gpu_limit_gb: float
    gpu_limit_is_custom: bool      # iogpu.wired_limit_mb is set (information only)
    bandwidth_gbs: Optional[float]
    gpu_limit_source: str = ""     # where gpu_limit_gb was read from


def sh(cmd: list[str]) -> Optional[str]:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return None


def available_ram_gb(total_gb: float) -> float:
    try:
        import psutil
        return psutil.virtual_memory().available / GB
    except ImportError:
        pass
    out = sh(["vm_stat"]) or ""
    page = int((re.search(r"page size of (\d+)", out) or [0, 16384])[1])
    pages = 0
    for key in ("Pages free", "Pages inactive", "Pages speculative"):
        m = re.search(rf"{key}:\s+(\d+)", out)
        pages += int(m.group(1)) if m else 0
    return pages * page / GB if pages else total_gb * 0.5


GPU_LIMIT_HELP = ("Could not read this Mac's GPU memory limit. ctx_tool reads it from macOS with Swift "
                  "(install Apple's command line tools: xcode-select --install) or, failing that, from "
                  "Ollama's log (start Ollama and load any model once). It does not guess this number.")


def _metal_limit_bytes() -> Optional[int]:
    """Metal's recommendedMaxWorkingSetSize, via a one-line Swift program."""
    try:
        out = subprocess.run(
            ["swift", "-e", "import Metal; print(MTLCreateSystemDefaultDevice()!.recommendedMaxWorkingSetSize)"],
            capture_output=True, text=True, timeout=90).stdout
    except Exception:
        return None
    m = re.search(r"^\s*(\d{6,})\s*$", out, re.M)
    return int(m.group(1)) if m else None


def _ollama_log_limit_gb() -> Optional[float]:
    """The Metal GPU total Ollama logged at its last start (rounded to 0.1 GiB by Ollama)."""
    folder = os.path.expanduser("~/.ollama/logs")
    found = None
    for path in sorted(glob.glob(os.path.join(folder, "server*.log")), key=os.path.getmtime):
        try:
            with open(path, errors="replace") as f:
                for line in f:
                    low = line.lower()       # older Ollama versions write library=metal
                    if "library=metal" in low and "inference compute" in low:
                        m = re.search(r'total="([\d.]+) GiB"', line)
                        if m:
                            found = float(m.group(1))
        except OSError:
            continue
    return found


@functools.lru_cache(maxsize=1)
def read_gpu_limit() -> tuple:
    """(GPU limit in GiB, where it came from). Read once per run; raises SystemExit if unreadable."""
    limit = _metal_limit_bytes()
    if limit:
        return limit / GB, "read from macOS (Metal), the value Ollama uses"
    logged = _ollama_log_limit_gb()
    if logged:
        return logged, "read from Ollama's log (Metal), the value Ollama uses"
    raise SystemExit(GPU_LIMIT_HELP)


def detect(bandwidth_override: Optional[float] = None) -> MacHardware:
    if platform.system() != "Darwin":
        raise SystemExit("This script requires macOS.")
    if platform.machine() != "arm64":
        print("Apple Silicon was not detected. GPU estimates may not apply.")

    chip = sh(["sysctl", "-n", "machdep.cpu.brand_string"]) or "Unknown"
    total = int(sh(["sysctl", "-n", "hw.memsize"]) or 0) / GB

    wired_mb = int(sh(["sysctl", "-n", "iogpu.wired_limit_mb"]) or 0)
    custom = wired_mb > 0
    gpu_limit, source = read_gpu_limit()

    bw = bandwidth_override
    if bw is None:
        bw = next((float(v) for k, v in BANDWIDTH if re.search(rf"\b{k}\b", chip)), None)

    return MacHardware(chip, total, available_ram_gb(total), gpu_limit, custom, bw, source)


def report(hw: MacHardware, overhead_gb: float, kv_reserve_gb: float, runner: str = "llamacpp") -> None:
    usable = hw.gpu_limit_gb
    budget = usable - overhead_gb - kv_reserve_gb

    source = hw.gpu_limit_source
    print(f"Chip: {hw.chip}")
    print(f"Unified memory: {hw.ram_total_gb:.0f} GiB (currently available: {hw.ram_available_gb:.1f} GiB)")
    print(f"GPU memory limit: {usable:.1f} GiB ({source})")
    bandwidth = f"{hw.bandwidth_gbs:g} GB/s" if hw.bandwidth_gbs is not None else "unknown"
    print(f"Memory bandwidth: {bandwidth}")
    print(f"Weight budget ({runner}): {max(0, budget):.1f} GiB "
          f"(runtime overhead: {overhead_gb:g} GiB, KV cache reserve: {kv_reserve_gb:g} GiB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runner", choices=RUNNER_RESERVES, default="llamacpp", help="Select the runner (default: llamacpp)")
    ap.add_argument("--overhead", type=float, help="Runtime overhead in GiB")
    ap.add_argument("--kv-reserve", type=float, help="Memory reserved for the KV cache in GiB")
    ap.add_argument("--bandwidth", type=float, default=None, help="Override memory bandwidth in GB/s")
    a = ap.parse_args()
    overhead, kv_reserve = RUNNER_RESERVES[a.runner]
    report(detect(a.bandwidth),
           overhead if a.overhead is None else a.overhead,
           kv_reserve if a.kv_reserve is None else a.kv_reserve,
           a.runner)
