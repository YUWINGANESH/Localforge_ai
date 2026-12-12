"""Local hardware detection used to explain and recommend model choices.

A 7B Q4 model is ~4.7 GB of weights; on a 4 GB GPU Ollama must offload most of
the layers to the CPU, which typically drops generation from ~70 tok/s to ~6
tok/s. These helpers make that trade-off visible instead of silent.
"""
import ctypes
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from functools import lru_cache


@lru_cache(maxsize=1)
def detect_vram_gb() -> float | None:
    """Return total GPU VRAM in GB, or None when no NVIDIA GPU can be queried."""
    if shutil.which("nvidia-smi") is None:
        return None

    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=4,
            creationflags=creationflags,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    if result.returncode != 0:
        return None

    totals: list[float] = []
    for line in result.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            totals.append(float(line) / 1024.0)  # MiB -> GiB
        except ValueError:
            continue

    return round(max(totals), 2) if totals else None


@lru_cache(maxsize=1)
def detect_ram_gb() -> float | None:
    """Return total system RAM in GB, or None when it cannot be determined."""
    if sys.platform == "win32":
        try:
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = MEMORYSTATUSEX()
            status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return round(status.ullTotalPhys / (1024**3), 2)
        except Exception:
            return None
        return None

    try:
        pages = os.sysconf("SC_PAGE_SIZE")
        total = os.sysconf("SC_PHYS_PAGES")
        return round(pages * total / (1024**3), 2)
    except (ValueError, OSError, AttributeError):
        return None


@dataclass(frozen=True)
class ModelFit:
    """How an installed model is expected to run on this machine."""

    placement: str  # "gpu" | "hybrid" | "cpu" | "unknown"
    expected_speed: str  # "fast" | "moderate" | "slow" | "unknown"
    reason: str

    @property
    def rank(self) -> int:
        return {"gpu": 3, "hybrid": 2, "cpu": 1}.get(self.placement, 0)


# Reserve VRAM for the desktop compositor, compute buffers and the KV cache.
VRAM_RESERVE_GB = 0.7
HYBRID_RAM_SHARE = 0.4


def assess_fit(size_bytes: int | None, vram_gb: float | None, ram_gb: float | None) -> ModelFit:
    """Classify whether a model's weights fit fully in VRAM, partially, or not at all."""
    if not size_bytes or not vram_gb:
        return ModelFit("unknown", "unknown", "GPU memory could not be detected.")

    weights_gb = size_bytes / (1024**3)
    gpu_budget = max(0.0, vram_gb - VRAM_RESERVE_GB)

    if weights_gb <= gpu_budget:
        return ModelFit(
            "gpu",
            "fast",
            f"{weights_gb:.1f} GB of weights fit inside {vram_gb:.1f} GB VRAM "
            f"({gpu_budget:.1f} GB usable after reserving headroom).",
        )

    hybrid_limit = vram_gb + (ram_gb or 0.0) * HYBRID_RAM_SHARE
    if ram_gb and weights_gb <= hybrid_limit:
        return ModelFit(
            "hybrid",
            "moderate",
            f"{weights_gb:.1f} GB exceeds the {gpu_budget:.1f} GB GPU budget, so some layers "
            "run on the CPU. Expect a large slowdown.",
        )

    return ModelFit(
        "cpu",
        "slow",
        f"{weights_gb:.1f} GB is far beyond {vram_gb:.1f} GB VRAM and will mostly run on CPU.",
    )
