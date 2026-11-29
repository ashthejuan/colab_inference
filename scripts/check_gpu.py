#!/usr/bin/env python3
"""GPU & CUDA preflight check for Google Colab llama.cpp inference."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from typing import Any


def parse_nvidia_smi_csv(csv_output: str) -> dict[str, Any]:
    """Parse first GPU row from nvidia-smi CSV output."""
    lines = [line.strip() for line in csv_output.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError("nvidia-smi returned no GPU entries.")

    parts = [p.strip() for p in lines[0].split(",")]
    if len(parts) < 6:
        raise RuntimeError(f"Unexpected nvidia-smi CSV format: {lines[0]!r}")

    name, mem_total, mem_free, mem_used, compute_cap, driver_version = parts[:6]
    cuda_arch = compute_cap.replace(".", "")
    if not cuda_arch.isdigit():
        raise RuntimeError(f"Invalid compute capability: {compute_cap!r}")

    total_mib = int(float(mem_total))
    free_mib = int(float(mem_free))
    used_mib = int(float(mem_used))

    # For >=128K context on 8-9B Q4_K_M models, T4 (16 GB) benefits from q4_0 KV cache;
    # L4 (24 GB) and A100 (40/80 GB) fit q8_0 KV cache comfortably.
    recommended_kv = "q4_0" if total_mib <= 17000 else "q8_0"

    return {
        "name": name,
        "memory_total_mib": total_mib,
        "memory_free_mib": free_mib,
        "memory_used_mib": used_mib,
        "compute_cap": compute_cap,
        "cuda_arch": cuda_arch,
        "driver_version": driver_version,
        "recommended_kv_cache_type": recommended_kv,
    }


def parse_driver_cuda_version(smi_header_output: str) -> str | None:
    """Extract driver-supported CUDA version from standard nvidia-smi output."""
    match = re.search(r"CUDA Version:\s*([0-9]+\.[0-9]+)", smi_header_output)
    return match.group(1) if match else None


def parse_nvcc_version(nvcc_output: str) -> str | None:
    """Extract CUDA toolkit version from nvcc --version output."""
    match = re.search(r"release\s+([0-9]+\.[0-9]+)", nvcc_output)
    return match.group(1) if match else None


def detect_gpu() -> dict[str, Any]:
    """Run nvidia-smi and nvcc to inspect the attached CUDA GPU."""
    if not shutil.which("nvidia-smi"):
        raise RuntimeError(
            "nvidia-smi not found. No NVIDIA GPU is attached. "
            "In Google Colab, go to Runtime -> Change runtime type -> select a GPU (T4, L4, or A100)."
        )

    csv_cmd = [
        "nvidia-smi",
        "--query-gpu=name,memory.total,memory.free,memory.used,compute_cap,driver_version",
        "--format=csv,noheader,nounits",
    ]
    res = subprocess.run(csv_cmd, capture_output=True, text=True)
    if res.returncode != 0 or not res.stdout.strip():
        err = (res.stderr or res.stdout).strip()
        raise RuntimeError(f"Failed to query GPU via nvidia-smi: {err}")

    info = parse_nvidia_smi_csv(res.stdout)

    header_res = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
    info["driver_cuda_version"] = (
        parse_driver_cuda_version(header_res.stdout) if header_res.returncode == 0 else None
    )

    nvcc_ver = None
    if shutil.which("nvcc"):
        nvcc_res = subprocess.run(["nvcc", "--version"], capture_output=True, text=True)
        if nvcc_res.returncode == 0:
            nvcc_ver = parse_nvcc_version(nvcc_res.stdout)
    info["nvcc_cuda_version"] = nvcc_ver
    return info


def main() -> int:
    parser = argparse.ArgumentParser(description="Check Colab CUDA GPU availability and specs.")
    parser.add_argument("--json", action="store_true", help="Output GPU metadata as JSON.")
    args = parser.parse_args()

    try:
        info = detect_gpu()
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(info, indent=2))
    else:
        print("=== GPU Preflight Check ===")
        print(f"GPU:                {info['name']}")
        print(
            f"VRAM:               {info['memory_free_mib']} MiB free / "
            f"{info['memory_total_mib']} MiB total ({info['memory_used_mib']} MiB used)"
        )
        print(f"Compute Capability: {info['compute_cap']} (sm_{info['cuda_arch']})")
        print(f"Driver Version:     {info['driver_version']}")
        print(f"Driver CUDA:        {info['driver_cuda_version'] or 'unknown'}")
        print(f"NVCC Toolkit:       {info['nvcc_cuda_version'] or 'not installed'}")
        print(f"Recommended KV:     {info['recommended_kv_cache_type']} (for 128K context)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
