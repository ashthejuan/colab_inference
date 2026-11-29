#!/usr/bin/env python3
"""Download a pinned Hugging Face GGUF model with 128K-aware VRAM preflight."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

# Enable Rust-based hf_transfer before importing huggingface_hub
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from check_gpu import detect_gpu  # noqa: E402

DEFAULT_REPO_ID = "bartowski/Qwen_Qwen3.5-9B-GGUF"
DEFAULT_FILENAME = "Qwen_Qwen3.5-9B-Q4_K_M.gguf"
DEFAULT_REVISION = "main"
DEFAULT_LOCAL_DIR = "/content/models"
DEFAULT_CTX_SIZE = 131072

# Approximate bytes per KV element for llama.cpp cache types
KV_BYTES_PER_ELEM: dict[str, float] = {
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 1.0625,
    "q4_0": 0.5625,
    "q4_1": 0.625,
}


def infer_kv_elements_per_token(repo_id: str, filename: str) -> int:
    """Estimate 2 * n_layers * n_kv_heads * head_dim for common 6-10B models."""
    ident = f"{repo_id}/{filename}".lower()
    if "qwen3.5-9b" in ident or "qwen2.5-7b" in ident:
        # Qwen3.5-9B (32 layers, 4 KV heads, 128 head_dim) / Qwen2.5-7B (28 layers, 4 KV heads)
        # Note: Qwen3.5-9B hybrid attention uses even less full-attention KV; 32768 is a safe upper bound.
        return 32768
    if "llama-3.1-8b" in ident or "llama-3-8b" in ident or "ministral" in ident:
        # 32 layers, 8 KV heads, 128 head_dim -> 65,536 elements/token
        return 65536
    if "qwen3-8b" in ident:
        # 36 layers, 8 KV heads, 128 head_dim -> 73,728 elements/token
        return 73728
    # Conservative default for 6-10B GQA models
    return 49152


def estimate_vram_mib(
    model_size_bytes: int,
    ctx_size: int,
    kv_cache_type: str,
    repo_id: str = "",
    filename: str = "",
    compute_overhead_mib: int = 1024,
) -> dict[str, float]:
    """Estimate total VRAM (MiB) required for weights + KV cache + compute buffers."""
    kv_key = kv_cache_type.lower()
    if kv_key not in KV_BYTES_PER_ELEM:
        raise ValueError(
            f"Unsupported kv_cache_type {kv_cache_type!r}. "
            f"Supported: {', '.join(sorted(KV_BYTES_PER_ELEM))}"
        )

    model_mib = model_size_bytes / (1024 * 1024)
    kv_elems_per_tok = infer_kv_elements_per_token(repo_id, filename)
    kv_bytes = ctx_size * kv_elems_per_tok * KV_BYTES_PER_ELEM[kv_key]
    kv_mib = kv_bytes / (1024 * 1024)
    total_mib = model_mib + kv_mib + compute_overhead_mib

    return {
        "model_mib": round(model_mib, 1),
        "estimated_kv_mib": round(kv_mib, 1),
        "compute_overhead_mib": float(compute_overhead_mib),
        "estimated_total_mib": round(total_mib, 1),
    }


def fetch_remote_file_size(
    repo_id: str,
    filename: str,
    revision: str,
    token: str | None,
) -> int | None:
    """Query Hugging Face Hub API for file size in bytes before downloading."""
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    paths_info = api.get_paths_info(
        repo_id=repo_id,
        paths=[filename],
        revision=revision,
        repo_type="model",
    )
    if not paths_info:
        raise FileNotFoundError(
            f"File {filename!r} not found in Hugging Face repo {repo_id!r} (revision {revision!r})."
        )
    return getattr(paths_info[0], "size", None)


def main() -> int:
    parser = argparse.ArgumentParser(description="Download a GGUF model from Hugging Face.")
    parser.add_argument("--repo-id", default=os.environ.get("HF_REPO_ID", DEFAULT_REPO_ID))
    parser.add_argument("--filename", default=os.environ.get("HF_FILENAME", DEFAULT_FILENAME))
    parser.add_argument("--revision", default=os.environ.get("HF_REVISION", DEFAULT_REVISION))
    parser.add_argument("--local-dir", default=os.environ.get("LOCAL_MODEL_DIR", DEFAULT_LOCAL_DIR))
    parser.add_argument("--cache-dir", default=os.environ.get("DRIVE_CACHE_DIR", ""))
    parser.add_argument("--ctx-size", type=int, default=int(os.environ.get("CTX_SIZE", DEFAULT_CTX_SIZE)))
    parser.add_argument(
        "--kv-cache-type",
        default=os.environ.get("KV_CACHE_TYPE", "auto"),
        help="KV cache quantization type: auto, q8_0, q4_0, f16.",
    )
    parser.add_argument("--skip-vram-check", action="store_true", help="Skip GPU VRAM preflight.")
    parser.add_argument("--force", action="store_true", help="Proceed even if VRAM estimate exceeds free VRAM.")
    parser.add_argument("--json", action="store_true", help="Print result metadata as JSON.")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN") or None
    local_dir = Path(args.local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    local_path = local_dir / Path(args.filename).name
    cache_path = Path(args.cache_dir) / Path(args.filename).name if args.cache_dir else None

    # Resolve GPU info & auto KV cache type
    gpu_info: dict[str, Any] | None = None
    kv_type = args.kv_cache_type
    if not args.skip_vram_check:
        try:
            gpu_info = detect_gpu()
        except RuntimeError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        if kv_type == "auto":
            kv_type = gpu_info["recommended_kv_cache_type"]
    elif kv_type == "auto":
        kv_type = "q8_0"

    # Determine file size for VRAM preflight
    file_size_bytes: int | None = None
    if local_path.is_file():
        file_size_bytes = local_path.stat().st_size
    elif cache_path and cache_path.is_file():
        file_size_bytes = cache_path.stat().st_size
    else:
        try:
            file_size_bytes = fetch_remote_file_size(args.repo_id, args.filename, args.revision, token)
        except Exception as exc:
            print(f"ERROR: Could not inspect {args.repo_id}/{args.filename}: {exc}", file=sys.stderr)
            return 1

    vram_est: dict[str, float] | None = None
    if gpu_info and file_size_bytes is not None:
        vram_est = estimate_vram_mib(
            model_size_bytes=file_size_bytes,
            ctx_size=args.ctx_size,
            kv_cache_type=kv_type,
            repo_id=args.repo_id,
            filename=args.filename,
        )
        free_mib = gpu_info["memory_free_mib"]
        if not args.json:
            print("=== VRAM Preflight (128K-Aware) ===")
            print(
                f"Model: {vram_est['model_mib']:.0f} MiB | "
                f"Est. KV ({args.ctx_size} ctx, {kv_type}): {vram_est['estimated_kv_mib']:.0f} MiB | "
                f"Buffer: {vram_est['compute_overhead_mib']:.0f} MiB"
            )
            print(
                f"Estimated Total: {vram_est['estimated_total_mib']:.0f} MiB "
                f"vs Free VRAM: {free_mib} MiB ({gpu_info['name']})"
            )

        if vram_est["estimated_total_mib"] > free_mib:
            msg = (
                f"Estimated VRAM ({vram_est['estimated_total_mib']:.0f} MiB) exceeds available GPU VRAM "
                f"({free_mib} MiB on {gpu_info['name']}). "
                "Remediation: try --kv-cache-type q4_0, a smaller quant, or a lower --ctx-size "
                "(or pass --force to override)."
            )
            if not args.force:
                print(f"ERROR: {msg}", file=sys.stderr)
                return 2
            print(f"WARNING: {msg}", file=sys.stderr)

    # Stage from local SSD, optional Drive cache, or Hugging Face Hub
    source = "local"
    if local_path.is_file():
        if not args.json:
            print(f"Model already present on local SSD: {local_path}")
    elif cache_path and cache_path.is_file():
        source = "drive_cache"
        if not args.json:
            print(f"Copying cached model from {cache_path} to fast local SSD {local_path}...")
        shutil.copy2(cache_path, local_path)
    else:
        source = "huggingface"
        if not args.json:
            print(f"Downloading {args.repo_id} / {args.filename} (rev: {args.revision})...")
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            repo_id=args.repo_id,
            filename=args.filename,
            revision=args.revision,
            local_dir=str(local_dir),
            token=token,
        )
        downloaded_path = Path(downloaded)
        if downloaded_path.resolve() != local_path.resolve():
            shutil.copy2(downloaded_path, local_path)

        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            if not args.json:
                print(f"Saving copy to persistent cache: {cache_path}...")
            shutil.copy2(local_path, cache_path)

    final_size = local_path.stat().st_size
    result = {
        "repo_id": args.repo_id,
        "filename": args.filename,
        "revision": args.revision,
        "local_path": str(local_path),
        "size_bytes": final_size,
        "size_gb": round(final_size / 1e9, 2),
        "source": source,
        "ctx_size": args.ctx_size,
        "kv_cache_type": kv_type,
        "vram_estimate": vram_est,
    }

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"Ready: {result['local_path']} ({result['size_gb']} GB, source={source})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
