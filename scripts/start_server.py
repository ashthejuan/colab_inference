#!/usr/bin/env python3
"""Start/stop llama-server in the background with health polling and GPU offload verification."""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import requests

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from check_gpu import detect_gpu  # noqa: E402

PID_FILE = Path("/tmp/llama-server.pid")
LOG_FILE = Path("/tmp/llama-server.log")
META_FILE = Path("/tmp/llama-server-meta.json")


def stop_existing_server(pid_file: Path = PID_FILE) -> None:
    """Terminate any previously tracked llama-server process cleanly."""
    if not pid_file.is_file():
        return
    try:
        pid = int(pid_file.read_text().strip())
    except ValueError:
        pid_file.unlink(missing_ok=True)
        return

    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        pid_file.unlink(missing_ok=True)
        return

    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.25)
    else:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    pid_file.unlink(missing_ok=True)
    print(f"Stopped previous llama-server (PID {pid}).")


def is_port_in_use(host: str, port: int) -> bool:
    """Return True if host:port is already bound by another process."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
            return False
        except OSError:
            return True


def build_server_command(
    server_bin: str,
    model_path: str,
    alias: str,
    host: str = "127.0.0.1",
    port: int = 8000,
    n_gpu_layers: int = 999,
    ctx_size: int = 131072,
    parallel: int = 1,
    flash_attn: str = "on",
    kv_cache_type: str = "q8_0",
    cache_reuse: int = 256,
    cache_ram_mib: int = 8192,
    batch_size: int = 2048,
    ubatch_size: int = 512,
    jinja: bool = True,
    enable_thinking: bool = False,
    extra_args: str = "",
) -> list[str]:
    """Construct the llama-server CLI argument list."""
    cmd = [
        server_bin,
        "--model",
        model_path,
        "--alias",
        alias,
        "--host",
        host,
        "--port",
        str(port),
        "-ngl",
        str(n_gpu_layers),
        "-c",
        str(ctx_size),
        "-np",
        str(parallel),
        "-fa",
        flash_attn,
        "-ctk",
        kv_cache_type,
        "-ctv",
        kv_cache_type,
        "--cache-prompt",
        "--cache-reuse",
        str(cache_reuse),
        "--cache-ram",
        str(cache_ram_mib),
        "-b",
        str(batch_size),
        "-ub",
        str(ubatch_size),
    ]
    if jinja:
        cmd.append("--jinja")
    if not enable_thinking:
        cmd.extend(["--chat-template-kwargs", json.dumps({"enable_thinking": False})])
    if extra_args.strip():
        cmd.extend(shlex.split(extra_args))
    return cmd


def parse_gpu_offload_from_log(log_text: str) -> dict[str, Any]:
    """Inspect llama-server logs for CUDA layer offload confirmation."""
    offload_match = re.search(r"offloaded\s+(\d+)\s*/\s*(\d+)\s+layers\s+to\s+GPU", log_text)
    cuda_buf_match = re.search(r"CUDA0\s+model\s+buffer\s+size\s*=\s*([0-9.]+)\s*MiB", log_text)
    kv_buf_match = re.search(r"CUDA0\s+KV\s+buffer\s+size\s*=\s*([0-9.]+)\s*MiB", log_text)

    offloaded = int(offload_match.group(1)) if offload_match else None
    total = int(offload_match.group(2)) if offload_match else None

    return {
        "offloaded_layers": offloaded,
        "total_layers": total,
        "cuda_model_buffer_mib": float(cuda_buf_match.group(1)) if cuda_buf_match else None,
        "cuda_kv_buffer_mib": float(kv_buf_match.group(1)) if kv_buf_match else None,
        "cuda_detected": bool(
            (offloaded is not None and offloaded > 0) or cuda_buf_match is not None
        ),
    }


def tail_file(path: Path, lines: int = 50) -> str:
    if not path.is_file():
        return "(log file not found)"
    content = path.read_text(errors="replace").splitlines()
    return "\n".join(content[-lines:])


def get_server_version(server_bin: str) -> str:
    res = subprocess.run([server_bin, "--version"], capture_output=True, text=True)
    out = (res.stdout or res.stderr).strip().splitlines()
    return out[0] if out else "unknown"


def main() -> int:
    parser = argparse.ArgumentParser(description="Start or stop local llama-server on Colab GPU.")
    parser.add_argument("--stop", action="store_true", help="Stop running llama-server and exit.")
    parser.add_argument(
        "--model",
        default=os.environ.get("MODEL_PATH", "/content/models/Qwen_Qwen3.5-9B-Q4_K_M.gguf"),
    )
    parser.add_argument("--alias", default=os.environ.get("MODEL_ALIAS", "qwen3.5-9b"))
    parser.add_argument("--host", default=os.environ.get("SERVER_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("SERVER_PORT", "8000")))
    parser.add_argument("--n-gpu-layers", type=int, default=int(os.environ.get("N_GPU_LAYERS", "999")))
    parser.add_argument("--ctx-size", type=int, default=int(os.environ.get("CTX_SIZE", "131072")))
    parser.add_argument("--parallel", type=int, default=int(os.environ.get("PARALLEL_SLOTS", "1")))
    parser.add_argument("--flash-attn", default=os.environ.get("FLASH_ATTN", "on"))
    parser.add_argument("--kv-cache-type", default=os.environ.get("KV_CACHE_TYPE", "auto"))
    parser.add_argument("--cache-reuse", type=int, default=int(os.environ.get("CACHE_REUSE", "256")))
    parser.add_argument("--cache-ram", type=int, default=int(os.environ.get("CACHE_RAM_MIB", "8192")))
    parser.add_argument("--batch-size", type=int, default=int(os.environ.get("BATCH_SIZE", "2048")))
    parser.add_argument("--ubatch-size", type=int, default=int(os.environ.get("UBATCH_SIZE", "512")))
    parser.add_argument("--no-jinja", action="store_true", help="Disable --jinja chat templates.")
    parser.add_argument(
        "--enable-thinking",
        action="store_true",
        default=os.environ.get("ENABLE_THINKING", "0").lower() in ("1", "true", "yes"),
        help="Enable reasoning/thinking tokens (off by default for faster interactive responses).",
    )
    parser.add_argument("--extra-args", default=os.environ.get("EXTRA_ARGS", ""))
    parser.add_argument("--timeout", type=int, default=int(os.environ.get("STARTUP_TIMEOUT", "180")))
    parser.add_argument("--server-bin", default=os.environ.get("LLAMA_SERVER_BIN", "llama-server"))
    args = parser.parse_args()

    if args.stop:
        stop_existing_server()
        return 0

    server_bin = shutil.which(args.server_bin) or (args.server_bin if Path(args.server_bin).is_file() else None)
    if not server_bin:
        print(
            f"ERROR: {args.server_bin!r} not found. Run scripts/install_llama_cpp.sh first.",
            file=sys.stderr,
        )
        return 1

    model_path = Path(args.model)
    if not model_path.is_file():
        print(f"ERROR: Model file not found: {model_path}", file=sys.stderr)
        return 1

    try:
        gpu_info = detect_gpu()
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    kv_type = gpu_info["recommended_kv_cache_type"] if args.kv_cache_type == "auto" else args.kv_cache_type

    # Idempotent restart
    stop_existing_server()

    if is_port_in_use(args.host, args.port):
        print(
            f"ERROR: {args.host}:{args.port} is already in use by another process "
            "(e.g., Colab uses port 8080 internally). Choose a free port via --port or SERVER_PORT (e.g., 8000).",
            file=sys.stderr,
        )
        return 1

    cmd = build_server_command(
        server_bin=server_bin,
        model_path=str(model_path),
        alias=args.alias,
        host=args.host,
        port=args.port,
        n_gpu_layers=args.n_gpu_layers,
        ctx_size=args.ctx_size,
        parallel=args.parallel,
        flash_attn=args.flash_attn,
        kv_cache_type=kv_type,
        cache_reuse=args.cache_reuse,
        cache_ram_mib=args.cache_ram,
        batch_size=args.batch_size,
        ubatch_size=args.ubatch_size,
        jinja=not args.no_jinja,
        enable_thinking=args.enable_thinking,
        extra_args=args.extra_args,
    )

    env = os.environ.copy()
    env.setdefault("CUDA_CACHE_MAXSIZE", "2147483648")

    print("=== Starting llama-server ===")
    print("Command:", " ".join(shlex.quote(c) for c in cmd))
    print(f"Log file: {LOG_FILE}")

    with LOG_FILE.open("w", encoding="utf-8") as log_fh:
        t0 = time.monotonic()
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            close_fds=True,
            start_new_session=True,
        )
    PID_FILE.write_text(str(proc.pid), encoding="utf-8")

    health_url = f"http://{args.host}:{args.port}/health"
    deadline = t0 + args.timeout
    ready = False

    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            PID_FILE.unlink(missing_ok=True)
            print(f"ERROR: llama-server exited prematurely (code {rc}). Last 50 log lines:", file=sys.stderr)
            print(tail_file(LOG_FILE, 50), file=sys.stderr)
            return 1

        try:
            resp = requests.get(health_url, timeout=2.0)
            if resp.status_code == 200:
                ready = True
                break
        except requests.RequestException:
            pass
        time.sleep(1.5)

    if not ready:
        stop_existing_server()
        print(
            f"ERROR: Timed out after {args.timeout}s waiting for {health_url}. Last 50 log lines:",
            file=sys.stderr,
        )
        print(tail_file(LOG_FILE, 50), file=sys.stderr)
        return 1

    load_time_s = round(time.monotonic() - t0, 2)
    log_text = LOG_FILE.read_text(errors="replace")
    offload = parse_gpu_offload_from_log(log_text)
    gpu_after = detect_gpu()
    vram_delta_mib = gpu_after["memory_used_mib"] - gpu_info["memory_used_mib"]
    offload["vram_delta_mib"] = vram_delta_mib

    # Confirm CUDA offload via either llama-server log lines or real nvidia-smi VRAM allocation
    # (newer llama.cpp builds omit per-layer offload lines at default verbosity=3).
    gpu_confirmed = offload["cuda_detected"] or vram_delta_mib >= 512
    offload["cuda_detected"] = gpu_confirmed

    if args.n_gpu_layers > 0 and not gpu_confirmed:
        stop_existing_server()
        print(
            f"ERROR: llama-server started, but neither logs nor nvidia-smi VRAM delta "
            f"(+{vram_delta_mib} MiB) confirm CUDA GPU offload (silent CPU fallback blocked). "
            "Last 50 log lines:",
            file=sys.stderr,
        )
        print(tail_file(LOG_FILE, 50), file=sys.stderr)
        return 1

    meta = {
        "pid": proc.pid,
        "base_url": f"http://{args.host}:{args.port}/v1",
        "health_url": health_url,
        "model_alias": args.alias,
        "model_path": str(model_path),
        "model_size_gb": round(model_path.stat().st_size / 1e9, 2),
        "ctx_size": args.ctx_size,
        "kv_cache_type": kv_type,
        "cache_reuse": args.cache_reuse,
        "cache_ram_mib": args.cache_ram,
        "load_time_s": load_time_s,
        "offload": offload,
        "gpu_after_load": gpu_after,
        "llama_server_version": get_server_version(server_bin),
    }
    META_FILE.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    offload_str = (
        f"{offload['offloaded_layers']}/{offload['total_layers']} layers"
        if offload["offloaded_layers"] is not None
        else f"CUDA active (+{vram_delta_mib} MiB VRAM)"
    )
    print(f"llama-server READY in {load_time_s}s (PID {proc.pid})")
    print(f"GPU Offload: {offload_str} | VRAM used: {gpu_after['memory_used_mib']} / {gpu_after['memory_total_mib']} MiB")
    print(f"OpenAI Base URL: {meta['base_url']} | Model ID: {meta['model_alias']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
