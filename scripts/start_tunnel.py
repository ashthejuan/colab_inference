#!/usr/bin/env python3
"""Start or stop a Cloudflare Quick Tunnel to the local llama-server."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import requests

PID_FILE = Path("/tmp/cloudflared.pid")
LOG_FILE = Path("/tmp/cloudflared.log")
CLOUDFLARED_BIN = Path("/usr/local/bin/cloudflared")
CLOUDFLARED_URL = (
    "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
)
TRYCF_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")


def stop_existing_tunnel(pid_file: Path = PID_FILE) -> None:
    """Stop any previously started cloudflared tunnel process."""
    if pid_file.is_file():
        try:
            pid = int(pid_file.read_text().strip())
            os.kill(pid, signal.SIGTERM)
            time.sleep(0.5)
        except (ValueError, ProcessLookupError):
            pass
        pid_file.unlink(missing_ok=True)
    subprocess.run(["pkill", "-f", "cloudflared tunnel"], check=False, stderr=subprocess.DEVNULL)


def ensure_cloudflared() -> str:
    """Ensure cloudflared binary is installed and executable."""
    existing = shutil.which("cloudflared")
    if existing:
        return existing

    print("Installing cloudflared...")
    subprocess.run(
        ["curl", "-fsSL", "--retry", "3", CLOUDFLARED_URL, "-o", str(CLOUDFLARED_BIN)],
        check=True,
    )
    CLOUDFLARED_BIN.chmod(0o755)
    return str(CLOUDFLARED_BIN)


def parse_tunnel_url(log_text: str) -> str | None:
    match = TRYCF_RE.search(log_text)
    return match.group(0) if match else None


def tail_file(path: Path, lines: int = 40) -> str:
    if not path.is_file():
        return "(log file not found)"
    return "\n".join(path.read_text(errors="replace").splitlines()[-lines:])


def main() -> int:
    parser = argparse.ArgumentParser(description="Start or stop Cloudflare Quick Tunnel for llama-server.")
    parser.add_argument("--stop", action="store_true", help="Stop running cloudflared tunnel.")
    parser.add_argument("--host", default=os.environ.get("SERVER_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("SERVER_PORT", "8000")))
    parser.add_argument(
        "--protocol",
        default=os.environ.get("CF_PROTOCOL", "http2"),
        help="cloudflared transport protocol (http2 avoids Colab/GCP UDP QUIC stalls).",
    )
    parser.add_argument("--timeout", type=int, default=30, help="Seconds to wait for tunnel URL.")
    args = parser.parse_args()

    if args.stop:
        stop_existing_tunnel()
        print("Cloudflare tunnel stopped.")
        return 0

    # Verify local llama-server is reachable first
    local_health = f"http://{args.host}:{args.port}/health"
    try:
        r = requests.get(local_health, timeout=3)
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}")
    except Exception as exc:
        print(
            f"ERROR: Local llama-server is not responding at {local_health} ({exc}). "
            "Run Cell 4 (start_server.py) first.",
            file=sys.stderr,
        )
        return 1

    cf_bin = ensure_cloudflared()
    stop_existing_tunnel()

    cmd = [
        cf_bin,
        "tunnel",
        "--no-autoupdate",
        "--protocol",
        args.protocol,
        "--url",
        f"http://{args.host}:{args.port}",
    ]
    print(f"Starting Cloudflare Quick Tunnel ({args.protocol}) -> http://{args.host}:{args.port} ...")

    with LOG_FILE.open("w", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            close_fds=True,
            start_new_session=True,
        )
    PID_FILE.write_text(str(proc.pid), encoding="utf-8")

    url: str | None = None
    deadline = time.monotonic() + args.timeout
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            PID_FILE.unlink(missing_ok=True)
            print(f"ERROR: cloudflared exited prematurely (code {rc}). Log output:", file=sys.stderr)
            print(tail_file(LOG_FILE), file=sys.stderr)
            return 1
        if LOG_FILE.is_file():
            url = parse_tunnel_url(LOG_FILE.read_text(errors="replace"))
            if url:
                break
        time.sleep(0.5)

    if not url:
        print(
            f"ERROR: Timed out after {args.timeout}s waiting for trycloudflare.com URL. Log output:",
            file=sys.stderr,
        )
        print(tail_file(LOG_FILE), file=sys.stderr)
        return 1

    # Confirm the public tunnel actually routes through to /health (DNS propagation can take 2-5s)
    public_health = f"{url}/health"
    reachable = False
    for _ in range(15):
        try:
            resp = requests.get(public_health, timeout=5)
            if resp.status_code == 200:
                reachable = True
                break
        except requests.RequestException:
            pass
        time.sleep(1.0)

    print(f"Tunnel PID:      {proc.pid}")
    print(f"Public Base URL: {url}/v1")
    print(f"Tunnel Health:   {'OK (reachable)' if reachable else 'PENDING (DNS propagating; retry in 5s)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
