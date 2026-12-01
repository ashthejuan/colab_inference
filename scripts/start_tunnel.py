#!/usr/bin/env python3
"""Start or stop a public HTTPS tunnel to local llama-server.

Supports:
  1. Named Cloudflare Tunnel (when CLOUDFLARE_TUNNEL_TOKEN is set — zero 429s, static URL)
  2. Cloudflare Quick Tunnel (trycloudflare.com — free, no account; can 429 on shared Colab IPs)
  3. localhost.run SSH tunnel (automatic fallback on 429 — free, no account, *.lhr.life URL)
"""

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

PID_FILE = Path("/tmp/tunnel.pid")
LOG_FILE = Path("/tmp/tunnel.log")
CLOUDFLARED_BIN = Path("/usr/local/bin/cloudflared")
CLOUDFLARED_URL = (
    "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
)
TRYCF_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")
LHR_RE = re.compile(r"https://[a-z0-9-]+\.lhr\.life")


def stop_existing_tunnel(pid_file: Path = PID_FILE) -> None:
    """Stop any previously started tunnel process."""
    if pid_file.is_file():
        try:
            pid = int(pid_file.read_text().strip())
            os.kill(pid, signal.SIGTERM)
            time.sleep(0.5)
        except (ValueError, ProcessLookupError):
            pass
        pid_file.unlink(missing_ok=True)
    subprocess.run(["pkill", "-f", "cloudflared tunnel"], check=False, stderr=subprocess.DEVNULL)
    subprocess.run(["pkill", "-f", "nokey@localhost.run"], check=False, stderr=subprocess.DEVNULL)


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
    for pattern in (TRYCF_RE, LHR_RE):
        match = pattern.search(log_text)
        if match:
            return match.group(0)
    return None


def tail_file(path: Path, lines: int = 40) -> str:
    if not path.is_file():
        return "(log file not found)"
    return "\n".join(path.read_text(errors="replace").splitlines()[-lines:])


def start_named_cloudflare(token: str, protocol: str) -> tuple[int, str | None]:
    cf_bin = ensure_cloudflared()
    cmd = [cf_bin, "tunnel", "--no-autoupdate", "--protocol", protocol, "run", "--token", token]
    print(f"Starting Named Cloudflare Tunnel ({protocol})...")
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
    time.sleep(3.0)
    if proc.poll() is not None:
        raise RuntimeError(f"Named Cloudflare tunnel exited (code {proc.returncode}):\n{tail_file(LOG_FILE)}")
    return proc.pid, os.environ.get("CLOUDFLARE_TUNNEL_URL") or None


def start_quick_cloudflare(host: str, port: int, protocol: str, timeout: int) -> tuple[int, str]:
    cf_bin = ensure_cloudflared()
    cmd = [
        cf_bin,
        "tunnel",
        "--no-autoupdate",
        "--protocol",
        protocol,
        "--url",
        f"http://{host}:{port}",
    ]
    print(f"Starting Cloudflare Quick Tunnel ({protocol}) -> http://{host}:{port} ...")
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

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            PID_FILE.unlink(missing_ok=True)
            log_out = tail_file(LOG_FILE)
            if "429" in log_out:
                raise RuntimeError("CF_429")
            raise RuntimeError(f"cloudflared exited (code {rc}):\n{log_out}")
        if LOG_FILE.is_file():
            url = parse_tunnel_url(LOG_FILE.read_text(errors="replace"))
            if url:
                return proc.pid, url
        time.sleep(0.5)

    stop_existing_tunnel()
    raise RuntimeError(f"Timed out waiting for trycloudflare.com URL:\n{tail_file(LOG_FILE)}")


def start_localhost_run(host: str, port: int, timeout: int) -> tuple[int, str]:
    if not shutil.which("ssh"):
        raise RuntimeError("ssh client not found; cannot start localhost.run fallback tunnel.")

    cmd = [
        "ssh",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "UserKnownHostsFile=/dev/null",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ExitOnForwardFailure=yes",
        "-N",
        "-T",
        "-R",
        f"80:{host}:{port}",
        "nokey@localhost.run",
    ]
    # Note: localhost.run prints the URL on stdout when a PTY or non--N session is used;
    # omit -N so localhost.run prints the assigned https://*.lhr.life banner.
    cmd.remove("-N")

    print(f"Starting localhost.run HTTPS tunnel -> http://{host}:{port} ...")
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

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            PID_FILE.unlink(missing_ok=True)
            raise RuntimeError(f"localhost.run ssh exited (code {rc}):\n{tail_file(LOG_FILE)}")
        if LOG_FILE.is_file():
            url = parse_tunnel_url(LOG_FILE.read_text(errors="replace"))
            if url:
                return proc.pid, url
        time.sleep(0.5)

    stop_existing_tunnel()
    raise RuntimeError(f"Timed out waiting for localhost.run URL:\n{tail_file(LOG_FILE)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Start or stop public HTTPS tunnel for llama-server.")
    parser.add_argument("--stop", action="store_true", help="Stop running tunnel.")
    parser.add_argument("--host", default=os.environ.get("SERVER_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("SERVER_PORT", "8000")))
    parser.add_argument(
        "--provider",
        choices=("auto", "cloudflare", "localhost.run"),
        default=os.environ.get("TUNNEL_PROVIDER", "auto"),
    )
    parser.add_argument("--protocol", default=os.environ.get("CF_PROTOCOL", "http2"))
    parser.add_argument("--timeout", type=int, default=25)
    args = parser.parse_args()

    if args.stop:
        stop_existing_tunnel()
        print("Tunnel stopped.")
        return 0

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

    stop_existing_tunnel()
    cf_token = os.environ.get("CLOUDFLARE_TUNNEL_TOKEN") or ""

    pid: int
    url: str | None = None
    try:
        if cf_token and args.provider in ("auto", "cloudflare"):
            pid, url = start_named_cloudflare(cf_token, args.protocol)
        elif args.provider == "localhost.run":
            pid, url = start_localhost_run(args.host, args.port, args.timeout)
        else:
            try:
                pid, url = start_quick_cloudflare(args.host, args.port, args.protocol, args.timeout)
            except RuntimeError as exc:
                if str(exc) == "CF_429" and args.provider == "auto":
                    print(
                        "WARNING: Cloudflare Quick Tunnel returned HTTP 429 (shared Colab IP rate-limited). "
                        "Falling back to localhost.run..."
                    )
                    pid, url = start_localhost_run(args.host, args.port, args.timeout)
                else:
                    raise
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if url:
        reachable = False
        for _ in range(15):
            try:
                resp = requests.get(f"{url}/health", timeout=5)
                if resp.status_code == 200:
                    reachable = True
                    break
            except requests.RequestException:
                pass
            time.sleep(1.0)
        print(f"Tunnel PID:      {pid}")
        print(f"Public Base URL: {url}/v1")
        print(f"Tunnel Health:   {'OK (reachable)' if reachable else 'PENDING (DNS propagating; retry in 5s)'}")
    else:
        print(f"Tunnel PID:      {pid}")
        print("Named Cloudflare Tunnel is running (use your configured Cloudflare hostname + /v1).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
