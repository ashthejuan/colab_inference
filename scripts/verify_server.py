#!/usr/bin/env python3
"""Verify local llama-server OpenAI endpoints, SSE streaming, prompt caching, and baseline speed."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import requests

META_FILE = Path("/tmp/llama-server-meta.json")


def check_health(base_root: str) -> dict[str, Any]:
    resp = requests.get(f"{base_root}/health", timeout=10)
    if resp.status_code != 200:
        raise RuntimeError(f"GET /health failed: HTTP {resp.status_code} - {resp.text}")
    data = resp.json()
    if data.get("status") != "ok":
        raise RuntimeError(f"Unexpected /health payload: {data}")
    return data


def check_models(base_root: str, expected_alias: str) -> list[str]:
    resp = requests.get(f"{base_root}/v1/models", timeout=10)
    if resp.status_code != 200:
        raise RuntimeError(f"GET /v1/models failed: HTTP {resp.status_code} - {resp.text}")
    data = resp.json()
    ids = [item.get("id", "") for item in data.get("data", [])]
    if expected_alias and expected_alias not in ids:
        raise RuntimeError(f"Expected model alias {expected_alias!r} not found in /v1/models: {ids}")
    return ids


def check_sync_chat(base_root: str, model: str) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a concise assistant."},
            {"role": "user", "content": "Reply with exactly: PONG"},
        ],
        "temperature": 0.0,
        "max_tokens": 32,
        "stream": False,
    }
    t0 = time.monotonic()
    # Allow up to 300s on the first request for one-time CUDA PTX JIT compilation (e.g., on Tesla T4).
    resp = requests.post(f"{base_root}/v1/chat/completions", json=payload, timeout=300)
    elapsed_ms = round((time.monotonic() - t0) * 1000, 1)
    if resp.status_code != 200:
        raise RuntimeError(f"Sync chat failed: HTTP {resp.status_code} - {resp.text}")
    data = resp.json()
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"Sync chat returned no choices: {data}")
    msg = choices[0].get("message") or {}
    text = (msg.get("content") or msg.get("reasoning_content") or "").strip()
    if not text:
        raise RuntimeError(f"Sync chat returned empty assistant content: {msg}")
    return {
        "elapsed_ms": elapsed_ms,
        "preview": text[:80],
        "usage": data.get("usage") or {},
        "timings": data.get("timings") or {},
    }


def check_stream_chat(base_root: str, model: str, max_tokens: int = 128) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a concise technical writer."},
            {
                "role": "user",
                "content": (
                    "Explain in 4 concise bullet points how GPU KV caching accelerates "
                    "autoregressive LLM decoding."
                ),
            },
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    t0 = time.monotonic()
    ttft_ms: float | None = None
    chunks = 0
    saw_done = False
    collected: list[str] = []
    timings: dict[str, Any] = {}
    usage: dict[str, Any] = {}

    with requests.post(
        f"{base_root}/v1/chat/completions",
        json=payload,
        stream=True,
        timeout=180,
    ) as resp:
        if resp.status_code != 200:
            raise RuntimeError(f"Stream chat failed: HTTP {resp.status_code} - {resp.text}")
        ctype = resp.headers.get("Content-Type", "")
        if "text/event-stream" not in ctype.lower():
            raise RuntimeError(f"Expected text/event-stream Content-Type, got {ctype!r}")

        for raw_line in resp.iter_lines(decode_unicode=True):
            if not raw_line or not raw_line.startswith("data:"):
                continue
            data_str = raw_line[len("data:") :].strip()
            if data_str == "[DONE]":
                saw_done = True
                break
            chunk = json.loads(data_str)
            if "timings" in chunk and chunk["timings"]:
                timings = chunk["timings"]
            if "usage" in chunk and chunk["usage"]:
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                piece = delta.get("content") or delta.get("reasoning_content") or ""
                if piece:
                    if ttft_ms is None:
                        ttft_ms = round((time.monotonic() - t0) * 1000, 1)
                    chunks += 1
                    collected.append(piece)

    total_ms = round((time.monotonic() - t0) * 1000, 1)
    if not saw_done:
        raise RuntimeError("Stream did not terminate cleanly with 'data: [DONE]'.")
    if chunks == 0 or not "".join(collected).strip():
        raise RuntimeError("Stream returned zero content chunks.")

    completion_tokens = usage.get("completion_tokens") or timings.get("predicted_n") or chunks
    decode_tps = timings.get("predicted_per_second")
    if decode_tps is None and total_ms > 0:
        decode_tps = round(completion_tokens / (total_ms / 1000.0), 2)
    prefill_tps = timings.get("prompt_per_second")

    return {
        "ttft_ms": ttft_ms,
        "total_ms": total_ms,
        "chunks": chunks,
        "prefill_tps": round(prefill_tps, 2) if isinstance(prefill_tps, (int, float)) else None,
        "decode_tps": round(decode_tps, 2) if isinstance(decode_tps, (int, float)) else None,
        "usage": usage,
        "timings": timings,
    }


def build_long_system_prefix(repeats: int = 120) -> str:
    """Build a deterministic ~1,500+ token system prompt to test KV prefix caching."""
    block = (
        "Guideline section {i}: Always verify inputs, preserve structured JSON schemas, "
        "respect token budgets, and keep tool invocations deterministic and auditable.\n"
    )
    return "".join(block.format(i=i) for i in range(1, repeats + 1))


def check_prompt_cache(base_root: str, model: str) -> dict[str, Any]:
    """Verify prompt/token caching by sending two requests sharing a long prefix."""
    long_system = build_long_system_prefix(repeats=120)

    def _run_turn(user_msg: str) -> tuple[float, dict[str, Any]]:
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": long_system},
                {"role": "user", "content": user_msg},
            ],
            "temperature": 0.0,
            "max_tokens": 16,
            "stream": False,
            "cache_prompt": True,
        }
        t0 = time.monotonic()
        resp = requests.post(f"{base_root}/v1/chat/completions", json=payload, timeout=180)
        elapsed_ms = round((time.monotonic() - t0) * 1000, 1)
        if resp.status_code != 200:
            raise RuntimeError(f"Prompt cache check failed: HTTP {resp.status_code} - {resp.text}")
        return elapsed_ms, resp.json()

    cold_ms, cold_data = _run_turn("Acknowledge the guidelines with: COLD_OK")
    warm_ms, warm_data = _run_turn("Acknowledge the guidelines with: WARM_OK")

    cold_timings = cold_data.get("timings") or {}
    warm_timings = warm_data.get("timings") or {}
    cold_cache_n = cold_timings.get("cache_n", 0)
    warm_cache_n = warm_timings.get("cache_n", 0)
    cold_prompt_n = cold_timings.get("prompt_n")
    warm_prompt_n = warm_timings.get("prompt_n")

    # llama-server populates timings.cache_n when prompt caching hits
    cache_hit = bool(
        (isinstance(warm_cache_n, int) and warm_cache_n > 0)
        or (
            isinstance(cold_prompt_n, int)
            and isinstance(warm_prompt_n, int)
            and warm_prompt_n < cold_prompt_n
        )
    )
    if not cache_hit:
        raise RuntimeError(
            "Prompt cache verification failed: no cached tokens reused on Turn 2. "
            f"cold_timings={cold_timings}, warm_timings={warm_timings}"
        )

    return {
        "cold_ms": cold_ms,
        "warm_ms": warm_ms,
        "cold_cache_n": cold_cache_n,
        "warm_cache_n": warm_cache_n,
        "cold_prompt_n": cold_prompt_n,
        "warm_prompt_n": warm_prompt_n,
        "speedup_x": round(cold_ms / warm_ms, 2) if warm_ms > 0 else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify and benchmark local llama-server.")
    parser.add_argument("--host", default=os.environ.get("SERVER_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("SERVER_PORT", "8000")))
    parser.add_argument("--alias", default=os.environ.get("MODEL_ALIAS", ""))
    parser.add_argument("--max-tokens", type=int, default=128)
    args = parser.parse_args()

    meta: dict[str, Any] = {}
    if META_FILE.is_file():
        meta = json.loads(META_FILE.read_text(encoding="utf-8"))

    model_alias = args.alias or meta.get("model_alias", "qwen3.5-9b")
    base_root = f"http://{args.host}:{args.port}"

    print(f"=== Verifying llama-server at {base_root} (model={model_alias}) ===")

    try:
        health = check_health(base_root)
        print(f"[1/5] GET /health            PASS ({health})")

        models = check_models(base_root, model_alias)
        print(f"[2/5] GET /v1/models         PASS ({models})")

        sync_res = check_sync_chat(base_root, model_alias)
        print(f"[3/5] Sync Chat              PASS ({sync_res['elapsed_ms']} ms)")

        stream_res = check_stream_chat(base_root, model_alias, max_tokens=args.max_tokens)
        print(
            f"[4/5] Stream SSE + Benchmark PASS "
            f"(TTFT={stream_res['ttft_ms']} ms, decode={stream_res['decode_tps']} tok/s)"
        )

        cache_res = check_prompt_cache(base_root, model_alias)
        print(
            f"[5/5] Prompt/Token Cache Hit PASS "
            f"(reused={cache_res['warm_cache_n']} toks, cold={cache_res['cold_ms']} ms -> "
            f"warm={cache_res['warm_ms']} ms, {cache_res['speedup_x']}x)"
        )
    except Exception as exc:
        print(f"VERIFICATION FAILED: {exc}", file=sys.stderr)
        return 1

    gpu = meta.get("gpu_after_load") or {}
    offload = meta.get("offload") or {}
    vram_delta = offload.get("vram_delta_mib")
    offload_str = (
        f"{offload.get('offloaded_layers')}/{offload.get('total_layers')} layers"
        if offload.get("offloaded_layers") is not None
        else (f"CUDA active (+{vram_delta} MiB VRAM)" if vram_delta is not None else "CUDA active")
    )

    print("\n================ Session Summary ================")
    print(f"GPU:              {gpu.get('name', 'unknown')} (sm_{gpu.get('cuda_arch', '?')})")
    if gpu:
        print(f"VRAM Used/Total:  {gpu.get('memory_used_mib')} / {gpu.get('memory_total_mib')} MiB")
    print(f"llama-server:     {meta.get('llama_server_version', 'unknown')}")
    print(f"Model Path:       {meta.get('model_path', 'unknown')} ({meta.get('model_size_gb', '?')} GB)")
    print(f"Context / KV:     {meta.get('ctx_size', '?')} tokens / {meta.get('kv_cache_type', '?')} KV")
    print(f"Prompt Cache:     RAM={meta.get('cache_ram_mib', '?')} MiB, reuse>={meta.get('cache_reuse', '?')} toks")
    print(f"GPU Offload:      {offload_str}")
    print(f"Load Time:        {meta.get('load_time_s', '?')} s")
    print(f"TTFT (Stream):    {stream_res['ttft_ms']} ms")
    print(f"Prefill Speed:    {stream_res['prefill_tps'] or 'n/a'} tok/s")
    print(f"Decode Speed:     {stream_res['decode_tps'] or 'n/a'} tok/s")
    print(
        f"Cache Hit Test:   {cache_res['warm_cache_n']} cached toks "
        f"(cold {cache_res['cold_ms']} ms -> warm {cache_res['warm_ms']} ms)"
    )
    print(f"OpenAI Base URL:  {base_root}/v1")
    print(f"Model ID:         {model_alias}")
    print("=================================================")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
