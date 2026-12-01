#!/usr/bin/env python3
"""Local unit tests for Colab inference server scripts (no GPU required)."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import check_gpu  # noqa: E402
import download_model  # noqa: E402
import start_server  # noqa: E402
import start_tunnel  # noqa: E402
import verify_server  # noqa: E402


class TestCheckGpu(unittest.TestCase):
    def test_parse_t4(self) -> None:
        csv = "Tesla T4, 15360, 15100, 260, 7.5, 550.54.15\n"
        info = check_gpu.parse_nvidia_smi_csv(csv)
        self.assertEqual(info["name"], "Tesla T4")
        self.assertEqual(info["cuda_arch"], "75")
        self.assertEqual(info["memory_total_mib"], 15360)
        self.assertEqual(info["memory_free_mib"], 15100)
        self.assertEqual(info["recommended_kv_cache_type"], "q8_0")

    def test_parse_l4_and_a100(self) -> None:
        l4 = check_gpu.parse_nvidia_smi_csv("NVIDIA L4, 23034, 22800, 234, 8.9, 550.54.15\n")
        self.assertEqual(l4["cuda_arch"], "89")
        self.assertEqual(l4["recommended_kv_cache_type"], "q8_0")

        a100 = check_gpu.parse_nvidia_smi_csv("NVIDIA A100-SXM4-40GB, 40960, 40500, 460, 8.0, 550.54.15\n")
        self.assertEqual(a100["cuda_arch"], "80")
        self.assertEqual(a100["recommended_kv_cache_type"], "q8_0")

    def test_parse_driver_cuda_version(self) -> None:
        header = "| NVIDIA-SMI 550.54.15    Driver Version: 550.54.15    CUDA Version: 12.8     |"
        self.assertEqual(check_gpu.parse_driver_cuda_version(header), "12.8")


class TestVramEstimate(unittest.TestCase):
    def test_qwen35_9b_128k_fits_t4_and_l4(self) -> None:
        # Qwen_Qwen3.5-9B-Q4_K_M.gguf is 6.17 GB
        size_bytes = int(6.17 * 1e9)

        t4_est = download_model.estimate_vram_mib(
            model_size_bytes=size_bytes,
            ctx_size=131072,
            kv_cache_type="q4_0",
            repo_id="bartowski/Qwen_Qwen3.5-9B-GGUF",
            filename="Qwen_Qwen3.5-9B-Q4_K_M.gguf",
        )
        self.assertLess(t4_est["estimated_total_mib"], 15100)

        l4_est = download_model.estimate_vram_mib(
            model_size_bytes=size_bytes,
            ctx_size=131072,
            kv_cache_type="q8_0",
            repo_id="bartowski/Qwen_Qwen3.5-9B-GGUF",
            filename="Qwen_Qwen3.5-9B-Q4_K_M.gguf",
        )
        self.assertLess(l4_est["estimated_total_mib"], 22800)


class TestStartServer(unittest.TestCase):
    def test_build_command_defaults(self) -> None:
        cmd = start_server.build_server_command(
            server_bin="/usr/local/bin/llama-server",
            model_path="/content/models/Qwen_Qwen3.5-9B-Q4_K_M.gguf",
            alias="qwen3.5-9b",
        )
        self.assertIn("-c", cmd)
        self.assertEqual(cmd[cmd.index("-c") + 1], "131072")
        self.assertIn("--cache-prompt", cmd)
        self.assertIn("--cache-reuse", cmd)
        self.assertIn("--cache-ram", cmd)
        self.assertIn("-ctk", cmd)
        self.assertIn("-ctv", cmd)
        self.assertIn("--jinja", cmd)
        self.assertIn("--chat-template-kwargs", cmd)

    def test_parse_tunnel_url(self) -> None:
        sample = "2026-12-01 INF |  https://alpha-beta-gamma.trycloudflare.com  |"
        self.assertEqual(
            start_tunnel.parse_tunnel_url(sample),
            "https://alpha-beta-gamma.trycloudflare.com",
        )
        lhr_sample = "abc123.lhr.life tunneled with tls termination, https://abc123.lhr.life"
        self.assertEqual(
            start_tunnel.parse_tunnel_url(lhr_sample),
            "https://abc123.lhr.life",
        )
        self.assertIsNone(start_tunnel.parse_tunnel_url("connecting..."))

    def test_parse_gpu_offload_log(self) -> None:
        log = (
            "llm_load_tensors: offloaded 33/33 layers to GPU\n"
            "llm_load_tensors: CUDA0 model buffer size = 5884.12 MiB\n"
            "llama_kv_cache_init: CUDA0 KV buffer size = 4096.00 MiB\n"
        )
        parsed = start_server.parse_gpu_offload_from_log(log)
        self.assertTrue(parsed["cuda_detected"])
        self.assertEqual(parsed["offloaded_layers"], 33)
        self.assertEqual(parsed["total_layers"], 33)

        cpu_only = "llm_load_tensors: offloaded 0/33 layers to GPU\n"
        self.assertFalse(start_server.parse_gpu_offload_from_log(cpu_only)["cuda_detected"])


class TestNotebookAndVerifier(unittest.TestCase):
    def test_long_prefix_size(self) -> None:
        prefix = verify_server.build_long_system_prefix(120)
        self.assertGreater(len(prefix), 12000)

    def test_notebook_valid_json(self) -> None:
        nb_path = ROOT / "notebooks" / "colab_llama_server.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertGreaterEqual(len(nb["cells"]), 6)
        joined = "\n".join("".join(c["source"]) for c in nb["cells"])
        self.assertIn("bartowski/Qwen_Qwen3.5-9B-GGUF", joined)
        self.assertIn("Qwen_Qwen3.5-9B-Q4_K_M.gguf", joined)
        self.assertIn("131072", joined)


if __name__ == "__main__":
    unittest.main()
