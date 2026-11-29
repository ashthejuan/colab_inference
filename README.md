# Colab `llama.cpp` Inference Server

Reproducible Google Colab workflow to run a fast, GPU-accelerated OpenAI-compatible `llama-server` (`llama.cpp`) with **>= 128K context**, **KV cache quantization**, and **prompt/token caching**, using GGUF models downloaded directly from Hugging Face.

## Features (MVP — Phase 1)
- **Fast CUDA setup:** Downloads official pinned `ggml-org/llama.cpp` (`b12845`) Ubuntu x64 CUDA prebuilt binaries (~10s), with automatic fallback to a targeted single-architecture CMake CUDA build.
- **128K Context by Default (`-c 131072`):** Paired with Flash Attention (`-fa on`) and automatic KV cache quantization (`q4_0` on 16 GB T4, `q8_0` on 24 GB L4 / 40+ GB A100).
- **Prompt / Token Caching:** Enables `--cache-prompt`, `--cache-reuse 256`, and `--cache-ram 8192` so repeated system prompts and multi-turn histories reuse KV states without full re-prefill.
- **Safety & Diagnostics:** Fails fast on CPU-only runtimes, guards against 128K VRAM OOM before downloading, blocks silent CPU fallback, and verifies `/health`, `/v1/models`, sync chat, SSE streaming, and prompt cache hits.

## Default Model & Recommended 6–10B Catalog

| Model | Params | Native Context | HF Repo & File | Weights | Colab Fit at 128K |
|---|---|---|---|---|---|
| **Qwen3.5-9B** *(Default)* | 9B | 256K | `bartowski/Qwen_Qwen3.5-9B-GGUF` / `Qwen_Qwen3.5-9B-Q4_K_M.gguf` | 6.17 GB | T4 (`q4_0` KV), L4/A100 (`q8_0` KV) |
| **Ministral-3-8B-Instruct-2512** | ~8.4B | 256K | `bartowski/mistralai_Ministral-3-8B-Instruct-2512-GGUF` / `Ministral-3-8B-Instruct-2512-Q4_K_M.gguf` | ~5.2 GB | T4 (`q4_0` KV), L4/A100 (`q8_0` KV) |
| **Qwen2.5-7B-Instruct** | 7.6B | 32K (128K YaRN) | `bartowski/Qwen2.5-7B-Instruct-GGUF` / `Qwen2.5-7B-Instruct-Q4_K_M.gguf` | ~4.7 GB | T4/L4/A100 (`q8_0` KV) |
| **Meta-Llama-3.1-8B-Instruct** | 8B | 128K | `bartowski/Meta-Llama-3.1-8B-Instruct-GGUF` / `Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf` | ~4.9 GB | T4 (`q4_0` KV), L4/A100 (`q8_0` KV) |

## Quickstart (Google Colab)

1. Push this repository to GitHub (or upload `notebooks/colab_llama_server.ipynb` to Colab).
2. Open `notebooks/colab_llama_server.ipynb` in Google Colab.
3. Select a GPU runtime: `Runtime -> Change runtime type -> T4 / L4 / A100`.
4. In **Cell 1**, set `REPO_URL` to your GitHub repo URL (defaults are already set for `bartowski/Qwen_Qwen3.5-9B-GGUF`, 128K context, and prompt caching).
5. Run Cells **1 -> 5** in order. Cell 5 prints the local OpenAI base URL (`http://127.0.0.1:8000/v1`), model ID, TTFT, prefill/decode tok/s, and prompt cache hit verification.

> **Gated models (e.g., Llama):** Add `HF_TOKEN` in Colab's **Secrets** sidebar (`🔑`); Cell 3 reads it automatically without printing it.

## Repository Layout

```text
colab_inference/
├── notebooks/
│   └── colab_llama_server.ipynb   # Thin Colab launcher notebook
├── scripts/
│   ├── check_gpu.py               # nvidia-smi / CUDA preflight + JSON report
│   ├── install_llama_cpp.sh       # Pinned CUDA llama-server prebuilt/source installer
│   ├── download_model.py          # Fast HF GGUF download + 128K VRAM guard
│   ├── start_server.py            # Background llama-server + health & GPU offload check
│   └── verify_server.py           # 5-step API, SSE streaming & prompt cache verifier
├── tests/
│   └── test_scripts.py            # Local unit tests (no GPU required)
├── docs/
│   └── inference-server-prd.md    # Technical PRD
└── requirements.txt
```

## Local Tests

```bash
python3 -m unittest discover -s tests -v
bash -n scripts/install_llama_cpp.sh
```

## Policy Note
Intended strictly for permitted interactive development and inference sessions within your Google Colab / Google AI Pro compute allowance, not as a permanent hosted production service.
