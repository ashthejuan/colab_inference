# PRD: Colab `llama.cpp` Inference Server (MVP)

**Status:** Draft (v2)  
**Date:** 2026-11-29  
**Project:** Colab GPU as a Remote LLM Backend  
**Milestone:** Phase 1 — Local GPU Inference Server in Google Colab

---

## 1. Objective

Build a reproducible, low-overhead Google Colab workflow that launches a GPU-accelerated, OpenAI-compatible LLM inference server (`llama-server` from `llama.cpp`) using a GGUF model downloaded directly from Hugging Face.

Phase 1 proves fast, reliable inference inside a Colab GPU runtime. Public exposure (Cloudflare Tunnel, bearer authentication) and client integration (Hermes Agent on macOS) are deferred to Phase 2, but Phase 1 must establish the API contract, chat template handling, and diagnostics Phase 2 depends on.

---

## 2. Scope

### In Scope (MVP)
- Thin Colab launcher notebook backed by version-controlled scripts in this repository.
- Hardware preflight: detect GPU model, VRAM, compute capability (`sm_XX`), and CUDA toolkit/driver version; fail fast if no CUDA GPU is attached.
- Reproducible `llama.cpp` (`llama-server`) installation pinned to a specific git tag/commit, with CUDA enabled.
- Fast Hugging Face GGUF download (`huggingface_hub` + `hf_transfer`) with pinned repo, filename, and revision.
- Background `llama-server` process management with structured logging, `/health` readiness polling, and crash/OOM diagnostics.
- Speed-oriented default serving configuration (full GPU layer offload, Flash Attention where supported, Jinja chat templates, single-slot context allocation).
- Automated in-notebook verification and baseline benchmark (non-streamed + streamed SSE chat completions, TTFT, prefill tok/s, decode tok/s, VRAM usage).

### Out of Scope (Deferred)
- Cloudflare Tunnel or any public/remote network exposure.
- Hermes Agent provider configuration and end-to-end tool-call loops.
- Web UI, model browser, or multi-user/multi-tenant serving.
- Automatic session keepalive or recovery after Colab runtime disconnects.
- Ollama runtime wrapper or vLLM backend.

---

## 3. Architecture & Repository Structure

The notebook must stay thin: configuration inputs and cell invocations only. All non-trivial logic lives in repository scripts so it is version-controlled and testable outside Colab.

```text
colab_inference/
├── notebooks/
│   └── colab_llama_server.ipynb   # Thin launcher: config -> bootstrap -> start -> verify
├── scripts/
│   ├── check_gpu.py               # nvidia-smi / CUDA preflight + JSON hardware report
│   ├── install_llama_cpp.sh       # Pinned CUDA llama-server install / targeted build
│   ├── download_model.py          # HF GGUF download + optional cache + VRAM preflight
│   ├── start_server.py            # Spawns llama-server, polls /health, verifies GPU offload
│   └── verify_server.py           # /health, /v1/models, chat (sync + stream), benchmark
└── README.md                      # Quickstart, GPU/model compatibility notes, troubleshooting
```

---

## 4. User Workflow

1. Open `notebooks/colab_llama_server.ipynb` in Google Colab and attach a GPU runtime (e.g., T4, L4, or A100).
2. Configure parameters in the top form cell:
   - `HF_REPO_ID` (e.g., `bartowski/...` or `unsloth/...`)
   - `HF_FILENAME` (exact `.gguf` file, e.g., `*-Q4_K_M.gguf`)
   - `HF_REVISION` (default `"main"`, pinnable to a commit SHA)
   - `MODEL_ALIAS` (clean model ID exposed via `/v1/models`)
   - `CTX_SIZE` (default `8192`)
   - `CACHE_DIR` (default `/content/models`; optional Google Drive cache path)
3. Run **Bootstrap**: clones/updates the repo, runs `check_gpu.py`, installs `llama-server` (CUDA), and downloads the GGUF model.
4. Run **Start Server**: launches `llama-server` in the background on `127.0.0.1:8080`, polls `GET /health` until ready, and verifies CUDA layer offload.
5. Run **Verify & Benchmark**: executes non-streamed and streamed chat requests against `/v1/chat/completions` and prints a structured runtime & performance summary.

---

## 5. Technical Specifications

### 5.1 GPU & Runtime Preflight (`check_gpu.py`)
- Query `nvidia-smi --query-gpu=name,memory.total,memory.free,compute_cap,driver_version --format=csv,noheader,nounits`.
- Fail immediately (non-zero exit) if no NVIDIA GPU is present or `nvidia-smi` fails.
- Map `compute_cap` (e.g., `7.5` for T4, `8.9` for L4, `8.0` for A100) to the CUDA architecture string (`75`, `89`, `80`) for build/runtime selection.
- Target Colab GPU classes:
  - **T4 (16 GB VRAM, `sm_75`)**: minimum supported baseline (FP16, no BF16).
  - **L4 (24 GB VRAM, `sm_89`)** & **A100 (40/80 GB VRAM, `sm_80`)**: primary high-speed targets.

### 5.2 `llama.cpp` Build & Installation (`install_llama_cpp.sh`)
- Pin `llama.cpp` to a tested release tag or commit SHA (configurable via `LLAMA_CPP_REF`).
- Avoid slow full-repo multi-architecture builds on Colab's limited vCPUs:
  - **Preferred**: Use a cached `llama-server` binary keyed by `<LLAMA_CPP_REF>-cuda<ver>-sm<cap>` (e.g., from optional Drive cache) or a verified compatible CUDA prebuilt artifact if available.
  - **Fallback (source build)**: Build *only* `llama-server` for the exact detected GPU architecture:
    ```bash
    cmake -B build \
      -DGGML_CUDA=ON \
      -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
      -DLLAMA_BUILD_SERVER=ON \
      -DLLAMA_BUILD_TESTS=OFF \
      -DLLAMA_BUILD_EXAMPLES=OFF \
      -DLLAMA_CURL=OFF
    cmake --build build --target llama-server -j "$(nproc)"
    ```
- Verify `llama-server --version` succeeds and links against CUDA libraries before proceeding.

### 5.3 Model Download & VRAM Preflight (`download_model.py`)
- Use `huggingface_hub.hf_hub_download` with `HF_HUB_ENABLE_HF_TRANSFER=1` (`hf_transfer` package) for high-throughput downloads.
- Support gated Hugging Face repos via `HF_TOKEN` read from Colab Secrets (`google.colab.userdata`) or environment variables; never print or echo tokens.
- Default quantization recommendation: `Q4_K_M` (best speed/quality tradeoff for interactive inference).
- **Pre-flight VRAM guard**: Compare the GGUF file size plus a conservative KV-cache/runtime overhead estimate against `memory.free` from `check_gpu.py`. Emit a clear warning or abort with an actionable message if the model will clearly OOM on the attached GPU.
- **Caching**: Store downloaded models in `/content/models` (fast local SSD). If an optional Google Drive cache directory is configured, copy/sync from Drive to local SSD before loading to avoid Drive FUSE read bottlenecks.

### 5.4 Serving Configuration (`start_server.py`)
Launch `llama-server` as a detached background process (`subprocess.Popen`) with stdout/stderr redirected to `/tmp/llama-server.log`:

| Flag | Default | Rationale |
|---|---|---|
| `--model` | `<local_gguf_path>` | Local path to downloaded GGUF |
| `--alias` | `<MODEL_ALIAS>` | Predictable model ID for `/v1/models` and client requests |
| `--host` | `127.0.0.1` | Localhost-only binding for MVP security |
| `--port` | `8080` | Standard local port (configurable) |
| `--n-gpu-layers` (`-ngl`) | `999` | Offload all layers to GPU by default (configurable) |
| `--ctx-size` (`-c`) | `8192` | Balanced context window vs. KV cache VRAM (configurable) |
| `--parallel` (`-np`) | `1` | Dedicate full context window to one interactive client |
| `--flash-attn` (`-fa`) | `on` (auto-fallback if unsupported) | Faster attention + lower KV VRAM |
| `--batch-size` (`-b`) | `2048` | Higher prompt-processing (prefill) throughput |
| `--ubatch-size` (`-ub`) | `512` | Micro-batch size for CUDA compute efficiency |
| `--jinja` | enabled | Native GGUF Jinja chat templates (required for modern models and Phase 2 tool calling) |

*Note:* Response streaming is controlled per request via `"stream": true` in `POST /v1/chat/completions`, not via a server startup flag. All performance flags above must be overridable via config/environment variables.

**Readiness & Crash Detection:**
- Poll `GET http://127.0.0.1:8080/health` every 1–2s until HTTP `200` (`{"status": "ok"}`) or timeout (default 180s). (`503` indicates model is still loading.)
- On each poll iteration, check `proc.poll()`. If the process exits early, immediately fail and print the last 50 lines of `/tmp/llama-server.log` (surfacing CUDA OOM, unsupported GGUF architecture, or missing shared library errors).
- After readiness, parse `/tmp/llama-server.log` to confirm GPU offload (e.g., `offloaded X/X layers to GPU` and CUDA buffer allocation) and fail or warn loudly if CPU fallback occurred.

### 5.5 API Contract & Verification (`verify_server.py`)
The server must expose and pass automated checks for:

1. `GET /health` -> HTTP `200`, `{"status": "ok"}`.
2. `GET /v1/models` -> HTTP `200`, response `data` contains the configured `MODEL_ALIAS`.
3. `POST /v1/chat/completions` (`"stream": false`) -> HTTP `200`, valid OpenAI response schema, non-empty `choices[0].message.content`, non-zero token usage.
4. `POST /v1/chat/completions` (`"stream": true`) -> HTTP `200`, `text/event-stream`, multiple incremental `data:` delta chunks terminating cleanly with `data: [DONE]`.

**Baseline Benchmark & Session Summary:**
After a warm-up request, run a fixed-prompt generation check (e.g., `max_tokens=128`, `temperature=0`) and print a summary table containing:
- GPU name, compute capability, VRAM used / total (MiB)
- `llama.cpp` pinned ref/version
- Model repo, GGUF filename, file size (GB), context size (`-c`), GPU layers offloaded
- Model load time (seconds)
- Time to First Token (TTFT, ms)
- Prompt evaluation speed (prefill tok/s) and generation speed (decode tok/s)
- Local base URL (`http://127.0.0.1:8080/v1`) and `MODEL_ALIAS`

---

## 6. Reliability, Security & Policy Constraints

- **Ephemeral runtimes:** Treat every Colab VM as disposable; startup must be idempotent if cells are re-run within the same session (kill/replace existing `llama-server` on the same port cleanly).
- **No silent CPU fallback:** If CUDA offload fails or `n_gpu_layers` drops to 0, fail the startup check rather than serving slowly on CPU.
- **Local-only in MVP:** Bind strictly to `127.0.0.1`. Do not start tunnels or expose ports publicly. (Phase 2 will add `--api-key` bearer auth alongside Cloudflare Tunnel.)
- **Secret hygiene:** Never log or commit `HF_TOKEN` or notebook outputs containing credentials.
- **Colab policy compliance:** Intended strictly for interactive development/inference sessions within Google AI Pro compute allowances, not as a persistent production service.

---

## 7. Approaches Considered

| Approach | Tradeoffs | Decision |
|---|---|---|
| **`llama.cpp` (`llama-server`) + direct HF GGUF** | Minimal runtime layers, full control over CUDA offload/batching/KV cache, works across T4/L4/A100, native OpenAI API + Jinja templates. | **Selected** |
| **Ollama in Colab** | Convenient model names, but adds an extra daemon layer, obscures GGUF/cache paths and flags, and complicates reproducibility. | Rejected |
| **vLLM + HF Safetensors** | High multi-user throughput, but heavier install, stricter CUDA/PyTorch/GPU compatibility (especially on T4), and overkill for single-client interactive MVP. | Deferred |

---

## 8. Open Decisions Before Implementation

1. **Default starter model:** Choose one concrete instruct-tuned GGUF (e.g., `Qwen2.5-7B-Instruct` or `Qwen3-8B` in `Q4_K_M` — fits comfortably on T4 16 GB with 8K context and runs very fast on L4/A100).
2. **Pinned `llama.cpp` ref:** Lock a specific known-good release tag (e.g., `bXXXX`) during implementation and validate CUDA build time on Colab.
3. **Google Drive caching:** Decide whether Drive binary/model caching is included in MVP or added as a quick follow-up.

---

## 9. Definition of Done

1. On a fresh Google Colab GPU runtime (T4 or better), running the notebook cells end-to-end without manual shell edits:
   - Detects the GPU and installs/builds CUDA `llama-server`.
   - Downloads the default GGUF model from Hugging Face.
   - Starts `llama-server` on `127.0.0.1:8080` with confirmed GPU layer offload.
   - Passes all 4 API verification checks (`/health`, `/v1/models`, sync chat, streamed SSE chat) and prints the baseline performance summary.
2. Re-running the start cell cleanly restarts the server without port conflicts.
3. Running on a CPU-only Colab runtime fails fast at preflight with a clear error message.
4. `README.md` documents the exact steps so another user can reproduce the result from a fresh clone.
