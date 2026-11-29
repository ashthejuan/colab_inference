# PRD: Colab llama.cpp Inference Server

**Status:** Draft  
**Date:** 2026-11-29  
**Project:** Colab GPU as a Remote LLM Backend

## Intent

Create a small, reproducible Google Colab workflow that starts a fast local
LLM inference server on an available Colab GPU. The server will use
`llama.cpp` and a GGUF model downloaded from Hugging Face, exposing an
OpenAI-compatible API that can later be consumed by Hermes Agent.

The first milestone is proving reliable GPU inference. Remote access,
Cloudflare Tunnel, and Hermes configuration are intentionally deferred until
the server works inside Colab.

## Goals

- Start a GPU-backed inference server from a Colab notebook.
- Detect and report the allocated GPU and relevant runtime details.
- Install a pinned or reproducible CUDA-enabled llama.cpp build.
- Download a configurable GGUF model from Hugging Face.
- Configure GPU offload for speed and use streaming responses.
- Expose an OpenAI-compatible endpoint on localhost.
- Verify the endpoint with an in-notebook health check and chat request.
- Provide basic startup diagnostics when the model does not fit or the GPU
  runtime is unavailable.

## Non-goals for the MVP

- Cloudflare Tunnel or any public endpoint.
- Hermes Agent integration or provider configuration.
- A web UI, model browser, or multi-user service.
- Automatic runtime recovery after Colab disconnects.
- Supporting every GPU, model architecture, or quantization.
- Running Ollama as an additional serving runtime.

## Product workflow

1. Open the Colab notebook and connect to a GPU runtime.
2. Set model configuration: Hugging Face repository, GGUF filename, and
   context length.
3. Run the bootstrap cell.
4. The notebook checks the GPU, installs dependencies, and downloads the
   model into a cache directory.
5. The notebook starts `llama-server` with GPU offload and streaming enabled.
6. A validation cell checks server readiness and sends a small chat request.
7. The notebook prints the local OpenAI-compatible base URL and the exact
   model identifier for future client integration.

## Technical direction

### Serving engine

Use `llama.cpp`'s `llama-server` with its OpenAI-compatible API. The initial
configuration should favor latency and throughput for a single interactive
client:

- CUDA backend enabled.
- Automatic or measured maximum GPU layer offload.
- Flash attention when supported by the build and GPU.
- Continuous batching enabled where supported.
- Streaming responses enabled.
- One request at a time for the first validation path.

The implementation should make performance-related arguments configurable
rather than hard-coding assumptions about one Colab GPU type.

### Model

Use a known instruct-tuned GGUF model hosted on Hugging Face. The default
model should have a fast, practical quantization such as `Q4_K_M`, with the
repository, filename, and revision configurable in one place.

The model must include or document the chat template required by llama.cpp.
The initial default should be small enough to fit common Colab GPUs while
leaving room for the KV cache.

### API

The server must provide at least:

- `GET /health`
- `GET /v1/models`
- `POST /v1/chat/completions`

The validation request must confirm that streamed and non-streamed chat
responses work, unless the selected llama.cpp build makes one mode
unavailable.

## Performance acceptance criteria

- The server uses the Colab GPU rather than silently falling back to CPU.
- A warm-up request completes successfully.
- Tokens stream incrementally to the client.
- Startup reports model loading time and the selected GPU/offload settings.
- The default configuration avoids out-of-memory errors on the target Colab
  GPU class.
- The notebook records enough runtime information to compare models and
  quantizations later.

Exact tokens-per-second targets are intentionally deferred until a default
GPU and model are selected; the first benchmark will establish a baseline.

## Reliability and safety constraints

- Treat every Colab runtime as disposable.
- Cache model files when practical, but do not assume the cache survives a
  runtime reset.
- Fail clearly when no GPU is attached or when the model exceeds available
  VRAM.
- Do not expose the server publicly in this MVP.
- Keep credentials and Hugging Face tokens out of notebook output and source
  control.
- Use the workflow only for permitted interactive Colab usage, not as a
  permanent hosted service.

## Approaches considered

1. **llama.cpp with a direct Hugging Face GGUF download — selected.**
   This minimizes runtime layers, works well with quantized models, and gives
   direct control over GPU offload and latency.
2. **Ollama runtime in Colab.**
   This offers a convenient model catalog but adds another serving layer and
   makes the model cache and runtime behavior less explicit.
3. **vLLM with Hugging Face weights.**
   This may provide higher throughput for larger workloads, but is more
   sensitive to CUDA, GPU, and model compatibility and is unnecessary for the
   first interactive server milestone.

## Open decisions for implementation

- Select the first default model and exact GGUF file.
- Select the minimum supported Colab GPU/runtime combination.
- Choose whether the notebook downloads a prebuilt llama.cpp release or
  builds the CUDA server in the runtime.
- Define the first baseline benchmark: prompt length, generated token count,
  warm-up behavior, and tokens per second.

## Definition of done

A fresh Colab GPU runtime can run the notebook, download the configured GGUF
model, start `llama-server`, pass the health check, and complete a streamed
OpenAI-compatible chat request using the GPU. A second person can follow the
README and reproduce the same result without manually editing shell commands.
