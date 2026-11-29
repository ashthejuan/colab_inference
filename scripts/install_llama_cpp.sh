#!/usr/bin/env bash
set -euo pipefail

# Installs a pinned CUDA-enabled llama-server binary.
# Strategy:
#   1. Reuse cached binary from BINARY_CACHE_DIR if present.
#   2. Download official ggml-org/llama.cpp prebuilt Ubuntu x64 CUDA release + cudart (~10s).
#   3. Fall back to a targeted single-architecture CMake CUDA build of llama-server only.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LLAMA_CPP_REF="${LLAMA_CPP_REF:-b12845}"
INSTALL_DIR="${INSTALL_DIR:-/content/llama.cpp-bin}"
BUILD_SRC_DIR="${BUILD_SRC_DIR:-/content/llama.cpp-src}"
BINARY_CACHE_DIR="${BINARY_CACHE_DIR:-}"
WRAPPER_PATH="${WRAPPER_PATH:-/usr/local/bin/llama-server}"
FORCE_SOURCE_BUILD="${FORCE_SOURCE_BUILD:-0}"

echo "=== Installing llama-server (${LLAMA_CPP_REF}) ==="

GPU_JSON="$(python3 "${SCRIPT_DIR}/check_gpu.py" --json)"
CUDA_ARCH="${CUDA_ARCH:-$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["cuda_arch"])' "${GPU_JSON}")}"
DRIVER_CUDA="${DRIVER_CUDA:-$(python3 -c 'import json,sys; print(json.loads(sys.argv[1]).get("driver_cuda_version") or "12.8")' "${GPU_JSON}")}"

echo "Detected CUDA arch: sm_${CUDA_ARCH}, Driver CUDA: ${DRIVER_CUDA}"

write_wrapper() {
  local bin_dir="$1"
  local server_bin
  server_bin="$(find "${bin_dir}" -maxdepth 3 -type f -name 'llama-server' | head -n 1)"
  if [[ -z "${server_bin}" ]]; then
    echo "ERROR: llama-server binary not found inside ${bin_dir}" >&2
    return 1
  fi
  chmod +x "${server_bin}"
  local lib_dir
  lib_dir="$(dirname "${server_bin}")"

  # Collect every directory containing shared libraries (e.g. cudart sibling dir)
  local extra_lib_dirs
  extra_lib_dirs="$(find "${bin_dir}" -maxdepth 3 -type f \( -name '*.so' -o -name '*.so.*' \) -exec dirname {} \; | sort -u | paste -sd ':' -)"

  cat > "${WRAPPER_PATH}" <<EOF
#!/usr/bin/env bash
export LD_LIBRARY_PATH="${lib_dir}:${extra_lib_dirs}:${bin_dir}:\${LD_LIBRARY_PATH:-}"
exec "${server_bin}" "\$@"
EOF
  chmod +x "${WRAPPER_PATH}"
}

verify_binary() {
  if ! "${WRAPPER_PATH}" --version >/dev/null 2>&1; then
    return 1
  fi
  local devices
  devices="$("${WRAPPER_PATH}" --list-devices 2>&1 || true)"
  echo "Verified llama-server:"
  "${WRAPPER_PATH}" --version | head -n 5
  echo "${devices}"
  if ! echo "${devices}" | grep -qi "CUDA"; then
    echo "ERROR: llama-server --list-devices did not report any CUDA device." >&2
    return 1
  fi
  return 0
}

# Select prebuilt CUDA flavor based on driver CUDA version
select_cuda_flavor() {
  python3 - "$1" <<'PY'
import sys
ver_str = sys.argv[1]
try:
    major, minor = (int(x) for x in ver_str.split(".")[:2])
except ValueError:
    major, minor = 12, 8
if (major, minor) >= (13, 5):
    print("13.5")
elif (major, minor) >= (12, 8):
    print("12.8")
else:
    print("source")
PY
}

CACHE_KEY="llama-server-${LLAMA_CPP_REF}-cuda${DRIVER_CUDA}-sm${CUDA_ARCH}.tar.gz"

# 1. Check optional binary cache (e.g., Google Drive)
if [[ -n "${BINARY_CACHE_DIR}" && -f "${BINARY_CACHE_DIR}/${CACHE_KEY}" ]]; then
  echo "Restoring cached llama-server from ${BINARY_CACHE_DIR}/${CACHE_KEY}..."
  rm -rf "${INSTALL_DIR}"
  mkdir -p "${INSTALL_DIR}"
  tar -xzf "${BINARY_CACHE_DIR}/${CACHE_KEY}" -C "${INSTALL_DIR}"
  if write_wrapper "${INSTALL_DIR}" && verify_binary; then
    echo "Successfully restored llama-server from cache."
    exit 0
  fi
  echo "Cached binary failed verification; continuing with fresh install..."
fi

# 2. Try official prebuilt Ubuntu x64 CUDA release
CUDA_FLAVOR="$(select_cuda_flavor "${DRIVER_CUDA}")"
if [[ "${FORCE_SOURCE_BUILD}" != "1" && "${CUDA_FLAVOR}" != "source" ]]; then
  BASE_URL="https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_CPP_REF}"
  LLAMA_TAR="llama-${LLAMA_CPP_REF}-bin-ubuntu-cuda-${CUDA_FLAVOR}-x64.tar.gz"
  CUDART_TAR="cudart-llama-${LLAMA_CPP_REF}-bin-ubuntu-cuda-${CUDA_FLAVOR}-x64.tar.gz"

  echo "Attempting prebuilt CUDA ${CUDA_FLAVOR} download (${LLAMA_TAR})..."
  rm -rf "${INSTALL_DIR}"
  mkdir -p "${INSTALL_DIR}"
  TMP_DIR="$(mktemp -d)"

  if curl -fL --retry 3 --retry-delay 2 "${BASE_URL}/${LLAMA_TAR}" -o "${TMP_DIR}/${LLAMA_TAR}" && \
     curl -fL --retry 3 --retry-delay 2 "${BASE_URL}/${CUDART_TAR}" -o "${TMP_DIR}/${CUDART_TAR}"; then
    tar -xzf "${TMP_DIR}/${LLAMA_TAR}" -C "${INSTALL_DIR}"
    tar -xzf "${TMP_DIR}/${CUDART_TAR}" -C "${INSTALL_DIR}"
    rm -rf "${TMP_DIR}"

    if write_wrapper "${INSTALL_DIR}" && verify_binary; then
      if [[ -n "${BINARY_CACHE_DIR}" ]]; then
        mkdir -p "${BINARY_CACHE_DIR}"
        tar -czf "${BINARY_CACHE_DIR}/${CACHE_KEY}" -C "${INSTALL_DIR}" .
        echo "Saved binary bundle to cache: ${BINARY_CACHE_DIR}/${CACHE_KEY}"
      fi
      exit 0
    fi
    echo "Prebuilt binary failed runtime check; falling back to targeted CUDA source build..."
  else
    rm -rf "${TMP_DIR}"
    echo "Prebuilt download unavailable for ${LLAMA_CPP_REF} / CUDA ${CUDA_FLAVOR}; falling back to source build..."
  fi
fi

# 3. Fallback: targeted single-architecture CMake CUDA source build (llama-server only)
echo "Building llama-server from source for sm_${CUDA_ARCH}..."
rm -rf "${BUILD_SRC_DIR}"
git clone --depth 1 --branch "${LLAMA_CPP_REF}" https://github.com/ggml-org/llama.cpp.git "${BUILD_SRC_DIR}"

cmake -S "${BUILD_SRC_DIR}" -B "${BUILD_SRC_DIR}/build" \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
  -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_CURL=OFF

cmake --build "${BUILD_SRC_DIR}/build" --target llama-server -j "$(nproc)"

rm -rf "${INSTALL_DIR}"
mkdir -p "${INSTALL_DIR}"
cp -a "${BUILD_SRC_DIR}/build/bin/." "${INSTALL_DIR}/"

write_wrapper "${INSTALL_DIR}"
verify_binary

if [[ -n "${BINARY_CACHE_DIR}" ]]; then
  mkdir -p "${BINARY_CACHE_DIR}"
  tar -czf "${BINARY_CACHE_DIR}/${CACHE_KEY}" -C "${INSTALL_DIR}" .
  echo "Saved compiled binary bundle to cache: ${BINARY_CACHE_DIR}/${CACHE_KEY}"
fi
