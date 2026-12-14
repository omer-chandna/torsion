// CUDA plugin entry points. The selftest export is temporary: it proves the
// plugin builds, loads and runs a kernel until the engine ABI replaces it.
//
// The plugin exports engine.h's torsion_plugin_engines: the header takes the export attribute
// from this macro, so the declaration and the definition below agree.
#if defined(_WIN32)
#define TORSION_PLUGIN_EXPORT __declspec(dllexport)
#else
#define TORSION_PLUGIN_EXPORT __attribute__((visibility("default")))
#endif
#define TORSION_PLUGIN_API extern "C" TORSION_PLUGIN_EXPORT

#include <cuda_runtime.h>

#include <cstdint>

#include "torsion/engine.h"

namespace {

constexpr uint32_t kPluginAbiVersion = TORSION_ABI_VERSION;

__global__ void add_vectors(const int* a, const int* b, int* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = a[i] + b[i];
}

}  // namespace

TORSION_PLUGIN_API uint32_t torsion_plugin_abi_version(void) { return kPluginAbiVersion; }

// No engines yet: the qwen35 engine registers itself here.
TORSION_PLUGIN_API const torsion_engine_desc* torsion_plugin_engines(int32_t* n) {
  if (n != nullptr) *n = 0;
  return nullptr;
}

// Adds two device vectors (i and 2*i) and copies the sums to `out`.
// Returns 0 on success, otherwise the cudaError_t value (or -1 for bad arguments).
TORSION_PLUGIN_API int torsion_cuda_selftest(int n, int* out) {
  if (n <= 0 || out == nullptr) return -1;
  int *a = nullptr, *b = nullptr, *c = nullptr;
  cudaError_t err = cudaSuccess;
  int* host = new int[2 * static_cast<size_t>(n)];
  for (int i = 0; i < n; ++i) {
    host[i] = i;
    host[n + i] = 2 * i;
  }
  const size_t bytes = sizeof(int) * static_cast<size_t>(n);
  if ((err = cudaMalloc(&a, bytes)) == cudaSuccess && (err = cudaMalloc(&b, bytes)) == cudaSuccess &&
      (err = cudaMalloc(&c, bytes)) == cudaSuccess &&
      (err = cudaMemcpy(a, host, bytes, cudaMemcpyHostToDevice)) == cudaSuccess &&
      (err = cudaMemcpy(b, host + n, bytes, cudaMemcpyHostToDevice)) == cudaSuccess) {
    add_vectors<<<(n + 255) / 256, 256>>>(a, b, c, n);
    if ((err = cudaGetLastError()) == cudaSuccess) {
      err = cudaMemcpy(out, c, bytes, cudaMemcpyDeviceToHost);
    }
  }
  cudaFree(a);
  cudaFree(b);
  cudaFree(c);
  delete[] host;
  return static_cast<int>(err);
}
