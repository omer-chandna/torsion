// CUDA plugin entry points: the ABI version and the engines the plugin provides.
//
// The target is compiled with TORSION_BUILDING_PLUGIN, so engine.h marks torsion_plugin_engines and
// torsion_last_error (core/error.cpp, linked into the plugin) for export.
#include <cstdint>

#include "torsion/engine.h"

#define TORSION_PLUGIN_API extern "C" TORSION_PLUGIN_EXPORT

const torsion_engine_desc& torsion_qwen35_cuda_desc();    // engines/qwen35/qwen35_cuda.cu
const torsion_engine_desc& torsion_qwen4exp_cuda_desc();  // engines/qwen4exp/qwen4exp_cuda.cu

namespace {

constexpr uint32_t kPluginAbiVersion = TORSION_ABI_VERSION;

}  // namespace

TORSION_PLUGIN_API uint32_t torsion_plugin_abi_version(void) { return kPluginAbiVersion; }

TORSION_PLUGIN_API const torsion_engine_desc* torsion_plugin_engines(int32_t* n) {
  static const torsion_engine_desc engines[] = {
      torsion_qwen35_cuda_desc(),
      torsion_qwen4exp_cuda_desc(),
  };
  if (n != nullptr) *n = 2;
  return engines;
}
