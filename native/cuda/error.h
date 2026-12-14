#pragma once

// Error hook of the ported qwen-coder-kernel code. ak_set_error records the message behind the plugin's own
// torsion_last_error(), and the port's status codes are torsion_status values.

#include "../core/error.h"

using ak_status = torsion_status;
constexpr ak_status AK_OK = TORSION_OK;
constexpr ak_status AK_ERR_CUDA = TORSION_ERR_DEVICE;
constexpr ak_status AK_ERR_INVALID = TORSION_ERR_INVALID;
constexpr ak_status AK_ERR_OOM = TORSION_ERR_OOM;
constexpr ak_status AK_ERR_UNSUPPORTED = TORSION_ERR_UNSUPPORTED;

inline void ak_set_error(const char* msg) { (void)torsion_fail(TORSION_ERR_INVALID, "%s", msg); }
