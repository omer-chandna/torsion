#ifndef TORSION_ENGINE_H
#define TORSION_ENGINE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TORSION_ABI_VERSION 1u

/* ABI version of the native library; the host refuses to run on a mismatch. */
uint32_t torsion_abi_version(void);

/* Version of the native library (the version CMake received as TORSION_VERSION). */
const char *torsion_native_version(void);

#ifdef __cplusplus
}
#endif

#endif /* TORSION_ENGINE_H */
