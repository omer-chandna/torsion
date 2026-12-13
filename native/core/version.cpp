#include "torsion/engine.h"

extern "C" {

uint32_t torsion_abi_version(void) { return TORSION_ABI_VERSION; }

const char *torsion_native_version(void) { return TORSION_VERSION_STRING; }

}
