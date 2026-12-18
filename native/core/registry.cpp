#include "torsion/engine.h"

const torsion_engine_desc &torsion_toy_engine_desc();         // toy_engine.cpp
const torsion_engine_desc &torsion_toy_greedy_engine_desc();  // toy_engine.cpp

extern "C" const torsion_engine_desc *torsion_builtin_engines(int32_t *n) {
    static const torsion_engine_desc kEngines[] = {torsion_toy_engine_desc(), torsion_toy_greedy_engine_desc()};
    if (n != nullptr) *n = static_cast<int32_t>(sizeof kEngines / sizeof kEngines[0]);
    return kEngines;
}
