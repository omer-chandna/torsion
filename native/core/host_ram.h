#pragma once

#include <cstdint>

namespace torsion {

// Physical RAM in bytes that the system can hand out now without paging: unused memory and caches it can drop.
// 0 if the system does not say.
uint64_t available_ram();

}  // namespace torsion
