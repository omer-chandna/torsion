#pragma once

#include <cstdint>

namespace torsion {

// Physical RAM in bytes that the system can hand out now without paging: unused memory and caches it can drop.
// 0 if the system does not say. The same figure as torsion-hw's, which the planner uses. It is the machine's: on Linux
// neither of them knows the memory limit of a container (cgroup).
uint64_t available_ram();

}  // namespace torsion
