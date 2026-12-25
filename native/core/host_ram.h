#pragma once

#include <cstdint>

namespace torsion {

// Physical RAM in bytes that the system can hand out now without paging: unused memory and caches it can drop.
// 0 if the system does not say. The same figure as torsion-hw's, which the planner uses. It is the machine's: on Linux
// neither of them knows the memory limit of a container (cgroup).
uint64_t available_ram();

// Whether the system would give this process `bytes` of ordinary memory now. It takes them and gives them back without
// touching them, so no RAM is used. On Windows it is a matter of the commit limit, which grows with the pagefile and
// says nothing about free RAM; Linux usually promises more than it has.
bool can_commit(uint64_t bytes);

}  // namespace torsion
