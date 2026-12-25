#include "host_ram.h"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#elif defined(__APPLE__)
#include <mach/mach.h>
#else
#include <fstream>
#include <string>
#endif

namespace torsion {

uint64_t available_ram() {
#if defined(_WIN32)
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof st;
    return GlobalMemoryStatusEx(&st) ? st.ullAvailPhys : 0;
#elif defined(__APPLE__)
    const mach_port_t host = mach_host_self();
    vm_size_t page = 0;
    vm_statistics64_data_t vm{};
    mach_msg_type_number_t n = HOST_VM_INFO64_COUNT;
    const bool ok = host_page_size(host, &page) == KERN_SUCCESS &&
                    host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &n) == KERN_SUCCESS;
    mach_port_deallocate(mach_task_self(), host);
    if (!ok) return 0;
    // As sysinfo, which torsion-hw asks.
    const uint64_t pages = static_cast<uint64_t>(vm.free_count) + vm.inactive_count + vm.purgeable_count;
    const uint64_t compressor = vm.compressor_page_count;
    return pages > compressor ? (pages - compressor) * page : 0;
#else
    std::ifstream in("/proc/meminfo");  // "MemAvailable:   12345678 kB"
    std::string key, unit;
    uint64_t kib = 0;
    while (in >> key >> kib) {
        if (key == "MemAvailable:") return kib * 1024;
        std::getline(in, unit);
    }
    return 0;
#endif
}

}  // namespace torsion

// For the host's tests.
extern "C" uint64_t torsion_available_ram() { return torsion::available_ram(); }
