#pragma once
#include <chrono>
#include <cstdint>
#ifdef KOE_MACOS_PRESSURE
#include <sys/sysctl.h>
inline uint64_t hardware(const char *key, uint64_t fallback = 0) {
    uint64_t value = 0;
    size_t n = sizeof value;
    return sysctlbyname(key, &value, &n, nullptr, 0) == 0 ? value : fallback;
}
inline const auto ram = hardware("hw.memsize", 8ULL << 30);
inline const auto cores = hardware("hw.perflevel0.physicalcpu", 1);
#endif
#ifdef KOE_MACOS_PRESSURE
// The synchronous engine is serialized. Upstream polls this between chunks
// and decoder steps. Limit syscalls to four checks per second.
struct MemoryGuard {
    std::chrono::steady_clock::time_point next{};
    uint64_t initial_swap = 0;
    bool sampled = false;
    bool stopped = false;

    static bool poll(void *userdata) {
        auto &state = *static_cast<MemoryGuard *>(userdata);
        const auto now = std::chrono::steady_clock::now();
        if (state.stopped || now < state.next)
            return state.stopped;
        state.next = now + std::chrono::milliseconds(250);
        int level = 0;
        size_t size = sizeof(level);
        if (sysctlbyname("kern.memorystatus_vm_pressure_level", &level, &size, nullptr, 0) == 0 &&
            level > 1)
            state.stopped = true;
        struct xsw_usage swap{};
        size = sizeof(swap);
        if (sysctlbyname("vm.swapusage", &swap, &size, nullptr, 0) == 0) {
            if (!state.sampled)
                state.initial_swap = swap.xsu_used;
            state.sampled = true;
            if (swap.xsu_used > state.initial_swap + ram / 64)
                state.stopped = true;
        }
        return state.stopped;
    }
};
#endif
