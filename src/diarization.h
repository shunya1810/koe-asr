#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

namespace koe {
struct Turn {
    int64_t start_ms, end_ms;
    int32_t speaker;
};

inline int speaker_at(const std::vector<Turn> &turns, int64_t start, int64_t end) {
    int64_t best = 0;
    int speaker = 0;
    for (const auto &t : turns) {
        auto overlap = std::min(t.end_ms, end) - std::max(t.start_ms, start);
        if (overlap > best) {
            best = overlap;
            speaker = t.speaker;
        }
    }
    return speaker;
}

int diarize(const char *path, bool cpu, const std::vector<float> &pcm, int threads,
            std::vector<Turn> &turns);
} // namespace koe
