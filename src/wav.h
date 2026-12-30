#pragma once
#include <cstdint>
#include <filesystem>
#include <vector>

namespace asr {
struct Wave {
    uint32_t sample_rate;
    std::vector<float> mono;
};
/// Initial inference input contract: little-endian RIFF PCM16, 16 kHz mono.
/// Stops on malformed files. Does not silently resample or mix channels.
Wave read_wav(const std::filesystem::path &path);
} // namespace asr
