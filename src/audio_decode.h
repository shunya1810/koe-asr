#pragma once
#include "wav.h"

namespace asr {
struct TempDir {
    std::filesystem::path path;
    TempDir();
    ~TempDir();
    TempDir(const TempDir &) = delete;
};
Wave decode(const std::filesystem::path &);
} // namespace asr
