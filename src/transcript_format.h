#pragma once
#include "diarization.h"
#include <array>
#include <cstdint>
#include <string>
#include <vector>
namespace asr {
struct TimedText {
    int64_t start_ms, end_ms;
    std::string text;
};
struct Transcript {
    std::string text, language, backend;
    std::vector<TimedText> segments, words;
    std::array<double, 5> timings{};
    std::vector<koe::Turn> turns;
    int status = 0;
    double audio_seconds = 0;
};
enum class Output { Text, Json, Srt, Vtt, ApiJson, ApiVerbose };
std::string render(const Transcript &, Output);
} // namespace asr
