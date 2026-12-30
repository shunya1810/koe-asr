#include "transcript_format.h"
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <locale>
#include <sstream>
#include <stdexcept>

namespace asr {
namespace {
std::string json_string(const std::string &value) {
    std::string out = "\"";
    char code[7];
    for (unsigned char c : value) {
        switch (c) {
        case '"':
            out += "\\\"";
            break;
        case '\\':
            out += "\\\\";
            break;
        case '\n':
            out += "\\n";
            break;
        case '\r':
            out += "\\r";
            break;
        case '\t':
            out += "\\t";
            break;
        default:
            if (c < 32) {
                std::snprintf(code, sizeof(code), "\\u%04x", unsigned(c));
                out += code;
            } else
                out.push_back(char(c));
        }
    }
    return out + "\"";
}
void number(std::ostringstream &out, double v) {
    if (std::isfinite(v))
        out << std::setprecision(10) << v;
    else
        out << "null";
}
void array(std::ostringstream &out, const std::vector<TimedText> &rows) {
    out << "[";
    bool first = true;
    for (const auto &r : rows) {
        if (!first)
            out << ",";
        first = false;
        out << "{\"start_ms\":" << r.start_ms << ",\"end_ms\":" << r.end_ms
            << ",\"text\":" << json_string(r.text) << "}";
    }
    out << "]";
}
std::string clock(int64_t t, bool vtt) {
    if (t < 0)
        throw std::runtime_error("negative timestamp");
    const auto hours = t / 3600000;
    const auto minutes = (t / 60000) % 60;
    const auto seconds = (t / 1000) % 60;
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setfill('0') << std::setw(2) << hours << ':' << std::setw(2) << minutes << ':'
        << std::setw(2) << seconds << (vtt ? '.' : ',') << std::setw(3) << t % 1000;
    return out.str();
}
// Keep the segment text intact. Japanese alignment can omit punctuation
// and even whole characters, so concatenating word labels loses content.
std::vector<TimedText> subtitle_cues(const Transcript &transcript) {
    if (transcript.segments.empty())
        return transcript.words;
    std::vector<TimedText> result;
    size_t index = 0;
    for (const auto &segment : transcript.segments) {
        while (index < transcript.words.size() && transcript.words[index].start_ms < segment.start_ms)
            ++index;
        size_t first = index;
        while (index < transcript.words.size() && transcript.words[index].start_ms < segment.end_ms)
            ++index;
        size_t offset = 0;
        size_t search = 0;
        int64_t start = segment.start_ms;
        const auto mark = result.size();
        if (segment.end_ms - start > 6000) {
            for (size_t i = first; i < index; ++i) {
                const auto &word = transcript.words[i];
                if (word.text.empty())
                    continue;
                const auto pos = segment.text.find(word.text, search);
                if (pos == std::string::npos || word.end_ms > segment.end_ms ||
                    (i > first && word.start_ms < transcript.words[i - 1].start_ms)) {
                    // Ambiguous alignment: keep the original segment.
                    result.resize(mark);
                    start = segment.start_ms;
                    offset = 0;
                    break;
                }
                const auto gap = segment.text.substr(search, pos - search);
                const auto elapsed = word.start_ms - start;
                const bool punctuation =
                    gap.find("、") != std::string::npos || gap.find("。") != std::string::npos;
                if (pos > offset && (elapsed >= 6000 || (punctuation && elapsed >= 1500)) &&
                    segment.end_ms - word.start_ms >= 750) {
                    result.push_back({start, word.start_ms, segment.text.substr(offset, pos - offset)});
                    offset = pos;
                    start = word.start_ms;
                }
                search = pos + word.text.size();
            }
        }
        result.push_back({start, segment.end_ms, segment.text.substr(offset)});
    }
    return result;
}

std::string subtitle_text(const std::string &raw) {
    std::string s;
    // Never let transcript text create a blank separator, markup, or cue arrow.
    for (unsigned char c : raw) {
        if (c == '\r' || c == '\n' || c == '\t')
            s += ' ';
        else if (c == '&')
            s += "&amp;";
        else if (c == '<')
            s += "&lt;";
        else if (c == '>')
            s += "&gt;";
        else if (c >= 32)
            s += char(c);
    }
    return s;
}
} // namespace
std::string render(const Transcript &r, Output format) {
    if (format == Output::Text)
        return r.text + "\n";
    std::ostringstream out;
    out.imbue(std::locale::classic());
    if (format == Output::ApiJson || format == Output::ApiVerbose) {
        out << "{\"text\":" << json_string(r.text);
        if (format == Output::ApiVerbose) {
            out << ",\"task\":\"transcribe\",\"language\":" << json_string(r.language)
                << ",\"duration\":";
            number(out, r.audio_seconds);
            out << ",\"segments\":[";
            size_t index = 0;
            for (const auto &segment : r.segments) {
                if (index)
                    out << ',';
                out << "{\"id\":" << index++ << ",\"start\":" << segment.start_ms / 1000.0
                    << ",\"end\":" << segment.end_ms / 1000.0
                    << ",\"text\":" << json_string(segment.text) << "}";
            }
            out << "]";
        }
        return out.str() + "}\n";
    }
    if (format == Output::Json) {
        out << "{\"text\":" << json_string(r.text)
            << ",\"language\":" << (r.language.empty() ? "null" : json_string(r.language))
            << ",\"backend\":" << json_string(r.backend) << ",\"status\":" << r.status
            << ",\"complete\":" << (r.status == 0 ? "true" : "false") << ",\"audio_seconds\":";
        number(out, r.audio_seconds);
        out << ",\"segments\":";
        array(out, r.segments);
        out << ",\"words\":";
        array(out, r.words);
        static const char *names[] = {"open_ms", "run_ms", "mel_ms", "encode_ms", "decode_ms"};
        out << ",\"timings\":{";
        for (size_t i = 0; i < r.timings.size(); ++i) {
            if (i)
                out << ",";
            out << json_string(names[i]) << ":";
            number(out, r.timings[i]);
        }
        out << "}}\n";
        return out.str();
    }
    const bool vtt = format == Output::Vtt;
    if (!vtt && format != Output::Srt)
        throw std::runtime_error("unknown output format");
    if (vtt)
        out << "WEBVTT\n\n";
    const auto cues = subtitle_cues(r);
    if (cues.empty() && !r.text.empty())
        throw std::runtime_error(
            "no timestamp rows for nonempty transcript; refuse to invent subtitle times");
    size_t count = 0;
    int64_t prev_start = -1;
    for (const auto &cue : cues) {
        if (cue.start_ms < 0 || cue.end_ms <= cue.start_ms || cue.start_ms < prev_start)
            throw std::runtime_error("invalid subtitle timestamps");
        prev_start = cue.start_ms;
        auto value = subtitle_text(cue.text);
        if (value.empty())
            continue;
        if (auto speaker = koe::speaker_at(r.turns, cue.start_ms, cue.end_ms))
            value = "Speaker " + std::to_string(speaker) + ": " + value;
        if (!vtt)
            out << ++count << "\n";
        out << clock(cue.start_ms, vtt) << " --> " << clock(cue.end_ms, vtt) << "\n" << value << "\n\n";
    }
    if (out.str().empty() && !r.text.empty())
        throw std::runtime_error("no usable subtitle rows");
    return out.str();
}
} // namespace asr
