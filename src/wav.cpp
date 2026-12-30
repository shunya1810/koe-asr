#include "wav.h"
#include <algorithm>
#include <array>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string_view>
namespace asr {
static uint16_t u16(const unsigned char *p) { return uint16_t(p[0]) | uint16_t(p[1]) << 8; }
static uint32_t u32(const unsigned char *p) {
    return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
}
static void read_exact(std::istream &s, unsigned char *p, size_t n) {
    if (!s.read(reinterpret_cast<char *>(p), std::streamsize(n)))
        throw std::runtime_error("truncated WAV");
}
Wave read_wav(const std::filesystem::path &path) {
    std::ifstream f(path, std::ios::binary);
    if (!f)
        throw std::runtime_error("cannot open WAV");
    const auto file_size = std::filesystem::file_size(path);
    unsigned char header[12];
    read_exact(f, header, sizeof(header));
    if (std::string_view(reinterpret_cast<char *>(header), 4) != "RIFF" ||
        std::string_view(reinterpret_cast<char *>(header + 8), 4) != "WAVE")
        throw std::runtime_error("expected RIFF WAVE");
    uint64_t end = uint64_t(u32(header + 4)) + 8;
    if (end < 12 || end > file_size)
        throw std::runtime_error("invalid RIFF size");
    uint64_t pos = 12, data_pos = 0, data_bytes = 0;
    bool fmt = false, data = false;
    while (pos < end) {
        if (end - pos < 8)
            throw std::runtime_error("truncated chunk header");
        unsigned char h[8];
        read_exact(f, h, 8);
        const std::string_view kind(reinterpret_cast<char *>(h), 4);
        uint64_t len = u32(h + 4);
        pos += 8;
        uint64_t next = pos + len + (len & 1);
        if (next > end)
            throw std::runtime_error("truncated chunk");
        if (kind == "fmt ") {
            if (fmt || len < 16)
                throw std::runtime_error("invalid fmt chunk");
            unsigned char b[16];
            read_exact(f, b, 16);
            bool pcm = u16(b) == 1;
            if (u16(b) == 0xfffe && len >= 40) {
                unsigned char ext[24];
                read_exact(f, ext, sizeof ext);
                pcm = u16(ext) >= 22 && u16(ext + 2) == 16 && u32(ext + 8) == 1;
            }
            if (!pcm || u16(b + 2) != 1 || u32(b + 4) != 16000 || u32(b + 8) != 32000 ||
                u16(b + 12) != 2 || u16(b + 14) != 16)
                throw std::runtime_error("expected PCM16 16 kHz mono WAV");
            fmt = true;
        } else if (kind == "data") {
            if (data || len % 2)
                throw std::runtime_error("invalid data chunk");
            data = true;
            data_pos = pos;
            data_bytes = len;
        }
        f.seekg(static_cast<std::streamoff>(next));
        if (!f)
            throw std::runtime_error("invalid chunk offset");
        pos = next;
    }
    if (!fmt || !data || data_bytes == 0)
        throw std::runtime_error("missing fmt or nonempty data");
    // Safety cap: 2 hours, larger inputs will need streaming ingestion.
    if (data_bytes > uint64_t(16000) * 2 * 7200)
        throw std::runtime_error("WAV exceeds 2 hour input limit");
    Wave out{16000, std::vector<float>(size_t(data_bytes / 2))};
    f.seekg(static_cast<std::streamoff>(data_pos));
    std::array<unsigned char, 8192> buffer{};
    for (size_t i = 0; i < out.mono.size();) {
        const size_t n = std::min(buffer.size() / 2, out.mono.size() - i);
        read_exact(f, buffer.data(), n * 2);
        for (size_t j = 0; j < n; ++j) {
            int32_t value = u16(buffer.data() + j * 2);
            if (value >= 32768)
                value -= 65536;
            out.mono[i + j] = float(value) / 32768.0f;
        }
        i += n;
    }
    return out;
}
} // namespace asr
