#pragma once
#include "memory_guard.h"
#include "transcribe_bridge.h"
#include <algorithm>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;
struct Options {
    fs::path root, model, speakers;
    std::string host = "127.0.0.1";
    int port = 8732, threads = std::clamp<int>(cores, 1, 4);
    bool api = false, browser = false, cpu = false;
};
struct Request {
    int language = KOE_LANG_JA, style = KOE_STYLE_VERBATIM, format = KOE_FORMAT_TXT;
    bool timestamps = false, speakers = false;
};
struct Engine {
    Options options;
    uint64_t id = 0;
    void open();
    void close();
    ~Engine() { close(); }
    std::string run(const std::vector<float> &, Request);
};
void serve(Engine &);
std::string chip();
