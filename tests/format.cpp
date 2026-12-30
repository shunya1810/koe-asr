#include "transcript_format.h"
#include <iostream>
using namespace asr;
int main() {
    Transcript t;
    t.text = "会話\"A\"";
    t.segments = {{1234, 2500, t.text}};
    if (render(t, Output::Text) != t.text + "\n")
        return 1;
    if (render(t, Output::Json).find(R"("text":"会話\"A\"")") == std::string::npos)
        return 2;
    if (render(t, Output::Srt) != "1\n00:00:01,234 --> 00:00:02,500\n" + t.text + "\n\n")
        return 3;
    if (render(t, Output::Vtt) != "WEBVTT\n\n00:00:01.234 --> 00:00:02.500\n" + t.text + "\n\n")
        return 4;
    t.turns = {{1500, 2300, 2}};
    if (render(t, Output::Vtt).find("Speaker 2: ") == std::string::npos) return 6;
    if (render(t, Output::ApiJson) != R"({"text":"会話\"A\""})" + std::string("\n")) return 7;
    t.segments.clear();
    try {
        render(t, Output::Srt);
        return 5;
    } catch (const std::runtime_error &) {
    }
}
