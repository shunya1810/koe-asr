#include "audio_decode.h"
int main(int argc, char **argv) {
    if (argc != 2)
        return 2;
    auto audio = asr::decode(argv[1]);
    return audio.sample_rate != 16000 || audio.mono.size() < 15000 || audio.mono.size() > 20000;
}
