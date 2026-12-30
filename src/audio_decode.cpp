#include "audio_decode.h"
#include <cstdlib>
#include <spawn.h>
#include <stdexcept>
#include <sys/wait.h>
#include <unistd.h>
extern char **environ;

namespace asr {
TempDir::TempDir() {
    auto name = (std::filesystem::temp_directory_path() / "koe-asr.XXXXXX").string();
    if (!mkdtemp(name.data()))
        throw std::runtime_error("Cannot create temporary directory");
    path = name;
}
TempDir::~TempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
}
Wave decode(const std::filesystem::path &path) {
    if (!std::filesystem::is_regular_file(path))
        throw std::runtime_error("Missing file: " + path.string());
    try {
        return read_wav(path);
    } catch (const std::runtime_error &) { /* Other containers and sample formats use Core Audio. */
    }
    TempDir temp;
    auto input = std::filesystem::absolute(path).string();
    auto output = (temp.path / "decoded.wav").string();
    const char *args[] = {"/usr/bin/afconvert", "-f",           "WAVE", "-d", "LEI16@16000", "-c", "1",
                          input.c_str(),        output.c_str(), nullptr};
    pid_t pid;
    if (posix_spawn(&pid, args[0], nullptr, nullptr, const_cast<char **>(args), environ))
        throw std::runtime_error("Cannot start afconvert");
    int status;
    while (waitpid(pid, &status, 0) < 0)
        if (errno != EINTR)
            throw std::runtime_error("Cannot wait for afconvert");
    if (!WIFEXITED(status) || WEXITSTATUS(status))
        throw std::runtime_error("Cannot decode audio");
    return read_wav(output);
}
} // namespace asr
