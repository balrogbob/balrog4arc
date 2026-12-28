// Cuts objects out of pictures with BiRefNet, on the graphics card. serve/cutouts.py runs it, one process for each request, so that no video memory stays taken.
// Usage: cutout --model birefnet.safetensors < pictures > masks      pictures: 1024 x 1024 x 3 bytes each, as many as come; masks: 1024 x 1024 bytes each, 255 where the object is.
//        cutout --model M --test case.safetensors                    case: rgb [1024][1024][3] and want [1024][1024], the reference's values before the sigmoid
#include <chrono>
#include <cstdio>
#include <fcntl.h>
#include <io.h>
#include "engine_cutout.hpp"
using namespace b4a; using namespace b4a::cutout;
int main(int argc, char** argv) try {
    std::string model, test; int limit = 120; for (int i = 1; i + 1 < argc; i += 2) { const std::string a = argv[i]; if (a == "--model") model = argv[i + 1]; else if (a == "--test") test = argv[i + 1]; else if (a == "--limit") limit = std::stoi(argv[i + 1]); else throw std::runtime_error("unknown option " + a); }
    if (model.empty()) throw std::runtime_error("--model is needed"); std::thread([limit] { std::this_thread::sleep_for(std::chrono::seconds(limit)); fputs("error: over the time limit\n", stderr); std::_Exit(3); }).detach();
    const auto t0 = std::chrono::steady_clock::now(); const auto now = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }; const size_t N = size_t(SIDE) * SIDE; std::vector<uint8_t> in(N * 3);
    if (!test.empty()) { SafeTensors c(test); const auto rgb = c.floats("rgb"), want = c.floats("want"); if (rgb.size() != N * 3 || want.size() != N) throw std::runtime_error("the case has an unexpected size"); for (size_t i = 0; i < in.size(); i++) in[i] = uint8_t(rgb[i]); Cutter k(open_unit(), model); printf("loaded in %.2f s\n", now());
        for (int i = 0; i < 3; i++) { const double t = now(); k.cut(in.data()); printf("a picture: %.3f s\n", now() - t); } double worst = 0, sum = 0; size_t other = 0; for (size_t i = 0; i < N; i++) { const double a = 1 / (1 + std::exp(-k.logits[i])), b = 1 / (1 + std::exp(-want[i])), d = std::fabs(a - b); worst = std::max(worst, d); sum += d; other += (a > 0.5) != (b > 0.5); }
        printf("against the reference: mean difference %.6f, largest %.4f, %zu of %zu pixels on the other side; up to %.2f GiB of video memory\n", sum / N, worst, other, N, double(k.vram()) / (1 << 30)); return sum / N < 0.002 && other < N / 1000 ? 0 : 1; }
    _setmode(_fileno(stdin), _O_BINARY); _setmode(_fileno(stdout), _O_BINARY); Cutter k(open_unit(), model); while (fread(in.data(), 1, in.size(), stdin) == in.size()) { const auto m = k.cut(in.data()); fwrite(m.data(), 1, m.size(), stdout); fflush(stdout); }
    return 0;
} catch (const std::exception& e) { fprintf(stderr, "error: %s\n", e.what()); return 1; }
