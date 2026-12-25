// SeedVR2 from the command line: a picture in, a larger one with more detail out.
// Usage: upscale --model M --vae V --in picture.ppm --out larger.ppm [--scale 4 | --size 4096x4096] [--seed N] [--limit seconds]
#include <cstdio>
#include "upscale_seedvr.hpp"
using namespace b4a; using namespace b4a::moss;
int main(int argc, char** argv) try {
    std::map<std::string, std::string> o{{"--scale", "4"}, {"--seed", "0"}, {"--limit", "300"}}; for (int i = 1; i + 1 < argc; i += 2) o[argv[i]] = argv[i + 1]; for (const char* n : {"--model", "--vae", "--in", "--out"}) if (!o.count(n)) throw std::runtime_error(std::string(n) + " is needed");
    const int limit = std::stoi(o["--limit"]); std::thread([limit] { std::this_thread::sleep_for(std::chrono::seconds(limit)); fputs("stopped: over the time limit\n", stderr); std::_Exit(3); }).detach();
    std::ifstream f(o["--in"], std::ios::binary); std::string kind; int w = 0, h = 0, top = 0; f >> kind >> w >> h >> top; f.get(); if (!f || kind != "P6" || top != 255 || w < 1 || h < 1 || w > 16384 || h > 16384) throw std::runtime_error("--in must be a P6 .ppm picture"); std::vector<uint8_t> in(size_t(w) * h * 3); f.read(reinterpret_cast<char*>(in.data()), std::streamsize(in.size())); if (!f) throw std::runtime_error("the picture is cut off");
    int W = int(std::lround(w * std::stof(o["--scale"]))), H = int(std::lround(h * std::stof(o["--scale"]))); if (o.count("--size") && sscanf(o["--size"].c_str(), "%dx%d", &W, &H) != 2) throw std::runtime_error("--size is WIDTHxHEIGHT");
    auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }; double t0 = now(); Upscaler u(open_unit(), o["--model"], o["--vae"]); printf("loaded in %.1f s, %.2f GiB of video memory\n", now() - t0, double(u.vram()) / (1 << 30)); fflush(stdout);
    UpscaleTimes t; t0 = now(); const auto out = u.run(in.data(), h, w, H, W, std::stoull(o["--seed"]), {}, &t); printf("%d x %d to %d x %d: encoding %.2f s, step %.2f s, decoding %.2f s, together %.2f s\n", w, h, W, H, t.encode, t.step, t.decode, now() - t0);
    std::ofstream g(o["--out"], std::ios::binary); g << "P6\n" << W << " " << H << "\n255\n"; g.write(reinterpret_cast<const char*>(out.data()), std::streamsize(out.size())); if (!g) throw std::runtime_error("cannot write " + o["--out"]); return 0;
} catch (const std::exception& e) { fprintf(stderr, "error: %s\n", e.what()); return 1; }
