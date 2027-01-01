// MOSS-Image from the command line: one prompt, one picture.
// Usage: moss --model M --encoder E --vae V --tokenizer FOLDER --prompt TEXT --out picture.ppm [--size 1024x1024] [--steps 8] [--cfg 1] [--sampler euler|er_sde]
//             [--negative TEXT] [--seed N] [--model2 FILE --share 0.5] [--lora FILE[=strength]] ... [--limit seconds] [--latent FILE] [--device arc|cpu]
//        moss --serve [--later] --model M --encoder E --vae V --tokenizer FOLDER     for serve/images.py; the protocol stands above serve() below.
#include <condition_variable>
#include <cstdio>
#include <fcntl.h>
#include <io.h>
#include "pipeline_moss.hpp"
#ifndef MOSS_XE
#include "upscale_seedvr.hpp"
#include "pipeline_anima.hpp"
#include "engine_depth.hpp"
#endif
using namespace b4a; using namespace b4a::moss;

// In: "make ID WIDTH HEIGHT STEPS CFG SAMPLER SEED PROMPT_BYTES NEGATIVE_BYTES LORAS MODEL_BYTES VAE_BYTES STRENGTH SOURCE MASK SMALL_WIDTH SMALL_HEIGHT [MODEL2_BYTES SHARE [STEERS]]", then the two texts, the paths of the image model and the VAE (0 bytes: those of the start) and of a second image model that makes up SHARE (0 to 1) of the result, then per LoRA "STRENGTH PATH_BYTES" and the path, then if SOURCE is 1 the WIDTH x HEIGHT x 3 bytes of the picture to start from, and if MASK is 1 a byte for each 16 x 16 pixels, 1 where it may change, and SMALL_WIDTH x SMALL_HEIGHT x 3 bytes of AnyPaint's reference (0 0: none), then per control file (STEERS) "STRENGTH PATH_BYTES PICTURE [MAP UNTIL]" (MAP and UNTIL: as in Request::Steer), the path, and if PICTURE is 1 the WIDTH x HEIGHT x 3 bytes it goes by; "stop ID"; "pace MS";
// "enlarge ID WIDTH HEIGHT NEW_WIDTH NEW_HEIGHT SEED MODEL_BYTES VAE_BYTES", then the paths of SeedVR2 and its VAE, then the picture: only on the Arc. Its steps count percent;
// "depth ID WIDTH HEIGHT FINE MODEL_BYTES", then the path of Depth Anything 3 and the picture: its depth map, white is near. FINE 1: looks at it with the shorter side at 504, not the longer one; only on the Arc;
// "quit". Out: one JSON object per line. After {"ev":"image"} come its width x height x 3 bytes.
// --family anima (or anima-int8): Anima instead of MOSS-Image, with --tokenizer2, T5's tokenizer.json. Only on the Arc.
static std::unique_ptr<Pipeline> open_any(const Files& f, std::function<void(const std::string&)> say) {
    if (f.family.empty()) return open_pipeline(f, ROOM, say);
#ifndef MOSS_XE
    if (f.device == "arc") return std::make_unique<anima::Pipeline>(f, say);
#endif
    throw std::runtime_error("Anima runs on the Arc graphics card only");
}
static std::string hex(const std::string& s) { std::string o; char b[3]; for (unsigned char c : s) { snprintf(b, 3, "%02x", c); o += b; } return o; }
static int serve(const Files& f) {
    _setmode(_fileno(stdin), _O_BINARY); _setmode(_fileno(stdout), _O_BINARY); std::mutex m, out; std::condition_variable cv; std::vector<std::pair<long long, Request>> jobs; std::atomic<bool> quit{false}; std::atomic<long long> stop{-1}; std::atomic<int> pace{0};
    auto say = [&](const std::string& s) { std::lock_guard<std::mutex> l(out); fputs((s + "\n").c_str(), stdout); fflush(stdout); };
    std::thread([&] {
        auto line = [](std::string& s) { s.clear(); for (int c; (c = getchar()) != EOF;) { if (c == '\n') return true; s += char(c); } return false; }; auto text = [](size_t n) { std::string s(n, 0); if (n && fread(s.data(), 1, n, stdin) != n) throw std::runtime_error("cut off"); return s; };
        try { for (std::string s; line(s);) { std::istringstream in(s); std::string what; in >> what; long long id = 0;
            if (what == "quit") break; if (what == "pace") { int v = 0; in >> v; pace = v; } else if (what == "stop") { in >> id; stop = id; }
            else if (what == "enlarge") { Request r; size_t c = 0, d = 0; in >> id >> r.width >> r.height >> r.up_w >> r.up_h >> r.seed >> c >> d; if (!in || r.width < 16 || r.height < 16 || r.width > 16384 || r.height > 16384 || r.up_w < 64 || r.up_h < 64 || r.up_w > 16384 || r.up_h > 16384 || !c || !d || c > 32768 || d > 32768) break; r.model = text(c); r.vae = text(d); const auto s = text(size_t(r.width) * r.height * 3); r.source.assign(s.begin(), s.end()); std::lock_guard<std::mutex> l(m); jobs.emplace_back(id, std::move(r)); cv.notify_one(); }
            else if (what == "depth") { Request r; size_t c = 0; in >> id >> r.width >> r.height >> r.fine >> c; if (!in || r.width < 16 || r.height < 16 || r.width > 16384 || r.height > 16384 || !c || c > 32768) break; r.depth = text(c); const auto s = text(size_t(r.width) * r.height * 3); r.source.assign(s.begin(), s.end()); std::lock_guard<std::mutex> l(m); jobs.emplace_back(id, std::move(r)); cv.notify_one(); }
            else if (what == "make") { Request r; int sampler = 0; int src = 0, mask = 0; size_t a = 0, b = 0, n = 0, c = 0, d = 0, e = 0, steers = 0; in >> id >> r.width >> r.height >> r.steps >> r.cfg >> sampler >> r.seed >> a >> b >> n >> c >> d >> r.strength >> src >> mask >> r.small_w >> r.small_h; if (!in || r.small_w < 0 || r.small_h < 0 || r.small_w > 768 || r.small_h > 768 || r.width < 16 || r.height < 16 || r.width > 4096 || r.height > 4096 || a > 1 << 20 || b > 1 << 20 || n > 64 || c > 32768 || d > 32768) break; r.er_sde = sampler == 1; r.prompt = text(a); r.negative = text(b); r.model = text(c); r.vae = text(d); if (std::string s; in >> e) { if (e > 32768 || !(in >> s)) break; r.share = std::strtof(s.c_str(), nullptr); if (!(in >> steers)) steers = 0; if (steers > 4) break; r.second = text(e); }
                for (size_t i = 0; i < n; i++) { std::string h; if (!line(h)) throw std::runtime_error("cut off"); std::istringstream l(h); float k = 0; size_t c = 0; l >> k >> c; if (!l || c > 32768) throw std::runtime_error("bad request"); r.loras.push_back({text(c), k}); }
                if (src) { const auto s = text(size_t(r.width) * r.height * 3); r.source.assign(s.begin(), s.end()); } if (mask) { const auto s = text(size_t(r.width / 16) * (r.height / 16)); r.mask.assign(s.begin(), s.end()); } if (r.small_w) { const auto s = text(size_t(r.small_w) * r.small_h * 3); r.small.assign(s.begin(), s.end()); }
                for (size_t i = 0; i < steers; i++) { std::string h; if (!line(h)) throw std::runtime_error("cut off"); std::istringstream l(h); Request::Steer c; size_t n = 0; int own = 0; l >> c.strength >> n >> own; if (l && !(l >> c.map >> c.until)) { c.map = 0; c.until = 1; l.clear(); } if (!l || !n || n > 32768) throw std::runtime_error("bad request"); c.path = text(n); if (own) { const auto s = text(size_t(r.width) * r.height * 3); c.picture.assign(s.begin(), s.end()); } r.steers.push_back(std::move(c)); }
                std::lock_guard<std::mutex> l(m); jobs.emplace_back(id, std::move(r)); cv.notify_one(); } } }
        catch (const std::exception&) {} { std::lock_guard<std::mutex> l(m); quit = true; } cv.notify_one(); }).detach();
    try {
        const auto t0 = std::chrono::steady_clock::now(); auto made = open_any(f, [](const std::string& s) { fprintf(stderr, "%s\n", s.c_str()); fflush(stderr); }); Pipeline& p = *made; char b[400];
#ifndef MOSS_XE
        std::unique_ptr<Upscaler> larger;  // it and the image model take turns in video memory
        std::unique_ptr<depth::Depth> deep; std::string deep_path;  // small enough to stay beside Anima, but not beside MOSS-Image
#endif
         snprintf(b, sizeof b, "{\"ev\":\"ready\",\"vram_gib\":%.3f,\"seconds\":%.1f}", double(p.vram()) / (1 << 30), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()); say(b);
        while (true) { std::pair<long long, Request> j; { std::unique_lock<std::mutex> l(m); cv.wait(l, [&] { return quit || !jobs.empty(); }); if (quit) break; j = std::move(jobs.front()); jobs.erase(jobs.begin()); } const long long id = j.first;
            try { if (!j.second.depth.empty()) {
#ifdef MOSS_XE
                throw std::runtime_error("depth maps can only be made on the Arc graphics card"); }
#else
                const auto& r = j.second; if (f.device != "arc") throw std::runtime_error("depth maps can only be made on the Arc graphics card"); auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }; const double t0 = now();
                if (!deep || deep_path != r.depth) { larger.reset(); deep.reset(); if (f.family.empty()) p.rest(); fprintf(stderr, "loading Depth Anything 3\n"); fflush(stderr); deep = std::make_unique<depth::Depth>(open_unit(), r.depth); deep_path = r.depth; } const double load = now() - t0; const auto rgb = deep->map(r.source.data(), r.height, r.width, r.fine);
                std::lock_guard<std::mutex> l(out); printf("{\"ev\":\"image\",\"id\":%lld,\"width\":%d,\"height\":%d,\"vram_gib\":%.3f,\"load_s\":%.3f,\"loras_s\":0,\"prompt_s\":0,\"encode_s\":0,\"steps_s\":%.3f,\"decode_s\":0}\n", id, r.width, r.height, double(p.vram() + deep->vram()) / (1 << 30), load, now() - t0 - load); fwrite(rgb.data(), 1, rgb.size(), stdout); fflush(stdout); continue; }
#endif
                if (j.second.up_w) {
#ifdef MOSS_XE
                throw std::runtime_error("pictures can only be enlarged on the Arc graphics card");
#else
                const auto& r = j.second; if (f.device != "arc") throw std::runtime_error("pictures can only be enlarged on the Arc graphics card"); auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }; UpscaleTimes t; int told = -1;
                const auto tell = [&](float part) { const int v = int(part * 100); if (v != told) { told = v; snprintf(b, sizeof b, "{\"ev\":\"step\",\"id\":%lld,\"at\":%d,\"of\":100}", id, v); say(b); } if (int w = pace) std::this_thread::sleep_for(std::chrono::milliseconds(w)); return !quit && stop != id; };
                const double t0 = now(); tell(0); if (!larger || !larger->is(r.model, r.vae)) { p.rest(); deep.reset(); larger.reset(); larger = std::make_unique<Upscaler>(open_unit(), r.model, r.vae); } const double load = now() - t0; const auto rgb = larger->run(r.source.data(), r.height, r.width, r.up_h, r.up_w, r.seed, tell, &t);
                if (rgb.empty()) { say("{\"ev\":\"stopped\",\"id\":" + std::to_string(id) + "}"); continue; } std::lock_guard<std::mutex> l(out);
                printf("{\"ev\":\"image\",\"id\":%lld,\"width\":%d,\"height\":%d,\"vram_gib\":%.3f,\"load_s\":%.3f,\"loras_s\":0,\"prompt_s\":0,\"encode_s\":%.3f,\"steps_s\":%.3f,\"decode_s\":%.3f}\n", id, r.up_w, r.up_h, double(larger->vram()) / (1 << 30), load, t.encode, t.step, t.decode); fwrite(rgb.data(), 1, rgb.size(), stdout); fflush(stdout); continue; }
                larger.reset(); if (f.family.empty()) deep.reset(); {
#endif
                } Times t; auto rgb = p.make(j.second, [&](int i, int n) { snprintf(b, sizeof b, "{\"ev\":\"step\",\"id\":%lld,\"at\":%d,\"of\":%d}", id, i, n); say(b); if (int w = pace) std::this_thread::sleep_for(std::chrono::milliseconds(w)); return !quit && stop != id; }, &t);
                if (rgb.empty()) { say("{\"ev\":\"stopped\",\"id\":" + std::to_string(id) + "}"); continue; } std::lock_guard<std::mutex> l(out);
                printf("{\"ev\":\"image\",\"id\":%lld,\"width\":%d,\"height\":%d,\"vram_gib\":%.3f,\"load_s\":%.3f,\"loras_s\":%.3f,\"prompt_s\":%.3f,\"encode_s\":%.3f,\"steps_s\":%.3f,\"decode_s\":%.3f}\n", id, j.second.width, j.second.height, double(p.vram()) / (1 << 30), t.load, t.loras, t.read, t.encode, t.steps, t.decode); fwrite(rgb.data(), 1, rgb.size(), stdout); fflush(stdout); }
            catch (const sycl::exception&) { throw; }
            catch (const std::exception& e) { say("{\"ev\":\"failed\",\"id\":" + std::to_string(id) + ",\"hex\":\"" + hex(e.what()) + "\"}"); } }
    } catch (const std::exception& e) { fprintf(stderr, "ERROR: %s\n", e.what()); say("{\"ev\":\"fatal\",\"hex\":\"" + hex(e.what()) + "\"}"); std::_Exit(1); }
    fflush(stdout); return 0;
}
int main(int argc, char** argv) try {
    Files f; Request r; std::string out, latent; int limit = 300; bool serving = false, sized = false; for (int i = 1; i < argc; i++) { const std::string a = argv[i]; if (a == "--serve") { serving = true; continue; } if (a == "--later") { f.later = true; continue; } if (i + 1 >= argc) throw std::runtime_error(a + " needs a value"); const std::string v = argv[++i];
        if (a == "--model") f.model = v; else if (a == "--encoder") f.encoder = v; else if (a == "--vae") f.vae = v; else if (a == "--tokenizer") f.tokenizer = v; else if (a == "--tokenizer2") f.second_tokenizer = v; else if (a == "--family") { if (v != "anima" && v != "anima-int8") throw std::runtime_error("families: anima, anima-int8"); f.family = v; } else if (a == "--model2") r.second = v; else if (a == "--share") r.share = std::stof(v); else if (a == "--device") f.device = v; else if (a == "--prompt") r.prompt = v; else if (a == "--negative") r.negative = v; else if (a == "--out") out = v; else if (a == "--steps") r.steps = std::stoi(v); else if (a == "--cfg") r.cfg = std::stof(v); else if (a == "--seed") r.seed = std::stoull(v); else if (a == "--limit") limit = std::stoi(v); else if (a == "--latent") latent = v;
        else if (a == "--sampler") { if (v != "euler" && v != "er_sde") throw std::runtime_error("samplers: euler, er_sde"); r.er_sde = v == "er_sde"; } else if (a == "--size") { if (sscanf(v.c_str(), "%dx%d", &r.width, &r.height) != 2) throw std::runtime_error("--size is WIDTHxHEIGHT"); sized = true; }
        else if (a == "--lora") { const size_t e = v.rfind('='); const bool s = e != std::string::npos && v.find_first_not_of("0123456789.-", e + 1) == std::string::npos && e + 1 < v.size(); r.loras.push_back({s ? v.substr(0, e) : v, s ? std::stof(v.substr(e + 1)) : 1.0f}); } else throw std::runtime_error("unknown option " + a); }
    if (!(serving && f.later)) if (f.model.empty() || f.encoder.empty() || f.vae.empty() || f.tokenizer.empty() || (out.empty() && !serving)) throw std::runtime_error("--model, --encoder, --vae, --tokenizer and --out are needed"); if (serving) return serve(f); if (!sized && f.device == "cpu") r.width = r.height = 512;
    std::thread([limit] { std::this_thread::sleep_for(std::chrono::seconds(limit)); fputs("stopped: over the time limit\n", stderr); std::_Exit(3); }).detach();
    auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }; double t0 = now(); auto made = open_any(f, [](const std::string& s) { printf("%s\n", s.c_str()); fflush(stdout); }); Pipeline& p = *made; printf("loaded in %.1f s, %.2f GiB of %s\n", now() - t0, double(p.vram()) / (1 << 30), f.device == "cpu" ? "system RAM" : "video memory"); fflush(stdout); t0 = now();
    Times t; auto rgb = p.make(r, [&](int i, int n) { printf("step %d of %d, %.2f s\n", i, n, now() - t0); fflush(stdout); return true; }, &t); printf("LoRAs %.2f s, prompt %.2f s, steps %.2f s (%.2f each), decoding %.2f s, together %.2f s\n", t.loras, t.read, t.steps, t.steps / r.steps, t.decode, now() - t0);
    std::ofstream o(out, std::ios::binary); o << "P6\n" << r.width << " " << r.height << "\n255\n"; o.write(reinterpret_cast<char*>(rgb.data()), std::streamsize(rgb.size())); if (!o) throw std::runtime_error("cannot write " + out);
    if (!latent.empty()) { std::ofstream l(latent, std::ios::binary); l.write(reinterpret_cast<const char*>(p.last.data()), std::streamsize(p.last.size() * 4)); } return 0;
} catch (const std::exception& e) { fprintf(stderr, "error: %s\n", e.what()); return 1; }
