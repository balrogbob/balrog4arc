// ACE-Step 1.5 from the command line: a description and lyrics, one song.
// Usage: music --model FOLDER [--full FOLDER] --encoder FOLDER --vae FOLDER [--planner FOLDER] --prompt TEXT --out song.wav [--lyrics TEXT | --lyrics-file FILE] [--seconds N] [--bpm N] [--key "G major"]
//              [--beats 4] [--language en] [--seed N] [--shift 3] [--keep-caption] [--no-planner] [--limit seconds] [--device arc | cpu]
//              [--quality fast | full] [--steps 50] [--guidance 7]     --model: turbo, 8 steps. --full: the base model, slower and better; the last two are for it. One of them is enough.
//        music --serve --model ... --encoder ... --vae ... [--planner ...]     for serve/music.py; the protocol stands above serve() below.
#include <condition_variable>
#include <cstdio>
#include <fcntl.h>
#include <io.h>
#include <mutex>
#include <thread>
#include "pipeline_ace.hpp"
using namespace b4a; using namespace b4a::ace;

static std::string hex(const std::string& s) { std::string o; char b[3]; for (unsigned char c : s) { snprintf(b, 3, "%02x", c); o += b; } return o; }
static std::vector<int16_t> to16(const std::vector<float>& s) { std::vector<int16_t> o(s.size()); for (size_t i = 0; i < s.size(); i++) o[i] = int16_t(std::lrint(std::max(-1.0f, std::min(1.0f, s[i])) * 32767)); return o; }
// In: "make ID SECONDS BPM BEATS SHIFT SEED PLANNER FULLER FULL CAPTION_BYTES LYRICS_BYTES KEY_BYTES LANGUAGE_BYTES" and then the four texts (0 and empty: not set); "stop ID"; "quit".
// Out: one JSON object per line; texts are in hexadecimal. After {"ev":"song"} come its `bytes`: 16-bit samples, left and right in turn.
static int serve(const Files& f) {
    _setmode(_fileno(stdin), _O_BINARY); _setmode(_fileno(stdout), _O_BINARY); std::mutex m, out; std::condition_variable cv; std::vector<std::pair<long long, Request>> jobs; std::atomic<bool> quit{false}; std::atomic<long long> stop{-1};
    auto say = [&](const std::string& s) { std::lock_guard<std::mutex> l(out); fputs((s + "\n").c_str(), stdout); fflush(stdout); };
    std::thread([&] {
        auto line = [](std::string& s) { s.clear(); for (int c; (c = getchar()) != EOF;) { if (c == '\n') return true; s += char(c); } return false; }; auto text = [](size_t n) { std::string s(n, 0); if (n && fread(s.data(), 1, n, stdin) != n) throw std::runtime_error("cut off"); return s; };
        try { for (std::string s; line(s);) { std::istringstream in(s); std::string what; in >> what; long long id = 0; if (what == "quit") break; if (what == "stop") { in >> id; stop = id; }
            else if (what == "make") { Request r; int planner = 1, fuller = 1, full = 0; size_t a = 0, b = 0, c = 0, d = 0; in >> id >> r.plan.seconds >> r.plan.bpm >> r.plan.beats >> r.shift >> r.seed >> planner >> fuller >> full >> a >> b >> c >> d; if (!in || a > 1 << 20 || b > 1 << 20 || c > 100 || d > 100) break; r.planner = planner; r.fuller = fuller; r.full = full; r.plan.caption = text(a); r.lyrics = text(b); r.plan.key = text(c); r.plan.language = text(d); std::lock_guard<std::mutex> l(m); jobs.emplace_back(id, std::move(r)); cv.notify_one(); } } }
        catch (const std::exception&) {} { std::lock_guard<std::mutex> l(m); quit = true; } cv.notify_one(); }).detach();
    try {
        const auto t0 = std::chrono::steady_clock::now(); auto made = open_pipeline(f, [](const std::string& s) { fprintf(stderr, "%s\n", s.c_str()); fflush(stderr); }); Pipeline& p = *made; char b[600]; snprintf(b, sizeof b, "{\"ev\":\"ready\",\"vram_gib\":%.3f,\"seconds\":%.1f}", double(p.vram()) / (1 << 30), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()); say(b);
        while (true) { std::pair<long long, Request> j; { std::unique_lock<std::mutex> l(m); cv.wait(l, [&] { return quit || !jobs.empty(); }); if (quit) break; j = std::move(jobs.front()); jobs.erase(jobs.begin()); } const long long id = j.first;
            try { Times t; const auto sound = p.make(j.second, [&](const char* part, int i, int n) { snprintf(b, sizeof b, "{\"ev\":\"step\",\"id\":%lld,\"part\":\"%s\",\"at\":%d,\"of\":%d}", id, part, i, n); say(b); return !quit && stop != id; }, &t);
                if (sound.empty()) { say("{\"ev\":\"stopped\",\"id\":" + std::to_string(id) + "}"); continue; } const auto s = to16(sound); std::lock_guard<std::mutex> l(out);
                printf("{\"ev\":\"song\",\"id\":%lld,\"rate\":%d,\"bytes\":%zu,\"seconds\":%d,\"bpm\":%d,\"beats\":%d,\"key\":\"%s\",\"language\":\"%s\",\"caption\":\"%s\",\"vram_gib\":%.3f,\"full\":%s,\"load_s\":%.3f,\"plan_s\":%.3f,\"prompt_s\":%.3f,\"steps_s\":%.3f,\"decode_s\":%.3f}\n", id, RATE, s.size() * 2, p.plan.seconds, p.plan.bpm, p.plan.beats, hex(p.plan.key).c_str(), hex(p.plan.language).c_str(), hex(p.plan.caption).c_str(), double(p.vram()) / (1 << 30), j.second.full ? "true" : "false", t.load, t.plan, t.read, t.steps, t.decode); fwrite(s.data(), 2, s.size(), stdout); fflush(stdout); }
            catch (const sycl::exception&) { throw; }
            catch (const std::exception& e) { say("{\"ev\":\"failed\",\"id\":" + std::to_string(id) + ",\"hex\":\"" + hex(e.what()) + "\"}"); } }
    } catch (const std::exception& e) { fprintf(stderr, "ERROR: %s\n", e.what()); say("{\"ev\":\"fatal\",\"hex\":\"" + hex(e.what()) + "\"}"); std::_Exit(1); }
    fflush(stdout); return 0;
}
static void write_wav(const std::string& path, const std::vector<int16_t>& s) {
    std::ofstream o(std::filesystem::path(reinterpret_cast<const char8_t*>(path.c_str())), std::ios::binary); auto u32 = [&](uint32_t v) { o.write(reinterpret_cast<char*>(&v), 4); }; auto u16 = [&](uint16_t v) { o.write(reinterpret_cast<char*>(&v), 2); }; const uint32_t n = uint32_t(s.size() * 2);
    o << "RIFF"; u32(36 + n); o << "WAVEfmt "; u32(16); u16(1); u16(2); u32(RATE); u32(RATE * 4); u16(4); u16(16); o << "data"; u32(n); o.write(reinterpret_cast<const char*>(s.data()), n); if (!o) throw std::runtime_error("cannot write " + path); }
int main(int argc, char** argv) try {
    Files f; Request r; std::string out, quality; int limit = 600; bool serving = false; auto inside = [](const std::string& v, const char* n) { return v.size() > 12 && v.substr(v.size() - 12) == ".safetensors" ? v : v + "/" + n; };
    for (int i = 1; i < argc; i++) { const std::string a = argv[i]; if (a == "--serve") { serving = true; continue; } if (a == "--no-planner") { r.planner = false; continue; } if (a == "--keep-caption") { r.fuller = false; continue; } if (i + 1 >= argc) throw std::runtime_error(a + " needs a value"); const std::string v = argv[++i];
        if (a == "--model") f.model = inside(v, "model.safetensors"); else if (a == "--full") f.full = inside(v, "model.safetensors"); else if (a == "--quality") { if (v != "fast" && v != "full") throw std::runtime_error("the quality is fast or full"); quality = v; } else if (a == "--steps") r.steps = std::stoi(v); else if (a == "--guidance") r.guidance = std::stof(v); else if (a == "--encoder") f.encoder = inside(v, "model.safetensors"); else if (a == "--vae") f.vae = inside(v, "diffusion_pytorch_model.safetensors"); else if (a == "--planner") f.planner = inside(v, "model.safetensors");
        else if (a == "--prompt") r.plan.caption = v; else if (a == "--lyrics") r.lyrics = v; else if (a == "--lyrics-file") { std::ifstream l(std::filesystem::path(reinterpret_cast<const char8_t*>(v.c_str())), std::ios::binary); if (!l) throw std::runtime_error("cannot read " + v); r.lyrics.assign(std::istreambuf_iterator<char>(l), {}); std::erase(r.lyrics, '\r'); }
        else if (a == "--device") f.device = v; else if (a == "--seconds") r.plan.seconds = std::stoi(v); else if (a == "--bpm") r.plan.bpm = std::stoi(v); else if (a == "--key") r.plan.key = v; else if (a == "--beats") r.plan.beats = std::stoi(v); else if (a == "--language") r.plan.language = v; else if (a == "--seed") r.seed = std::stoull(v); else if (a == "--shift") r.shift = std::stoi(v); else if (a == "--limit") limit = std::stoi(v); else if (a == "--out") out = v; else throw std::runtime_error("unknown option " + a); }
    auto beside = [](const std::string& p, const char* n) { return p.substr(0, p.find_last_of("/\\")) + "/" + n; };
    if (!f.model.empty()) { std::ifstream c(std::filesystem::path(reinterpret_cast<const char8_t*>(beside(f.model, "config.json").c_str()))); std::string s(std::istreambuf_iterator<char>(c), {}); std::erase_if(s, [](char x) { return x == ' '; }); if (s.find("\"is_turbo\":false") != std::string::npos) { if (f.full.empty()) f.full = f.model; f.model.clear(); } }  // the files look alike, so the model says itself which it is
    if ((f.model.empty() && f.full.empty()) || f.encoder.empty() || f.vae.empty() || (out.empty() && !serving)) throw std::runtime_error("--model or --full, --encoder, --vae and --out are needed"); f.silence = beside(f.model.empty() ? f.full : f.model, "silence_latent.pt"); r.full = quality.empty() ? f.model.empty() : quality == "full"; if (serving) return serve(f); if (f.planner.empty()) r.planner = false;
    std::thread([limit] { std::this_thread::sleep_for(std::chrono::seconds(limit)); fputs("stopped: over the time limit\n", stderr); std::_Exit(3); }).detach(); auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double t0 = now(); auto made = open_pipeline(f, [](const std::string& s) { printf("%s\n", s.c_str()); fflush(stdout); }); Pipeline& p = *made; printf("loaded in %.1f s\n", now() - t0); fflush(stdout); t0 = now(); Times t; const auto s = p.make(r, [](const char*, int, int) { return true; }, &t);
    printf("%s\nplan %.2f s, prompt %.2f s, steps %.2f s, decoding %.2f s, together %.2f s for %d s of music; %.2f GiB of %s\n", plan_text(p.plan).c_str(), t.plan, t.read, t.steps, t.decode, now() - t0, p.plan.seconds, double(p.vram()) / (1 << 30), f.device == "cpu" ? "system RAM" : "video memory"); write_wav(out, to16(s)); return 0;
} catch (const std::exception& e) { fprintf(stderr, "error: %s\n", e.what()); return 1; }
