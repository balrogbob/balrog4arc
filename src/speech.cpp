// Qwen3-TTS from the command line: a text, spoken.
// Usage: speech [--ready FOLDER] [--design FOLDER] [--clone FOLDER] --text TEXT --out speech.wav [--language english] [--seed N] [--heat 0.9] [--frames N] [--limit seconds]
//               --voice ryan [--how "very happy"]          a ready-made voice (CustomVoice)
//               --describe "an old man, slow and hoarse"   a voice made after a description (VoiceDesign)
//               --clip voice.wav [--clip-text TEXT]        the voice in a recording, 24 kHz, 16 bits, one channel (Base); nearer to it with the words that are spoken there
//        speech --serve [--ready ...] [--design ...] [--clone ...]     for serve/speech.py; the protocol stands above serve() below.
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <fcntl.h>
#include <io.h>
#include <mutex>
#include <thread>
#include "pipeline_tts.hpp"
using namespace b4a; using namespace b4a::tts;

static std::string hex(const std::string& s) { std::string o; char b[3]; for (unsigned char c : s) { snprintf(b, 3, "%02x", c); o += b; } return o; }
static std::vector<int16_t> to16(const float* s, size_t n) { std::vector<int16_t> o(n); for (size_t i = 0; i < n; i++) o[i] = int16_t(std::lrint(std::max(-1.0f, std::min(1.0f, s[i])) * 32767)); return o; }
static Rows from16(const std::string& s) { Rows o(s.size() / 2); for (size_t i = 0; i < o.size(); i++) { int16_t v; std::memcpy(&v, &s[i * 2], 2); o[i] = float(v) / 32768; } return o; }
// In: "say ID KIND SEED HEAT TOP FRAMES TEXT_BYTES HOW_BYTES SPEAKER_BYTES LANGUAGE_BYTES CLIP_TEXT_BYTES CLIP_BYTES" (KIND: 0 ready-made, 1 described, 2 cloned) and then the five texts and the clip,
//     16-bit samples, 24,000 a second; "stop ID"; "quit".
// Out: one JSON object per line; texts are in hexadecimal. After {"ev":"sound"} come its `bytes`: 16-bit samples, a piece of the speech; {"ev":"spoken"} is the end of it.
static int serve(const Files& f) {
    _setmode(_fileno(stdin), _O_BINARY); _setmode(_fileno(stdout), _O_BINARY); std::mutex m, out; std::condition_variable cv; std::vector<std::pair<long long, Request>> jobs; std::atomic<bool> quit{false}; std::atomic<long long> stop{-1};
    auto say = [&](const std::string& s) { std::lock_guard<std::mutex> l(out); fputs((s + "\n").c_str(), stdout); fflush(stdout); };
    std::thread([&] {
        auto line = [](std::string& s) { s.clear(); for (int c; (c = getchar()) != EOF;) { if (c == '\n') return true; s += char(c); } return false; }; auto text = [](size_t n) { std::string s(n, 0); if (n && fread(s.data(), 1, n, stdin) != n) throw std::runtime_error("cut off"); return s; };
        try { for (std::string s; line(s);) { std::istringstream in(s); std::string what; in >> what; long long id = 0; if (what == "quit") break; if (what == "stop") { in >> id; stop = id; }
            else if (what == "say") { Request r; int kind = 0; size_t n[6] = {}; in >> id >> kind >> r.seed >> r.heat >> r.top >> r.frames; for (auto& v : n) in >> v; if (!in || kind < 0 || kind > 2 || n[0] > 1 << 20 || n[1] > 1 << 20 || n[2] > 100 || n[3] > 100 || n[4] > 1 << 20 || n[5] > size_t(1) << 26) break; r.kind = Voice(kind); r.text = text(n[0]); r.how = text(n[1]); r.speaker = text(n[2]); r.language = text(n[3]); r.clip_text = text(n[4]); r.clip = from16(text(n[5])); std::lock_guard<std::mutex> l(m); jobs.emplace_back(id, std::move(r)); cv.notify_one(); } } }
        catch (const std::exception&) {} { std::lock_guard<std::mutex> l(m); quit = true; } cv.notify_one(); }).detach();
    try {
        const auto t0 = std::chrono::steady_clock::now(); Pipeline p(f, [](const std::string& s) { fprintf(stderr, "%s\n", s.c_str()); fflush(stderr); }); char b[600]; snprintf(b, sizeof b, "{\"ev\":\"ready\",\"vram_gib\":%.3f,\"seconds\":%.1f}", double(p.vram()) / (1 << 30), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()); say(b);
        while (true) { std::pair<long long, Request> j; { std::unique_lock<std::mutex> l(m); cv.wait(l, [&] { return quit || !jobs.empty(); }); if (quit) break; j = std::move(jobs.front()); jobs.erase(jobs.begin()); } const long long id = j.first;
            try { bool go = stop != id; Times t; if (go) t = p.make(j.second, [&](const float* s, size_t n) { const auto v = to16(s, n); { std::lock_guard<std::mutex> l(out); printf("{\"ev\":\"sound\",\"id\":%lld,\"rate\":%d,\"bytes\":%zu}\n", id, RATE, v.size() * 2); fwrite(v.data(), 2, v.size(), stdout); fflush(stdout); } return go = !quit && stop != id; });
                if (!go) { say("{\"ev\":\"stopped\",\"id\":" + std::to_string(id) + "}"); continue; } snprintf(b, sizeof b, "{\"ev\":\"spoken\",\"id\":%lld,\"seconds\":%.2f,\"cut\":%s,\"vram_gib\":%.3f,\"load_s\":%.3f,\"listen_s\":%.3f,\"first_s\":%.3f,\"write_s\":%.3f,\"sound_s\":%.3f}", id, t.frames * 0.08, t.cut ? "true" : "false", double(p.vram()) / (1 << 30), t.load, t.listen, t.first, t.write, t.sound); say(b); }
            catch (const sycl::exception&) { throw; }
            catch (const std::exception& e) { say("{\"ev\":\"failed\",\"id\":" + std::to_string(id) + ",\"hex\":\"" + hex(e.what()) + "\"}"); } }
    } catch (const std::exception& e) { fprintf(stderr, "ERROR: %s\n", e.what()); say("{\"ev\":\"fatal\",\"hex\":\"" + hex(e.what()) + "\"}"); std::_Exit(1); }
    fflush(stdout); return 0;
}
static void write_wav(const std::string& path, const std::vector<int16_t>& s) {
    std::ofstream o(path_of(path), std::ios::binary); auto u32 = [&](uint32_t v) { o.write(reinterpret_cast<char*>(&v), 4); }; auto u16 = [&](uint16_t v) { o.write(reinterpret_cast<char*>(&v), 2); }; const uint32_t n = uint32_t(s.size() * 2);
    o << "RIFF"; u32(36 + n); o << "WAVEfmt "; u32(16); u16(1); u16(1); u32(RATE); u32(RATE * 2); u16(2); u16(16); o << "data"; u32(n); o.write(reinterpret_cast<const char*>(s.data()), n); if (!o) throw std::runtime_error("cannot write " + path); }
static Rows read_wav(const std::string& path) {
    std::ifstream i(path_of(path), std::ios::binary); if (!i) throw std::runtime_error("cannot read " + path); const std::string s(std::istreambuf_iterator<char>(i), {}); auto u32 = [&](size_t at) { uint32_t v = 0; if (at + 4 <= s.size()) std::memcpy(&v, &s[at], 4); return v; }; const std::string wrong = path + " is not a WAV file with 24 kHz, 16 bits and one channel"; if (s.size() < 44 || s.compare(0, 4, "RIFF") || s.compare(8, 4, "WAVE")) throw std::runtime_error(wrong);
    for (size_t at = 12; at + 8 <= s.size(); at += 8 + size_t(u32(at + 4)) + (u32(at + 4) & 1)) { if (!s.compare(at, 4, "fmt ") && (u32(at + 8) != 0x10001 || u32(at + 12) != RATE || u32(at + 20) >> 16 != 16)) throw std::runtime_error(wrong); if (!s.compare(at, 4, "data")) return from16(s.substr(at + 8, u32(at + 4))); } throw std::runtime_error(wrong); }
int main(int argc, char** argv) try {
    Files f; Request r; std::string out; int limit = 300; bool serving = false;
    for (int i = 1; i < argc; i++) { const std::string a = argv[i]; if (a == "--serve") { serving = true; continue; } if (i + 1 >= argc) throw std::runtime_error(a + " needs a value"); const std::string v = argv[++i];
        if (a == "--ready") f.ready = v; else if (a == "--design") f.design = v; else if (a == "--clone") f.clone = v; else if (a == "--device") f.device = v; else if (a == "--text") r.text = v; else if (a == "--voice") { r.kind = Voice::Ready; r.speaker = v; } else if (a == "--how") r.how = v; else if (a == "--describe") { r.kind = Voice::Designed; r.how = v; } else if (a == "--clip") { r.kind = Voice::Cloned; r.clip = read_wav(v); } else if (a == "--clip-text") r.clip_text = v;
        else if (a == "--language") r.language = v; else if (a == "--seed") r.seed = std::stoull(v); else if (a == "--heat") r.heat = std::stof(v); else if (a == "--frames") r.frames = std::stoi(v); else if (a == "--limit") limit = std::stoi(v); else if (a == "--out") out = v; else throw std::runtime_error("unknown option " + a); }
    if (serving) return serve(f); if (r.text.empty() || out.empty()) throw std::runtime_error("--text and --out are needed");
    std::thread([limit] { std::this_thread::sleep_for(std::chrono::seconds(limit)); fputs("stopped: over the time limit\n", stderr); std::_Exit(3); }).detach(); Pipeline p(f, [](const std::string& s) { printf("%s\n", s.c_str()); fflush(stdout); }); std::vector<int16_t> all; const auto t = p.make(r, [&](const float* s, size_t n) { const auto v = to16(s, n); all.insert(all.end(), v.begin(), v.end()); return true; });
    const double e = t.write + t.sound; printf("%.1f s of speech in %.2f s (codes %.2f s, sound %.2f s), %.1f times as fast as it is spoken%s; loading %.2f s, listening %.2f s, the first piece after %.2f s; %.2f GiB\n", t.frames * 0.08, e, t.write, t.sound, t.frames * 0.08 / e, t.cut ? ", CUT OFF" : "", t.load, t.listen, t.first, double(p.vram()) / (1 << 30)); write_wav(out, all); return 0;
} catch (const std::exception& e) { fprintf(stderr, "error: %s\n", e.what()); return 1; }
