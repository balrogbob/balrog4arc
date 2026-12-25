// From a description and lyrics to a song with ACE-Step 1.5. The planner first completes the description (tempo, key, length, a fuller caption) and writes a sketch of
// the song as codes; the music model fills it in from noise in 8 steps, or the
// full model does so in 50 with guidance; the decoder turns the result into sound. Prompts, the planner's rules and the
// sampler's times follow ACE-Step 1.5 (MIT), acestep/llm_inference.py, constrained_logits_processor.py and handler.py.
#pragma once
#include <chrono>
#include <fstream>
#include <random>
#include <sstream>
#include "engine_ace_cpu.hpp"
#include "planner_ace.hpp"
#include "sample_moss.hpp"
#include "token_files.hpp"
#include "vae_oobleck.hpp"

namespace b4a::ace {
struct Files { std::string model, full, encoder, vae, planner, silence, device = XMX ? "arc" : "xe"; };  // model: turbo, full: the base model; one of them and the planner may be empty; silence: silence_latent.pt, from the music model's folder
struct Plan { std::string caption, key, language; int bpm = 0, beats = 0, seconds = 0; };  // empty or 0: not known
struct Request { Plan plan; std::string lyrics; bool planner = true, fuller = true, full = false; int shift = 3, steps = 50; float guidance = 7; uint64_t seed = 0; };  // fuller: the planner may write a longer caption. full: the full model, with so many steps and guidance
struct Times { double load = 0, plan = 0, read = 0, steps = 0, decode = 0; };
inline const std::vector<std::string>& languages() { static const std::vector<std::string> l{"ar", "az", "bg", "bn", "ca", "cs", "da", "de", "el", "en", "es", "fa", "fi", "fr", "he", "hi", "hr", "ht", "hu", "id", "is", "it", "ja", "ko", "la", "lt", "ms", "ne", "nl", "no", "pa", "pl", "pt", "ro", "ru", "sa", "sk", "sr", "sv", "sw", "ta", "te", "th", "tl", "tr", "uk", "ur", "vi", "yue", "zh", "unknown"}; return l; }
inline const std::vector<std::string>& song_keys() { static const std::vector<std::string> k = [] { std::vector<std::string> v; for (char n = 'A'; n <= 'G'; n++) for (const char* a : {"", "#", "b", "\xE2\x99\xAF", "\xE2\x99\xAD"}) for (const char* m : {" major", " minor"}) v.push_back(std::string(1, n) + a + m); return v; }(); return k; }

// A text as YAML writes it after "name:", in lines of about 80 characters: the planner has learned that form.
inline std::string yaml(const std::string& name, const std::string& v) {
    static const std::vector<std::string> words{"", "~", "null", "yes", "no", "on", "off", "true", "false", "y", "n"}; std::string low; for (char c : v) low += char(c >= 'A' && c <= 'Z' ? c | 32 : c); const bool number = !v.empty() && v.find_first_not_of("0123456789.+-_:eExX") == std::string::npos;
    const bool quote = number || std::find(words.begin(), words.end(), low) != words.end() || std::strchr("#,[]{}&*!|>'\"%@`=<", v[0]) || (std::strchr("-?:", v[0]) && (v.size() == 1 || v[1] == ' ')) || v.find(": ") != std::string::npos || v.find(" #") != std::string::npos || v.back() == ':' || v.back() == ' ' || v[0] == ' ' || v.rfind("---", 0) == 0 || v.rfind("...", 0) == 0;
    std::string o = name + ":", q = quote ? "'" : ""; size_t col = o.size() + 1 + q.size(); o += " " + q;
    for (size_t i = 0; i < v.size(); i++) { if (v[i] == ' ' && i && i + 1 < v.size() && v[i - 1] != ' ' && v[i + 1] != ' ' && col > 80) { o += "\n  "; col = 2; continue; } o += v[i]; if (quote && v[i] == '\'') { o += '\''; col++; } if ((v[i] & 0xC0) != 0x80) col++; }
    return o + q + "\n";
}
inline std::string plan_text(const Plan& p) {  // in alphabetical order
    std::string s; if (p.bpm) s += "bpm: " + std::to_string(p.bpm) + "\n"; if (!p.caption.empty()) s += yaml("caption", p.caption); if (p.seconds) s += "duration: " + std::to_string(p.seconds) + "\n"; if (!p.key.empty()) s += yaml("keyscale", p.key); if (!p.language.empty()) s += yaml("language", p.language); if (p.beats) s += "timesignature: " + std::to_string(p.beats) + "\n"; return s; }
inline std::string trim(const std::string& s) { const auto a = s.find_first_not_of(" \t\r\n"), b = s.find_last_not_of(" \t\r\n"); return a == std::string::npos ? "" : s.substr(a, b - a + 1); }

// One of the scores by chance: only the most likely ones that together make up `share`, with a temperature. The numbers are those of the song with the caption; without
// it in `plain`. guide: how much their difference counts.
class Chooser {
public:
    explicit Chooser(uint64_t seed) : r_(seed) {}
    // among: the only tokens allowed, or nothing for all.
    int pick(const std::vector<float> s[2], const std::vector<int>& among = {}, float guide = 2.0f, float share = 0.9f, float heat = 0.85f) {
        std::vector<std::pair<float, int>> v; float top = -1e30f; auto score = [&](int i) { return s[1][i] + guide * (s[0][i] - s[1][i]); };
        if (among.empty()) { all_.resize(s[0].size()); for (size_t i = 0; i < all_.size(); i++) top = std::max(top, all_[i] = score(int(i))); double sum = 0; for (float x : all_) sum += std::exp(double(x - top)); for (size_t i = 0; i < all_.size(); i++) if (all_[i] > top - 16) v.push_back({all_[i], int(i)}); total_ = sum; }
        else { for (int i : among) { v.push_back({score(i), i}); top = std::max(top, v.back().first); } total_ = 0; for (auto& x : v) total_ += std::exp(double(x.first - top)); }
        std::sort(v.begin(), v.end(), std::greater<>()); double before = 0; size_t n = 0; for (; n < v.size() && (n == 0 || before <= share); n++) before += std::exp(double(v[n].first - top)) / total_;
        double sum = 0; for (size_t i = 0; i < n; i++) sum += std::exp(double((v[i].first - top) / heat)); double x = std::uniform_real_distribution<double>(0, sum)(r_); for (size_t i = 0; i < n; i++) if ((x -= std::exp(double((v[i].first - top) / heat))) <= 0) return v[i].second; return v[n - 1].second; }
    int best(const std::vector<float> s[2], float guide = 2.0f) const { int b = 0; float t = -1e30f; for (size_t i = 0; i < s[0].size(); i++) { const float x = s[1][i] + guide * (s[0][i] - s[1][i]); if (x > t) { t = x; b = int(i); } } return b; }
private:
    std::mt19937_64 r_; std::vector<float> all_; double total_ = 0;
};

class Pipeline {
public:
    // What is going on, and how far: part "load" (the other music model), "plan" (words), "sketch" (codes), "step", "decode" (percent). May return false to stop; the song is then empty.
    using Progress = std::function<bool(const char* part, int at, int of)>;
    virtual ~Pipeline() = default;
    virtual size_t vram() const = 0;  // bytes of the weights and working memory: on the CPU, of system RAM and without the working memory
    virtual std::vector<float> make(const Request& r, const Progress& progress, Times* times = nullptr) = 0;  // [n][2], 48,000 per second
    Plan plan; std::vector<int> codes; std::vector<float> latent;  // of the last song
};
struct OnCard { using Device = sycl::queue; using Room = ace::Room; using Reader = ace::Reader; using Engine = ace::Engine; using Planner = ace::Planner; using Sound = SoundDecoder; static Device open() { return open_unit(); } };
struct OnCpu { using Device = cpu::Threads; using Room = cpu::Room; using Reader = cpu::Reader; using Engine = cpu::Engine; using Planner = cpu::Planner; using Sound = cpu::SoundDecoder; static Device open() { return Device(); } };

template <class On> class PipelineOn : public Pipeline {
    using Room = typename On::Room; using Reader = typename On::Reader; using Engine = typename On::Engine; using Planner = typename On::Planner; using Sound = typename On::Sound;
public:
    PipelineOn(const Files& f, std::function<void(const std::string&)> say) : say_(say ? say : [](const std::string&) {}), words_(moss::TokenFiles(f.encoder.substr(0, f.encoder.find_last_of("/\\")))) {
        silence_ = read_silence(f.silence); say_("loading the text reader"); reader_ = std::make_unique<Reader>(q_, f.encoder); fast_ = f.model; full_ = f.full; if (fast_.empty() || full_.empty()) music(fast_.empty()); say_("loading the sound decoder"); decoder_ = std::make_unique<Sound>(q_, f.vae);
        if (!f.planner.empty()) { say_("loading the song planner"); planner_ = std::make_unique<Planner>(q_, f.planner); plan_words_ = std::make_unique<Tokenizer>(moss::TokenFiles(f.planner.substr(0, f.planner.find_last_of("/\\")))); if (plan_words_->find("<|audio_code_0|>") != Planner::FIRST_CODE) throw std::runtime_error("the planner's vocabulary is not the expected one"); }
    }
    size_t vram() const override { return reader_->vram() + (engine_ ? engine_->vram() : 0) + decoder_->vram() + (planner_ ? planner_->vram() : 0) + (room_ ? room_->mem.used : 0); }
    std::vector<float> make(const Request& r, const Progress& progress, Times* times) override {
        plan = r.plan; plan.caption = trim(plan.caption); codes.clear(); std::string lyrics = trim(r.lyrics); if (lyrics.empty()) lyrics = "[Instrumental]"; if (plan.caption.empty()) throw std::runtime_error("a description of the music is needed");
        if ((plan.seconds && (plan.seconds < 10 || plan.seconds > 600)) || (plan.bpm && (plan.bpm < 30 || plan.bpm > 300)) || (plan.beats && plan.beats != 2 && plan.beats != 3 && plan.beats != 4 && plan.beats != 6)) throw std::runtime_error("a song has 10 to 600 seconds, 30 to 300 beats per minute and 2, 3, 4 or 6 beats to the bar");
        for (auto& [v, l] : {std::pair(&plan.key, &song_keys()), std::pair(&plan.language, &languages())}) if (!v->empty() && std::find(l->begin(), l->end(), *v) == l->end()) throw std::runtime_error("unknown key or language: " + *v); if (r.shift < 1 || r.shift > 3) throw std::runtime_error("the shift is 1, 2 or 3"); if (r.steps < 1 || r.steps > 200 || !(r.guidance >= 1 && r.guidance <= 15)) throw std::runtime_error("1 to 200 steps and a guidance from 1 to 15 are possible");
        if ((r.full ? full_ : fast_).empty()) throw std::runtime_error(r.full ? "the full music model is not set up" : "the fast music model is not set up");
        Times t; double at = now(); auto lap = [&](double& to) { const double n = now(); to += n - at; at = n; };
        if (!engine_ || is_full_ != r.full) { if (!progress("load", 0, 1)) return {}; music(r.full); } lap(t.load);
        if (r.planner) { if (!planner_) throw std::runtime_error("the song planner is not loaded"); if (!write(r, lyrics, progress)) return {}; } if (!plan.seconds) plan.seconds = 60; lap(t.plan);
        const int rows = plan.seconds * 25; auto or_na = [](int v) { return v ? std::to_string(v) : std::string("N/A"); };
        auto ids = words_.encode("# Instruction\nFill the audio semantic mask based on the given conditions:\n\n# Caption\n" + plan.caption + "\n\n# Metas\n- bpm: " + or_na(plan.bpm) + "\n- timesignature: " + or_na(plan.beats) + "\n- keyscale: " + (plan.key.empty() ? "N/A" : plan.key) + "\n- duration: " + std::to_string(plan.seconds) + " seconds\n<|endoftext|>\n"); if (ids.size() > 256) ids.resize(256);
        auto lids = words_.encode("# Languages\n" + (plan.language.empty() ? "unknown" : plan.language) + "\n\n# Lyric\n" + lyrics + "<|endoftext|>"); if (lids.size() > 2048) throw std::runtime_error("the lyrics are too long: " + std::to_string(lids.size()) + " tokens, at most 2048 are possible");
        Room& R = room(std::max(rows / 2 + 1, int(lids.size() + ids.size()) + 1)); const auto cond = engine_->condition(R, reader_->run(R, ids), reader_->words(lids), {silence_.begin(), silence_.begin() + 750 * CH}); const auto song = engine_->song(R, cond); const auto plain = r.full ? engine_->song(R, engine_->nothing()) : decltype(engine_->song(R, cond))();
        std::vector<float> sketch(silence_.begin(), silence_.begin() + size_t(rows) * CH), context(size_t(rows) * 2 * CH, 1.0f); if (!codes.empty()) { const auto h = engine_->decode(R, codes); std::copy_n(h.begin(), std::min(h.size(), sketch.size()), sketch.begin()); } for (int i = 0; i < rows; i++) std::copy_n(&sketch[size_t(i) * CH], CH, &context[size_t(i) * 2 * CH]);
        std::vector<float> s; const int steps = r.full ? r.steps : 8; for (int i = 0; i < steps; i++) { const double u = 1 - double(i) / steps; s.push_back(float(r.shift * u / (1 + (r.shift - 1) * u))); } engine_->times(s); engine_->length(rows); s.push_back(0.0f); lap(t.read);
        std::vector<float> x(size_t(rows) * CH), v, w; Guide guide; moss::Noise(r.seed).fill(x);
        for (int i = 0; i < steps; i++) { if (!progress("step", i, steps)) return {}; engine_->step(R, context, x, song, size_t(i), v); if (r.full && r.guidance > 1) { engine_->step(R, context, x, plain, size_t(i), w); guide.apply(v, w, r.guidance); } const float d = s[i] - s[i + 1]; for (size_t k = 0; k < x.size(); k++) x[k] -= v[k] * d; } latent = x; lap(t.steps);
        auto sound = decoder_->decode(x, [&](float share) { return progress("decode", int(share * 100), 100); }); lap(t.decode); float top = 0; for (float a : sound) top = std::max(top, std::fabs(a)); if (top > 0.99f) for (float& a : sound) a *= 0.99f / top; if (times) *times = t; return sound;
    }
private:
    static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
    // One of the two music models at a time: both would leave a long song too little room on the card.
    void music(bool full) { engine_.reset(); say_(full ? "loading the full music model" : "loading the music model"); engine_ = std::make_unique<Engine>(q_, full ? full_ : fast_); is_full_ = full; }
    Room& room(int tokens) { tokens = std::max(tokens, 1024); if (!room_ || room_->most < pad(tokens)) { if (planner_) planner_->rest(); room_.reset(); room_ = std::make_unique<Room>(q_, tokens); } return *room_; }
    // The rows of silence, [15000][64]: the one block of numbers in a PyTorch file, which is an uncompressed ZIP.
    static std::vector<float> read_silence(const std::string& path) {
        std::ifstream f(std::filesystem::path(reinterpret_cast<const char8_t*>(path.c_str())), std::ios::binary); if (!f) throw std::runtime_error("cannot read " + path); const std::string s(std::istreambuf_iterator<char>(f), {}); constexpr size_t N = 15000 * 64; const size_t name = s.find("/data/0"); if (name == std::string::npos || name < 30) throw std::runtime_error(path + " is not ACE-Step's silence");
        size_t head = s.rfind("PK\x03\x04", name); if (head == std::string::npos) throw std::runtime_error(path + " is damaged"); auto u16 = [&](size_t i) { return size_t(uint8_t(s[i])) | size_t(uint8_t(s[i + 1])) << 8; }; const size_t at = head + 30 + u16(head + 26) + u16(head + 28); if (u16(head + 8) != 0 || at + N * 4 > s.size()) throw std::runtime_error(path + " is not ACE-Step's silence");
        std::vector<float> t(N), v(N); std::memcpy(t.data(), &s[at], N * 4); for (size_t i = 0; i < 15000; i++) for (size_t c = 0; c < 64; c++) v[i * 64 + c] = t[c * 15000 + i]; return v; }
    std::string ask(const std::string& user, const std::string& answer) const { return "<|im_start|>system\n# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n<|im_end|>\n<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n" + answer; }
    // The planner's two parts: the description, field by field, and the codes. The fields' names and what the user has set are given to it; it chooses the rest.
    bool write(const Request& r, const std::string& lyrics, const Progress& progress) {
        auto& P = *planner_; auto& T = *plan_words_; Chooser chance(r.seed + 1); std::vector<float> s[2]; const std::string user = "# Caption\n" + plan.caption + "\n\n# Lyric\n" + lyrics + "\n";
        { std::vector<int> p[2] = {T.encode(ask(user, "")), T.encode(ask("# Lyric\n" + lyrics + "\n", ""))}; if (std::max(p[0].size(), p[1].size()) > 3000) throw std::runtime_error("the lyrics are too long for the planner"); P.begin(room(int(std::max(p[0].size(), p[1].size()))), p, 1000); }
        int count = 0; bool go = true; auto put = [&](const std::vector<int>& v) { for (int i : v) { P.step(i); if (!(count++ % 8)) go = go && progress("plan", count, 0); } };
        auto field = [&](const std::string& name, const std::vector<std::string>& values) {  // one of these values, token by token
            put(T.encode(name + ":")); std::vector<std::vector<int>> left; for (auto& v : values) left.push_back(T.encode(" " + v + "\n")); std::vector<int> so;
            while (go) { std::vector<int> can; for (auto& l : left) if (l.size() > so.size()) can.push_back(l[so.size()]); if (can.empty()) break; std::sort(can.begin(), can.end()); can.erase(std::unique(can.begin(), can.end()), can.end()); int c = can[0]; if (can.size() > 1) { P.scores(0, Planner::WORDS, s); c = chance.pick(s, can); }
                so.push_back(c); put({c}); std::erase_if(left, [&](auto& l) { return l.size() < so.size() || l[so.size() - 1] != c; }); }
            for (auto& v : values) if (T.encode(" " + v + "\n") == so) return v; return std::string(); };
        auto numbers = [](int a, int b) { std::vector<std::string> v; for (int i = a; i <= b; i++) v.push_back(std::to_string(i)); return v; }; auto number = [&](const std::string& name, int& v, std::vector<std::string> can) { if (v) can = {std::to_string(v)}; const auto got = field(name, can); if (!got.empty()) v = std::stoi(got); };
        put(T.encode("<think>\n")); number("bpm", plan.bpm, numbers(30, 300));
        if (go) { put(T.encode("caption:")); if (!r.fuller) put(T.encode(yaml("caption", plan.caption).substr(8)));
            else { std::string text; bool line = false; const int quote = T.find("`"); for (int n = 0; n < 512 && go; n++) { P.scores(0, Planner::WORDS, s); if (line) { const auto next = T.decode(chance.best(s)); if (next.empty() || (next[0] != ' ' && next[0] != '\t')) break; } for (auto& v : s) { if (quote >= 0) v[quote] = -1e30f; for (int id : {151643, 151644, 151645}) v[id] = -1e30f; } const int c = chance.pick(s); const auto w = T.decode(c); text += w; line = w.find('\n') != std::string::npos; put({c}); }
                if (!line) put(T.encode("\n")); std::string joined; std::istringstream in(text); for (std::string l; std::getline(in, l);) if (l = trim(l); !l.empty()) joined += (joined.empty() ? "" : " ") + l; if (joined.size() > 1 && joined.front() == '\'' && joined.back() == '\'') { joined = joined.substr(1, joined.size() - 2); for (size_t i; (i = joined.find("''")) != std::string::npos;) joined.erase(i, 1); } if (!joined.empty()) plan.caption = joined; } }
        if (go) number("duration", plan.seconds, numbers(10, 600)); if (go) { const auto k = field("keyscale", plan.key.empty() ? song_keys() : std::vector<std::string>{plan.key}); if (!k.empty()) plan.key = k; } if (go) { const auto l = field("language", plan.language.empty() ? languages() : std::vector<std::string>{plan.language}); if (!l.empty()) plan.language = l; } if (go) number("timesignature", plan.beats, {"2", "3", "4", "6"});
        if (!go) return false; const int n = plan.seconds * 5; { std::vector<int> p[2] = {T.encode(ask(user, "<think>\n" + trim(plan_text(plan)) + "\n</think>\n\n<|im_end|>\n")), T.encode(ask(user, "<think>\n\n</think>\n\n<|im_end|>\n"))}; P.begin(room(int(std::max(p[0].size(), p[1].size()))), p, n + 8); }
        for (int i = 0; i < n; i++) { if (i % 25 == 0 && !progress("sketch", i, n)) return false; P.scores(Planner::FIRST_CODE, Planner::CODES, s); codes.push_back(chance.pick(s)); if (i + 1 < n) P.step(Planner::FIRST_CODE + codes.back()); } return progress("sketch", n, n);
    }
    std::function<void(const std::string&)> say_; typename On::Device q_ = On::open(); Tokenizer words_; std::vector<float> silence_; std::string fast_, full_; bool is_full_ = false; std::unique_ptr<Reader> reader_; std::unique_ptr<Engine> engine_; std::unique_ptr<Sound> decoder_; std::unique_ptr<Planner> planner_; std::unique_ptr<Tokenizer> plan_words_; std::unique_ptr<Room> room_;
};
// f.device: "arc" (the graphics card), "xe" (a graphics unit without XMX, only in music_xe.exe, which has no "arc") or "cpu".
inline std::unique_ptr<Pipeline> open_pipeline(const Files& f, std::function<void(const std::string&)> say = {}) {
    if (f.device == "cpu") return std::make_unique<PipelineOn<OnCpu>>(f, say); if (f.device == (XMX ? "arc" : "xe")) return std::make_unique<PipelineOn<OnCard>>(f, say); throw std::runtime_error(f.device == "xe" ? "for the Iris Xe there is a program of its own, music_xe.exe" : "the device can be " + std::string(XMX ? "arc" : "xe") + " or cpu, not " + f.device);
}
} // namespace b4a::ace
