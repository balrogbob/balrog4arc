// From a description and lyrics to a song with ACE-Step 1.5. The planner first completes the description (tempo, key, length, a fuller caption) and writes a sketch of
// the song as codes; the music model fills it in from noise in 8 steps, or the
// full model does so in 50 with guidance; the decoder turns the result into sound. Prompts, the planner's rules and the
// sampler's times follow ACE-Step 1.5 (MIT), acestep/llm_inference.py, constrained_logits_processor.py and handler.py.
#pragma once
#include <chrono>
#include <fstream>
#include <random>
#include <sstream>
#include "declick_ace.hpp"
#include "stem_ace.hpp"
#include "engine_ace_cpu.hpp"
#include "planner_ace.hpp"
#include "sample_moss.hpp"
#include "sampler_ace.hpp"
#include "token_files.hpp"
#include "vae_oobleck.hpp"
#include "wav_ace.hpp"

namespace b4a::ace {
struct Files { std::string model, full, encoder, vae, planner, silence, device = XMX ? "arc" : "xe"; };  // model: turbo, full: the base model; one of them and the planner may be empty; silence: silence_latent.pt, from the music model's folder
struct Plan { std::string caption, key, language; int bpm = 0, beats = 0, seconds = 0; };  // empty or 0: not known
struct Taste { float guide = 2, share = 0.9f, heat = 0.85f; int top = 0; };  // how the planner chooses: how much the description and lyrics count, among the most likely ones that make up `share`, how freely, among how many at most (0: any)
// What to make. Write: a song from words alone. The others start from a recording: a cover of it (codes: from the codes that the planner would write for it, else from its rows as they are), a part of it made anew,
// one instrument taken out of it, one added to it, the rest added to one, the same with other words. The last four are for the full model.
enum class Task { Write, Cover, Repaint, Extract, Lego, Complete, Reword };
inline const std::vector<std::string>& tracks() { static const std::vector<std::string> t{"woodwinds", "brass", "fx", "synth", "strings", "percussion", "keyboard", "guitar", "bass", "drums", "backing_vocals", "vocals"}; return t; }
struct Request {
    Task task = Task::Write; std::vector<float> source, voice; std::vector<std::string> tracks;  // source: the recording to start from; voice: one whose sound (timbre, mood) is taken up. [n][2], 48,000 per second
    double from = 0, to = -1, fresh = 0.5, close = 0; bool codes = true, mix = false;             // from, to: seconds of the part made anew; before 0 and behind the end the song grows; -1: up to the end. fresh: how little the seams keep of the old, 0 to 1. close: how much of the source a cover starts with, 0 to 1. mix: the new instrument together with the source
    std::string old_caption, old_lyrics; double edit_from = 0, edit_to = 1; int draws = 1;        // Reword: what the source is, and between which shares of the steps it is changed
    Plan plan; std::string lyrics; bool planner = true, fuller = true, full = false, mend = true; uint64_t seed = 0; Taste taste;
    bool details = true, tongue = true; std::string avoid = "NO USER INPUT";  // whether the planner chooses what was left open, and the language; what its codes are guided away from
    int steps = 0, correct = -1; double shift = 3, guidance = 7;              // 0 steps: the usual number, 8 or 50. correct: DCW, -1: for the fast model only
    std::vector<float> times; Walk walk;                                      // times: the noise left before each step, instead of steps and shift. walk: its times, guidance and `correct` are set by the pipeline
    int tries = 4;                                                            // Extract, Lego, Complete: with some seeds the model only copies the recording or makes something up. So many seeds are tried, one after another
    double vary = 0; uint64_t other = 0;                                      // so much (0 to 1) of the noise of another seed
    double lift = 0, scale = 1, fade_in = 0, fade_out = 0;                    // lift, scale: of the rows before they become sound. Fades in seconds
};  // fuller: the planner may write a longer caption. full: the full model, with so many steps and guidance. correct: DCW after each step of the fast model. mend: take clicks out (declick_ace.hpp). 
struct Times { double load = 0, listen = 0, plan = 0, read = 0, steps = 0, decode = 0; };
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
    int pick(const std::vector<float> s[2], const std::vector<int>& among = {}, const Taste& taste = {}) {
        const float guide = taste.guide, share = taste.share, heat = taste.heat;
        std::vector<std::pair<float, int>> v; float top = -1e30f; auto score = [&](int i) { return s[1][i] + guide * (s[0][i] - s[1][i]); };
        if (among.empty()) { all_.resize(s[0].size()); for (size_t i = 0; i < all_.size(); i++) top = std::max(top, all_[i] = score(int(i))); double sum = 0; for (float x : all_) sum += std::exp(double(x - top)); for (size_t i = 0; i < all_.size(); i++) if (all_[i] > top - 16) v.push_back({all_[i], int(i)}); total_ = sum; }
        else { for (int i : among) { v.push_back({score(i), i}); top = std::max(top, v.back().first); } total_ = 0; for (auto& x : v) total_ += std::exp(double(x.first - top)); }
        std::sort(v.begin(), v.end(), std::greater<>()); if (taste.top > 0 && v.size() > size_t(taste.top)) { v.resize(size_t(taste.top)); total_ = 0; for (auto& x : v) total_ += std::exp(double(x.first - top)); } double before = 0; size_t n = 0; for (; n < v.size() && (n == 0 || before <= share); n++) before += std::exp(double(v[n].first - top)) / total_;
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
    // Listens to a recording: `plan` and `heard` (the lyrics) are what the planner makes of it. heat: how freely it chooses.
    virtual bool hear(const std::vector<float>& sound, float heat, uint64_t seed, const Progress& progress) = 0;
    virtual std::vector<float> make(const Request& r, const Progress& progress, Times* times = nullptr) = 0;  // [n][2], 48,000 per second
    struct Outcome { uint64_t seed = 0; int tries = 1; std::string doubt; } outcome;  // which seed the last song is from, how many were tried, and whether it is still a "copy" of the recording or "made up"
    Plan plan; std::vector<int> codes; std::vector<float> latent; Declicker clicks; std::string heard; int cut = 0;  // of the last song. cut: how many tokens of the description were too many
};
struct OnCard { using Device = sycl::queue; using Room = ace::Room; using Reader = ace::Reader; using Engine = ace::Engine; using Planner = ace::Planner; using Sound = SoundDecoder; using Ears = SoundEncoder; using Listener = ace::Listener; static Device open() { return open_unit(); } };
struct OnCpu { using Device = cpu::Threads; using Room = cpu::Room; using Reader = cpu::Reader; using Engine = cpu::Engine; using Planner = cpu::Planner; using Sound = cpu::SoundDecoder; using Ears = cpu::SoundEncoder; using Listener = cpu::Listener; static Device open() { return Device(); } };

template <class On> class PipelineOn : public Pipeline {
    using Room = typename On::Room; using Reader = typename On::Reader; using Engine = typename On::Engine; using Planner = typename On::Planner; using Sound = typename On::Sound; using Ears = typename On::Ears; using Listener = typename On::Listener;
public:
    PipelineOn(const Files& f, std::function<void(const std::string&)> say) : vae_(f.vae), say_(say ? say : [](const std::string&) {}), words_(moss::TokenFiles(f.encoder.substr(0, f.encoder.find_last_of("/\\")))) {
        silence_ = read_silence(f.silence); say_("loading the text reader"); reader_ = std::make_unique<Reader>(q_, f.encoder); fast_ = f.model; full_ = f.full; if (fast_.empty() || full_.empty()) music(fast_.empty()); say_("loading the sound decoder"); decoder_ = std::make_unique<Sound>(q_, f.vae);
        if (!f.planner.empty()) { say_("loading the song planner"); planner_ = std::make_unique<Planner>(q_, f.planner); plan_words_ = std::make_unique<Tokenizer>(moss::TokenFiles(f.planner.substr(0, f.planner.find_last_of("/\\")))); if (plan_words_->find("<|audio_code_0|>") != Planner::FIRST_CODE) throw std::runtime_error("the planner's vocabulary is not the expected one"); }
    }
    size_t vram() const override { return reader_->vram() + (engine_ ? engine_->vram() : 0) + decoder_->vram() + (planner_ ? planner_->vram() : 0) + (room_ ? room_->mem.used : 0); }
    std::vector<float> make(const Request& r, const Progress& progress, Times* times) override {
        plan = r.plan; plan.caption = trim(plan.caption); codes.clear(); std::string lyrics = trim(r.lyrics); if (lyrics.empty()) lyrics = "[Instrumental]"; const bool sourced = r.task != Task::Write, only_full = r.task > Task::Repaint; if (plan.caption.empty() && (!sourced || r.task == Task::Cover || r.task == Task::Reword)) throw std::runtime_error("a description of the music is needed");
        if (sourced && r.source.empty()) throw std::runtime_error("a recording to start from is needed"); if (only_full && !r.full) throw std::runtime_error("this needs the full music model"); if (r.source.size() / 2 > size_t(600) * RATE) throw std::runtime_error("the recording is longer than 600 seconds"); if (r.task == Task::Reword && r.old_caption.empty() && r.old_lyrics.empty()) throw std::runtime_error("the description or the lyrics of the recording as it is are needed");
        for (auto& n : r.tracks) if (std::find(ace::tracks().begin(), ace::tracks().end(), n) == ace::tracks().end()) throw std::runtime_error("unknown instrument: " + n);
        std::vector<float> source = r.source; double from = 0, to = 0; if (sourced) { const double have = double(source.size() / 2) / RATE; from = r.from; to = r.to < 0 ? have : r.to; if (r.task != Task::Repaint) { from = 0; to = have; } if (!(to > from) || from < -600 || to > 1200 || from > have || to < 0) throw std::runtime_error("the part to make anew is empty or lies outside of the recording"); const double before = std::max(0.0, -from), behind = std::max(0.0, to - have);
            if (have + before + behind > 600.05) throw std::runtime_error("a song has up to 600 seconds"); source.insert(source.begin(), size_t(before * RATE) * 2, 0.0f); source.resize(source.size() + size_t(behind * RATE) * 2, 0.0f); from += before; to += before; plan.seconds = std::max(1, int(std::lround(have + before + behind))); }
        if ((plan.seconds && !sourced && (plan.seconds < 10 || plan.seconds > 600)) || (plan.bpm && (plan.bpm < 30 || plan.bpm > 300)) || (plan.beats && plan.beats != 2 && plan.beats != 3 && plan.beats != 4 && plan.beats != 6)) throw std::runtime_error("a song has 10 to 600 seconds, 30 to 300 beats per minute and 2, 3, 4 or 6 beats to the bar");
        for (auto& [v, l] : {std::pair(&plan.key, &song_keys()), std::pair(&plan.language, &languages())}) if (!v->empty() && std::find(l->begin(), l->end(), *v) == l->end()) throw std::runtime_error("unknown key or language: " + *v); const int steps = r.steps ? r.steps : r.full ? 50 : 8; if (steps < 1 || steps > (r.full ? 200 : 20) || r.times.size() > (r.full ? 200u : 20u)) throw std::runtime_error(r.full ? "the full model takes 1 to 200 steps" : "the fast model takes 1 to 20 steps");
        if ((r.full ? full_ : fast_).empty()) throw std::runtime_error(r.full ? "the full music model is not set up" : "the fast music model is not set up");
        Times t; double at = now(); auto lap = [&](double& to) { const double n = now(); to += n - at; at = n; };
        if (!engine_ || is_full_ != r.full) { if (!progress("load", 0, 1)) return {}; music(r.full); } lap(t.load);
        if (r.planner && !sourced) { if (!planner_) throw std::runtime_error("the song planner is not loaded"); if (!write(r, lyrics, progress)) return {}; } if (!plan.seconds) plan.seconds = 60; lap(t.plan);
        Rows given, voice; if (sourced || !r.voice.empty()) { if (!progress("listen", 0, 100)) return {}; const Ears ears(q_, vae_); auto stop = [&](float share) { return progress("listen", int(share * 100), 100); }; if (sourced) { given = ears.encode(source, stop); if (given.empty()) return {}; } if (!r.voice.empty()) { voice = ears.encode(pieces(r.voice, r.seed), stop); if (voice.empty()) return {}; voice.resize(750 * CH); } } if (voice.empty()) voice.assign(silence_.begin(), silence_.begin() + 750 * CH); lap(t.listen);
        const int rows = sourced ? int(given.size() / CH) : plan.seconds * 25; auto or_na = [](int v) { return v ? std::to_string(v) : std::string("N/A"); };
        // With a sketch the music model has another instruction than without one.
        auto told = [&](const std::string& task) { auto ids = words_.encode("# Instruction\n" + task + "\n\n# Caption\n" + plan.caption + "\n\n# Metas\n- bpm: " + or_na(plan.bpm) + "\n- timesignature: " + or_na(plan.beats) + "\n- keyscale: " + (plan.key.empty() ? "N/A" : plan.key) + "\n- duration: " + std::to_string(plan.seconds) + " seconds\n<|endoftext|>\n"); cut = std::max(0, int(ids.size()) - 256); if (cut) ids.resize(256); return ids; };
        const std::string FREE = "Fill the audio semantic mask based on the given conditions:"; const std::string SKETCH = "Generate audio semantic tokens based on the given conditions:"; const bool sketched = !codes.empty() || r.task == Task::Cover; std::string names; for (auto& n : r.tracks) { if (!names.empty()) names += r.task == Task::Complete ? " | " : ", "; for (char c : n) names += char(c >= 'a' && c <= 'z' ? c - 32 : c); }
        const std::string what = r.task == Task::Repaint ? "Repaint the mask area based on the given conditions:" : r.task == Task::Extract ? "Extract the " + (names.empty() ? "" : names + " ") + "track from the audio:" : r.task == Task::Lego ? "Generate the " + (names.empty() ? "" : names + " ") + "track based on the audio context:" : r.task == Task::Complete ? "Complete the input track" + (names.empty() ? "" : " with " + names) + ":" : sketched ? SKETCH : FREE; const auto ids = told(what);
        auto sing = [&](const std::string& lyrics) { auto l = words_.encode("# Languages\n" + (plan.language.empty() ? "unknown" : plan.language) + "\n\n# Lyric\n" + lyrics + "<|endoftext|>"); if (l.size() > 2048) throw std::runtime_error("the lyrics are too long: " + std::to_string(l.size()) + " tokens, at most 2048 are possible"); return l; }; const auto lids = sing(lyrics);
        Room& R = room(std::max(rows / 2 + 1, int(lids.size() + ids.size()) + 1)); const auto sung = reader_->words(lids); const Rows quiet(silence_.begin(), silence_.begin() + size_t(rows) * CH);
        auto song_with = [&](const std::vector<int>& ids, const Rows& sung) { return engine_->song(R, engine_->condition(R, reader_->run(R, ids), sung, voice)); }; auto song_of = [&](const std::vector<int>& ids) { return song_with(ids, sung); };
        auto beside = [&](const Rows& rows_of) { Rows c(size_t(rows) * 2 * CH, 1.0f); for (int i = 0; i < rows; i++) std::copy_n(&rows_of[size_t(i) * CH], CH, &c[size_t(i) * 2 * CH]); return c; };  // [rows][128]: what the model starts from, and the mask
        Walk w = r.walk; w.guidance = r.full ? r.guidance : 1; w.correct = r.correct < 0 ? !r.full : r.correct > 0; w.at = r.times.empty() ? times_of(steps, r.shift) : r.full ? r.times : known(r.times);
        if (r.task == Task::Cover && r.close > 0) { size_t i = 0; for (size_t k = 1; k < w.at.size(); k++) if (std::fabs(w.at[k] - (1 - r.close)) < std::fabs(w.at[i] - (1 - r.close))) i = k; w.at.erase(w.at.begin(), w.at.begin() + std::ptrdiff_t(i)); } if (!sketched) w.sketch = 1;
        const auto song = song_of(ids); const auto plain = r.full ? engine_->song(R, engine_->nothing()) : decltype(song_of(ids))(); const bool leaves = int(w.at.size() * w.sketch) < int(w.at.size()); const auto song_free = leaves ? song_of(told(FREE)) : decltype(song_of(ids))();
        if (r.task == Task::Cover && r.codes) { Rows even = given; for (int i = rows; i % 5; i++) even.insert(even.end(), silence_.begin() + (i - rows) * CH, silence_.begin() + (i - rows + 1) * CH); codes = Listener(q_, r.full ? full_ : fast_).run(R, even); }
        const int a = std::clamp(int(from * 25), 0, rows - 1), b = std::clamp(int(to * 25), a + 1, rows); Keep keep; Rows sketch = quiet; if (sourced && r.task != Task::Reword && codes.empty()) { sketch = given; if (r.task == Task::Repaint) { std::copy(quiet.begin() + a * CH, quiet.begin() + b * CH, sketch.begin() + a * CH); keep.clean = given; keep.keep.assign(size_t(rows), 1); std::fill(keep.keep.begin() + a, keep.keep.begin() + b, 0); keep.share = 1 - r.fresh; keep.soft = int(std::lrint(25 * (1 - r.fresh))); } } if (!codes.empty()) { const auto h = engine_->decode(R, codes); std::copy_n(h.begin(), std::min(h.size(), sketch.size()), sketch.begin()); } Rows context = beside(sketch); if (r.task == Task::Repaint) for (int i = 0; i < rows; i++) if (i < a || i >= b) std::fill_n(&context[size_t(i) * 2 * CH + CH], CH, 0.0f); const Rows context_free = leaves ? beside(quiet) : Rows(); engine_->times(w.at); engine_->length(rows); lap(t.read);
        const bool judged = r.task == Task::Extract || r.task == Task::Lego || r.task == Task::Complete; std::unique_ptr<Likeness> likeness; if (judged) likeness = std::make_unique<Likeness>(source); std::vector<float> best; Rows best_rows; double best_rank = -1e9; Declicker best_clicks; outcome = {}; outcome.seed = r.seed;
        for (int go = 1;; go++) { const uint64_t seed = (r.seed + uint64_t(go) - 1) & 0xFFFFFFFFu;
        Rows x(size_t(rows) * CH); moss::Noise noise(go == 1 ? r.seed : seed); noise.fill(x); if (r.vary > 0) { Rows y(x.size()); moss::Noise(r.other).fill(y); const double a = r.vary * 1.57079632679489662; for (size_t k = 0; k < x.size(); k++) x[k] = float(std::cos(a) * x[k] + std::sin(a) * y[k]); }
        const auto on = [&](int i, int n) { return progress("step", i, n); }; const auto fresh = [&](Rows& v) { noise.fill(v); };
        if (r.task == Task::Reword) { auto now_words = plan.caption; plan.caption = trim(r.old_caption); std::string l = trim(r.old_lyrics); const auto was = song_with(told(FREE), reader_->words(sing(l.empty() ? "[Instrumental]" : l))); plan.caption = now_words; x = given; if (!reword(w, x, r.edit_from, r.edit_to, r.draws, [&](const Rows& x, size_t i, bool old, bool plain_one, Rows& v) { engine_->step(R, context, x, plain_one ? plain : old ? was : song, i, v); }, fresh, on)) return {}; }
        else { if (r.task == Task::Cover && r.close > 0) for (size_t k = 0; k < x.size(); k++) x[k] = w.at[0] * x[k] + (1 - w.at[0]) * given[k];
        if (!walk(w, x, [&](const Rows& x, size_t i, bool with, bool without_words, Rows& v) { engine_->step(R, with ? context : context_free, x, without_words ? plain : with ? song : song_free, i, v); }, fresh, on, keep.keep.empty() ? nullptr : &keep)) return {}; }
        if (r.scale != 1 || r.lift != 0) for (float& a : x) a = float(a * r.scale + r.lift); latent = x; lap(t.steps);
        auto sound = decoder_->decode(x, [&](float share) { return progress("decode", int(share * 100), 100); }); if (sound.empty()) return {}; clicks = {}; if (r.mend) clicks.run(sound); lap(t.decode); if (sourced) sound.resize(source.size());
        if (judged) { const auto s = likeness->of(sound); const bool copy = s.copy > 0.9, invented = r.task == Task::Extract && s.found < 0.83; const double rank = copy ? -s.copy : r.task == Task::Extract ? s.found : 1; outcome.tries = go;
            if (rank > best_rank) { best_rank = rank; best = sound; best_rows = latent; best_clicks = clicks; outcome.seed = go == 1 ? r.seed : seed; outcome.doubt = copy ? "copy" : invented ? "made up" : ""; }
            if ((copy || invented) && go < r.tries) continue; sound.swap(best); latent.swap(best_rows); clicks = best_clicks; } if (r.task == Task::Repaint) { splice(sound, source, from, to, 0.05 * (1 - r.fresh)); if (times) *times = t; return sound; } if (r.task == Task::Lego && r.mix) for (size_t i = 0; i < sound.size(); i++) sound[i] += source[i]; float top = 0; for (float a : sound) top = std::max(top, std::fabs(a)); if (top > 1e-6f) for (float& a : sound) a *= 0.8912509f / top;  // the loudest point at -1 dB, as ACE-Step does it: MP3 and Opus overshoot a little
        fade(sound, r.fade_in, r.fade_out); if (times) *times = t; return sound; }
    }
    bool hear(const std::vector<float>& sound, float heat, uint64_t seed, const Progress& progress) override {
        if (!planner_) throw std::runtime_error("the song planner is not loaded, and it is the part that listens"); if (sound.size() < 2 * RATE || sound.size() / 2 > size_t(600) * RATE) throw std::runtime_error("a recording of 1 to 600 seconds is needed"); plan = {}; codes.clear(); heard.clear(); if (!progress("listen", 0, 100)) return false;
        Rows given; { const Ears ears(q_, vae_); given = ears.encode(sound, [&](float share) { return progress("listen", int(share * 100), 100); }); } if (given.empty()) return false; for (int i = int(given.size() / CH), k = 0; (i + k) % 5; k++) given.insert(given.end(), silence_.begin() + k * CH, silence_.begin() + (k + 1) * CH);
        auto& P = *planner_; auto& T = *plan_words_; { Room& R = room(1024); codes = Listener(q_, fast_.empty() ? full_ : fast_).run(R, given); } auto ids = T.encode("<|im_start|>system\n# Instruction\nUnderstand the given musical conditions and describe the audio semantics accordingly:\n\n<|im_end|>\n<|im_start|>user\n"); for (int c : codes) ids.push_back(Planner::FIRST_CODE + c); for (int i : T.encode("<|im_end|>\n<|im_start|>assistant\n")) ids.push_back(i);
        { const std::vector<int> p[2] = {ids, T.encode("<|im_start|>")}; P.begin(room(int(ids.size())), p, 3000); } plan.seconds = std::clamp(int(std::lround(double(sound.size() / 2) / RATE)), 10, 600); Chooser chance(seed + 1); const Taste free{1, 1, heat, 0}; if (!fields(chance, free, true, true, progress)) return false; std::vector<float> s[2]; const int end = 151645; auto say = [&](const std::string& t) { for (int i : T.encode(t)) P.step(i); }; say("</think>\n\n");
        for (int n = 0; n < 1500; n++) { if (n % 8 == 0 && !progress("lyrics", n, 0)) return false; P.scores(0, Planner::WORDS, s); for (auto& v : s) for (int id : {151643, 151644}) v[id] = -1e30f; const int c = chance.pick(s, {}, free); if (c == end) break; heard += T.decode(c); P.step(c); }
        heard = trim(heard); for (const std::string head : {"# Lyric"}) if (heard.rfind(head, 0) == 0) heard = trim(heard.substr(head.size())); return true;
    }
private:
    // Thirty seconds of a recording whose sound is to be taken up: ten from its beginning, ten from the middle and ten from the end, as ACE-Step picks them. A short one is repeated.
    static std::vector<float> pieces(const std::vector<float>& s, uint64_t seed) {
        const size_t TEN = size_t(10) * RATE; std::vector<float> a = s; while (a.size() / 2 < 3 * TEN) a.insert(a.end(), s.begin(), s.end()); const size_t n = a.size() / 2, third = n / 3; std::mt19937_64 r(seed + 2); std::vector<float> o; for (size_t i = 0; i < 3; i++) { const size_t have = i < 2 ? third : n - 2 * third, at = i * third + (have > TEN ? size_t(r() % (have - TEN + 1)) : 0); o.insert(o.end(), a.begin() + std::ptrdiff_t(at * 2), a.begin() + std::ptrdiff_t((at + TEN) * 2)); } return o; }
    // Everything outside of the new part is the recording itself, value for value; over `soft` seconds next to it the two run into each other. A new part that is too loud is made quieter as a whole.
    static void splice(std::vector<float>& sound, const std::vector<float>& source, double from, double to, double soft) {
        const int64_t n = int64_t(sound.size() / 2), a = std::min<int64_t>(n, int64_t(from * RATE)), b = std::min<int64_t>(n, int64_t(to * RATE)), s = int64_t(soft * RATE), l = std::max<int64_t>(0, a - s), h = std::min(n, b + s); float top = 0; for (int64_t i = l * 2; i < h * 2; i++) top = std::max(top, std::fabs(sound[size_t(i)])); const float k = top > 0.99f ? 0.99f / top : 1.0f;
        for (int64_t i = 0; i < n; i++) { const float m = i < l || i >= h ? 0.0f : i < a ? float(i - l + 1) / float(a - l + 1) : i < b ? 1.0f : float(h - i) / float(h - b + 1); for (int c = 0; c < 2; c++) { float& v = sound[size_t(i * 2 + c)]; v = m * k * v + (1 - m) * source[size_t(i * 2 + c)]; } } }
    static std::vector<float> times_of(int steps, double shift) { std::vector<float> s; for (int i = 0; i < steps; i++) { const double u = 1 - double(i) / steps; s.push_back(float(shift * u / (1 + (shift - 1) * u))); } return s; }
    // The fast model knows only the twenty amounts of noise that eight steps with the shifts 1, 2 and 3 meet: each time becomes the nearest of them.
    static std::vector<float> known(std::vector<float> t) { std::vector<float> all; for (int s = 1; s <= 3; s++) for (float a : times_of(8, s)) all.push_back(a); for (float& a : t) a = *std::min_element(all.begin(), all.end(), [&](float x, float y) { return std::fabs(x - a) < std::fabs(y - a); }); return t; }
    static void fade(std::vector<float>& s, double in, double out) { const size_t n = s.size() / 2; auto ramp = [&](double seconds, bool end) { const size_t m = std::min(n, size_t(seconds * RATE)); for (size_t i = 0; i < m; i++) { const float g = m > 1 ? float(i) / float(m - 1) : 0.0f; const size_t k = end ? n - 1 - i : i; s[k * 2] *= g; s[k * 2 + 1] *= g; } }; ramp(in, false); ramp(out, true); }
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
    // The song's description, field by field. The fields' names and what is already in `plan` are given to the planner; it chooses the rest.
    bool fields(Chooser& chance, const Taste& free, bool fuller, bool tongue, const Progress& progress) {
        auto& P = *planner_; auto& T = *plan_words_; std::vector<float> s[2];
        int count = 0; bool go = true; auto put = [&](const std::vector<int>& v) { for (int i : v) { P.step(i); if (!(count++ % 8)) go = go && progress("plan", count, 0); } };
        auto field = [&](const std::string& name, const std::vector<std::string>& values) {  // one of these values, token by token
            put(T.encode(name + ":")); std::vector<std::vector<int>> left; for (auto& v : values) left.push_back(T.encode(" " + v + "\n")); std::vector<int> so;
            while (go) { std::vector<int> can; for (auto& l : left) if (l.size() > so.size()) can.push_back(l[so.size()]); if (can.empty()) break; std::sort(can.begin(), can.end()); can.erase(std::unique(can.begin(), can.end()), can.end()); int c = can[0]; if (can.size() > 1) { P.scores(0, Planner::WORDS, s); c = chance.pick(s, can, free); }
                so.push_back(c); put({c}); std::erase_if(left, [&](auto& l) { return l.size() < so.size() || l[so.size() - 1] != c; }); }
            for (auto& v : values) if (T.encode(" " + v + "\n") == so) return v; return std::string(); };
        auto numbers = [](int a, int b) { std::vector<std::string> v; for (int i = a; i <= b; i++) v.push_back(std::to_string(i)); return v; }; auto number = [&](const std::string& name, int& v, std::vector<std::string> can) { if (v) can = {std::to_string(v)}; const auto got = field(name, can); if (!got.empty()) v = std::stoi(got); };
        put(T.encode("<think>\n")); number("bpm", plan.bpm, numbers(30, 300));
        if (go) { put(T.encode("caption:")); if (!fuller) put(T.encode(yaml("caption", plan.caption).substr(8)));
            else { std::string text; bool line = false; const int quote = T.find("`"); for (int n = 0; n < 512 && go; n++) { P.scores(0, Planner::WORDS, s); if (line) { const auto next = T.decode(chance.best(s, 1)); if (next.empty() || (next[0] != ' ' && next[0] != '\t')) break; } for (auto& v : s) { if (quote >= 0) v[quote] = -1e30f; for (int id : {151643, 151644, 151645}) v[id] = -1e30f; } const int c = chance.pick(s, {}, free); const auto w = T.decode(c); text += w; line = w.find('\n') != std::string::npos; put({c}); }
                if (!line) put(T.encode("\n")); std::string joined; std::istringstream in(text); for (std::string l; std::getline(in, l);) if (l = trim(l); !l.empty()) joined += (joined.empty() ? "" : " ") + l; if (joined.size() > 1 && joined.front() == '\'' && joined.back() == '\'') { joined = joined.substr(1, joined.size() - 2); for (size_t i; (i = joined.find("''")) != std::string::npos;) joined.erase(i, 1); } if (!joined.empty()) plan.caption = joined; } }
        if (go) number("duration", plan.seconds, numbers(10, 600)); if (go) { const auto k = field("keyscale", plan.key.empty() ? song_keys() : std::vector<std::string>{plan.key}); if (!k.empty()) plan.key = k; } if (go && (tongue || !plan.language.empty())) { const auto l = field("language", plan.language.empty() ? languages() : std::vector<std::string>{plan.language}); if (!l.empty()) plan.language = l; } if (go) number("timesignature", plan.beats, {"2", "3", "4", "6"});
        return go;
    }
    // The planner's two parts: the description, field by field, and the codes. Only the codes are guided: words would be cut short by it. The fields' names and what the user has set are given to it; it chooses the rest.
    bool write(const Request& r, const std::string& lyrics, const Progress& progress) {
        auto& P = *planner_; auto& T = *plan_words_; Chooser chance(r.seed + 1); std::vector<float> s[2]; Taste free = r.taste; free.guide = 1; const std::string user = "# Caption\n" + plan.caption + "\n\n# Lyric\n" + lyrics + "\n";
        if (r.details) {
        { std::vector<int> p[2] = {T.encode(ask(user, "")), T.encode(ask("# Lyric\n" + lyrics + "\n", ""))}; if (std::max(p[0].size(), p[1].size()) > 3000) throw std::runtime_error("the lyrics are too long for the planner"); P.begin(room(int(std::max(p[0].size(), p[1].size()))), p, 1000); }
        if (!fields(chance, free, r.fuller, r.tongue, progress)) return false; } if (!plan.seconds) plan.seconds = 60; const int n = plan.seconds * 5;  // The codes follow in the same turn, which must not be closed: at its end the planner has nothing more to say, and the first codes go astray. The other prompt is the one of its training.
        { std::vector<int> p[2] = {T.encode(ask(user, "<think>\n" + trim(plan_text(plan)) + "\n</think>\n\n")), T.encode(ask(r.avoid, "<think>\n\n</think>\n\n"))}; P.begin(room(int(std::max(p[0].size(), p[1].size()))), p, n + 8); }
        for (int i = 0; i < n; i++) { if (i % 25 == 0 && !progress("sketch", i, n)) return false; P.scores(Planner::FIRST_CODE, Planner::CODES, s); codes.push_back(chance.pick(s, {}, r.taste)); if (i + 1 < n) P.step(Planner::FIRST_CODE + codes.back()); } return progress("sketch", n, n);
    }
    std::string vae_; std::function<void(const std::string&)> say_; typename On::Device q_ = On::open(); Tokenizer words_; std::vector<float> silence_; std::string fast_, full_; bool is_full_ = false; std::unique_ptr<Reader> reader_; std::unique_ptr<Engine> engine_; std::unique_ptr<Sound> decoder_; std::unique_ptr<Planner> planner_; std::unique_ptr<Tokenizer> plan_words_; std::unique_ptr<Room> room_;
};
// f.device: "arc" (the graphics card), "xe" (a graphics unit without XMX, only in music_xe.exe, which has no "arc") or "cpu".
inline std::unique_ptr<Pipeline> open_pipeline(const Files& f, std::function<void(const std::string&)> say = {}) {
    if (f.device == "cpu") return std::make_unique<PipelineOn<OnCpu>>(f, say); if (f.device == (XMX ? "arc" : "xe")) return std::make_unique<PipelineOn<OnCard>>(f, say); throw std::runtime_error(f.device == "xe" ? "for the Iris Xe there is a program of its own, music_xe.exe" : "the device can be " + std::string(XMX ? "arc" : "xe") + " or cpu, not " + f.device);
}
} // namespace b4a::ace
