// From a text to speech with Qwen3-TTS: a ready-made voice, one that is described in words, or one that is heard in a recording. The sound comes in pieces while it is being made.
// How the prompt is put together, the rules for choosing codes and the numbers of the special ones follow Qwen3-TTS (Apache-2.0), qwen_tts/core/models/modeling_qwen3_tts.py; the code is our own.
#pragma once
#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <random>
#include <sstream>
#include "json.hpp"
#include "talker_tts.hpp"
#include "token_files.hpp"
#include "vae_qwen_tts.hpp"

namespace b4a::tts {
enum class Voice { Ready, Designed, Cloned };
inline const char* kind_name(Voice k) { return k == Voice::Ready ? "ready-made voices" : k == Voice::Designed ? "described voices" : "cloned voices"; }
struct Files { std::string ready, design, clone, device = "arc"; };  // folders; one of them is enough
struct Request { Voice kind = Voice::Ready; std::string text, speaker, language, how;  // speaker: a ready-made one; language: empty means that the model finds out; how: the description of the voice, or for a ready-made one how it speaks
    Rows clip; std::string clip_text;  // cloned: 24,000 values a second, and the words that are spoken there, if they are known
    uint64_t seed = 0; float heat = 0.9f; int top = 50, frames = 0; };  // frames: at most so many of 80 ms; 0: what suits the text
struct Times { double load = 0, listen = 0, first = 0, write = 0, sound = 0; int frames = 0; bool cut = false; };  // first: until the first piece of sound; cut: it did not come to its end

// What config.json says about a model.
struct About { Voice kind; std::vector<std::pair<std::string, int>> speakers, languages; std::vector<std::pair<std::string, std::string>> dialects; bool large = false;
    int find(const std::vector<std::pair<std::string, int>>& l, const std::string& n) const { for (auto& [k, v] : l) if (k == n) return v; return -1; } };
inline std::filesystem::path path_of(const std::string& p) { return std::filesystem::path(reinterpret_cast<const char8_t*>(p.c_str())); }
inline About about(const std::string& folder) {
    std::ifstream f(path_of(folder + "/config.json"), std::ios::binary); if (!f) throw std::runtime_error("cannot read " + folder + "/config.json"); const std::string s(std::istreambuf_iterator<char>(f), {}); const Json j = Json::parse(s.data(), s.data() + s.size()); const auto& t = j.at("talker_config"); About a; const std::string k = j.at("tts_model_type").s;
    if (k == "custom_voice") a.kind = Voice::Ready; else if (k == "voice_design") a.kind = Voice::Designed; else if (k == "base") a.kind = Voice::Cloned; else throw std::runtime_error("this kind of Qwen3-TTS model is not known: " + k); a.large = j.at("tts_model_size").s == "1b7";
    if (auto* v = t.get("spk_id")) for (auto& [n, x] : v->o) a.speakers.emplace_back(n, int(x.i)); if (auto* v = t.get("codec_language_id")) for (auto& [n, x] : v->o) a.languages.emplace_back(n, int(x.i)); if (auto* v = t.get("spk_is_dialect")) for (auto& [n, x] : v->o) if (x.kind == Json::Text) a.dialects.emplace_back(n, x.s); return a; }

class Picker {  // one code by chance, among the likeliest
public:
    Picker(uint64_t seed, float heat, int top) : r_(seed), heat_(heat), top_(size_t(std::max(1, top))) {}
    int pick(const Rows& z) { if (heat_ <= 0) return int(std::max_element(z.begin(), z.end()) - z.begin()); best_.clear(); for (size_t i = 0; i < z.size(); i++) if (z[i] > -1e29f) best_.emplace_back(z[i], int(i)); const size_t n = std::min(top_, best_.size()); if (!n) throw std::runtime_error("no code can follow"); std::partial_sort(best_.begin(), best_.begin() + ptrdiff_t(n), best_.end(), std::greater<>());
        double sum = 0; p_.resize(n); for (size_t i = 0; i < n; i++) sum += p_[i] = std::exp((best_[i].first - best_[0].first) / double(heat_)); double x = std::uniform_real_distribution<double>(0, sum)(r_); for (size_t i = 0; i < n; i++) if ((x -= p_[i]) < 0) return best_[i].second; return best_[0].second; }
private:
    std::mt19937_64 r_; float heat_; size_t top_; std::vector<std::pair<float, int>> best_; std::vector<double> p_;
};

class Pipeline {
    enum { START = 151644, END = 151645, ASSISTANT = 77091, LINE = 198, PAD = 151671, BEGIN = 151672, FINISH = 151673, C_PAD = 2148, C_BEGIN = 2149, C_END = 2150, THINK = 2154, NO_THINK = 2155, THINK_BEGIN = 2156, THINK_END = 2157 };
    struct Model { About about; std::unique_ptr<SafeTensors> file; std::unique_ptr<Tables> tables; std::unique_ptr<Talker> talker; std::unique_ptr<Ear> ear; };
    struct Heard { size_t mark; std::vector<int> codes; Rows who[3]; };
public:
    using Say = std::function<void(const std::string&)>;
    Pipeline(const Files& f, Say say) : say_(say ? say : [](const std::string&) {}), q_(moss::open_unit()) {
        const std::string* at[3] = {&f.ready, &f.design, &f.clone}; std::string any; for (int i = 0; i < 3; i++) if (!at[i]->empty()) { folder_[i] = *at[i]; const auto a = about(*at[i]); if (int(a.kind) != i) throw std::runtime_error(*at[i] + " is the model for " + kind_name(a.kind) + ", not for " + kind_name(Voice(i))); if (any.empty()) any = *at[i]; } if (any.empty()) throw std::runtime_error("no speech model is named");
        words_ = std::make_unique<Tokenizer>(moss::TokenFiles(words(any))); if (words_->find("<|im_start|>") != START || words_->find("<tts_pad>") >= 0 && words_->find("<tts_pad>") != PAD) throw std::runtime_error("the vocabulary is not Qwen3-TTS's");
        say_("loading the sound decoder"); sound_ = std::make_unique<SafeTensors>(any + "/speech_tokenizer/model.safetensors"); front_ = std::make_unique<Front>(*sound_, th_); decoder_ = std::make_unique<VoiceDecoder>(q_, *sound_); for (int i = 0; i < 3; i++) if (!folder_[i].empty()) { model(Voice(i)); break; }
    }
    size_t vram() const { return decoder_->vram() + (model_ ? model_->talker->vram() : 0); }
    bool has(Voice k) const { return !folder_[int(k)].empty(); }
    // piece: gets the sound as it is made, and says whether to go on.
    Times make(const Request& r, const std::function<bool(const float*, size_t)>& piece) {
        Times time; double t0 = now(); const double start = t0; if (!has(r.kind)) throw std::runtime_error(std::string("the model for ") + kind_name(r.kind) + " is not set up"); auto& m = model(r.kind); auto& T = *m.tables; const size_t D = T.D; time.load = now() - t0; const auto text = words_->encode(r.text); if (text.empty()) throw std::runtime_error("there is nothing to say");
        std::vector<int> clip; Rows who; if (r.kind == Voice::Cloned) { t0 = now(); auto& h = hear(m, r.clip); who = h.who[int(m.about.large)]; if (!r.clip_text.empty()) clip = h.codes; time.listen = now() - t0; }
        std::string language = r.language; if (r.kind == Voice::Ready) { const int s = m.about.find(m.about.speakers, r.speaker); if (s < 0) throw std::runtime_error("there is no voice named " + r.speaker); who.assign(T.code(s), T.code(s) + D); if (language.empty() || language == "chinese") for (auto& [n, d] : m.about.dialects) if (n == r.speaker) language = d; }
        // The prompt: how to speak; the assistant's turn; language and speaker; and the text, before the codes, or beside those of the clip.
        Rows x; auto add = [&](const float* a, const float* b = nullptr) { const size_t at = x.size(); x.insert(x.end(), a, a + D); if (b) for (size_t k = 0; k < D; k++) x[at + k] += b[k]; }; const Rows marks = T.words({PAD, BEGIN, FINISH, START, ASSISTANT, LINE}); const float *pad = &marks[0], *begin = &marks[D], *finish = &marks[2 * D];
        if (!r.how.empty() && r.kind != Voice::Cloned) { std::vector<int> ids{START}; for (const std::string& s : {std::string("user\n"), r.how}) for (int t : words_->encode(s)) ids.push_back(t); ids.push_back(END); ids.push_back(LINE); const auto w = T.words(ids); x.insert(x.end(), w.begin(), w.end()); }
        for (int i = 3; i < 6; i++) add(&marks[size_t(i) * D]); if (language.empty()) add(T.code(NO_THINK), pad); else { const int l = m.about.find(m.about.languages, language); if (l < 0) throw std::runtime_error("the model does not speak " + language); add(T.code(THINK), pad); add(T.code(THINK_BEGIN), pad); add(T.code(l), pad); } if (language.empty()) add(T.code(THINK_BEGIN), pad); add(T.code(THINK_END), pad); if (!who.empty()) add(who.data(), pad); add(T.code(C_PAD), begin);
        Rows left; const size_t n = clip.size() / BOOKS; if (n) { auto ids = words_->encode(r.clip_text); ids.insert(ids.end(), text.begin(), text.end()); ids.push_back(FINISH); const auto w = T.words(ids); const size_t W = ids.size(); Rows row(D); for (size_t i = 0; i <= n; i++) { if (i) T.frame(&clip[(i - 1) * BOOKS], row.data()); else std::copy_n(T.code(C_BEGIN), D, row.data()); add(row.data(), i < W ? &w[i * D] : pad); } if (W > n + 1) left.assign(w.begin() + ptrdiff_t((n + 1) * D), w.end()); }
        else { const auto w = T.words(text); for (size_t i = 0; i < text.size(); i++) add(&w[i * D], T.code(C_PAD)); add(finish, T.code(C_PAD)); add(T.code(C_BEGIN), pad); }
        const int most = std::min(8192, r.frames > 0 ? r.frames : 125 + 12 * int(text.size())); m.talker->begin(x, most); Picker by(r.seed, r.heat, r.top); std::vector<char> used(CODE, 0); Rows z, y, row(D), rows; std::vector<int> codes; Front::State state; size_t before = 0; int done = 0; bool on = true;
        if (n) { rows = front_->run(state, clip.data(), n); keep(rows, before); } // the voice goes on from the clip, which itself is not played again
        auto out = [&] { const size_t c = codes.size() / BOOKS - size_t(done); if (!c) return; const double a = now(); const auto g = front_->run(state, &codes[size_t(done) * BOOKS], c); rows.insert(rows.end(), g.begin(), g.end()); const auto s = decoder_->decode(rows, before); keep(rows, before); done += int(c); time.sound += now() - a; if (time.first == 0) time.first = now() - start; on = piece(s.data(), s.size()); };
        t0 = now(); int f = 0; for (; f < most && on; f++) { m.talker->scores(z); for (int c = 0; c < CODE; c++) if (used[c]) z[c] = z[c] > 0 ? z[c] / 1.05f : z[c] * 1.05f; for (int c = CODE; c < Talker::SCORES; c++) if (c != C_END || f < 2) z[c] = -1e30f; int code[BOOKS]; code[0] = by.pick(z); if (code[0] == C_END) break; used[code[0]] = 1;
            m.talker->start(code[0], y); for (int b = 1; b < BOOKS; b++) { code[b] = by.pick(y); if (b < BOOKS - 1) m.talker->next(b, code[b], y); } codes.insert(codes.end(), code, code + BOOKS); T.frame(code, row.data()); const float* e = size_t(f) * D < left.size() ? &left[size_t(f) * D] : pad; for (size_t k = 0; k < D; k++) row[k] += e[k]; if (f + 1 < most) m.talker->step(row.data()); if (f + 1 - done >= (done ? 25 : 10)) out(); }
        time.cut = f == most; if (on) out(); time.frames = f; time.write = now() - t0 - time.sound; return time;
    }
private:
    static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
    static void keep(Rows& rows, size_t& before) { const size_t n = rows.size() / FRONT, k = std::min(n, size_t(VoiceDecoder::OVER)); rows.erase(rows.begin(), rows.end() - ptrdiff_t(k * FRONT)); before = k; }
    // One of the published folders came without vocab.json. All have the same vocabulary, so another one's will do.
    static std::string words(const std::string& folder) { const auto p = path_of(folder); auto whole = [](const std::filesystem::path& d) { std::error_code e; for (auto* n : {"vocab.json", "merges.txt", "tokenizer_config.json"}) if (!std::filesystem::is_regular_file(d / n, e)) return false; return true; }; if (whole(p)) return folder; std::error_code e; for (auto& d : std::filesystem::directory_iterator(std::filesystem::absolute(p).parent_path(), e)) if (d.path().filename().string().rfind("Qwen3-TTS", 0) == 0 && whole(d.path())) { const auto u = d.path().u8string(); return {u.begin(), u.end()}; } throw std::runtime_error("vocab.json is missing in " + folder); }
    Model& model(Voice k) { if (model_ && model_->about.kind == k) return *model_; say_(std::string("loading the model for ") + kind_name(k)); model_.reset(); auto m = std::make_unique<Model>(); m->about = about(folder_[int(k)]); m->file = std::make_unique<SafeTensors>(folder_[int(k)] + "/model.safetensors"); const size_t D = size_t(talker_width(*m->file)); m->tables = std::make_unique<Tables>(*m->file, th_, D); m->talker = open_talker(q_, *m->file, *m->tables); if (k == Voice::Cloned) m->ear = std::make_unique<Ear>(*m->file, th_, D); model_ = std::move(m); return *model_; }
    Heard& hear(Model& m, const Rows& clip) { if (clip.size() < 24000) throw std::runtime_error("the recording is shorter than a second"); size_t mark = clip.size(); for (float v : clip) { uint32_t u; std::memcpy(&u, &v, 4); mark = (mark ^ u) * 1099511628211ull; } auto it = std::find_if(heard_.begin(), heard_.end(), [&](const Heard& h) { return h.mark == mark; });
        if (it == heard_.end()) { say_("listening to the recording"); if (!listener_) listener_ = std::make_unique<Listener>(*sound_, th_); if (heard_.size() >= 8) heard_.erase(heard_.begin()); heard_.push_back({mark, listener_->run(clip), {}}); it = heard_.end() - 1; } auto& w = it->who[int(m.about.large)]; if (w.empty()) w = m.ear->run(bands(th_, clip)); return *it; }
    Say say_; sycl::queue q_; Threads th_; std::string folder_[3]; std::unique_ptr<Tokenizer> words_; std::unique_ptr<SafeTensors> sound_; std::unique_ptr<Front> front_; std::unique_ptr<Listener> listener_; std::unique_ptr<VoiceDecoder> decoder_; std::unique_ptr<Model> model_; std::vector<Heard> heard_;
};
} // namespace b4a::tts
