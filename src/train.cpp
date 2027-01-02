// Trains a LoRA for an image model on its int8 weights. serve/train.py prepares the pictures, writes the job and starts this program.
// Usage: train job.json
// The job: {"family": "moss-image" | "anima", "model", "encoder", "vae", "tokenizer", "tokenizer2" (Anima): files, "folder": where everything goes, "name": of the LoRA, "trigger": for the file's notes, "rank", "alpha", "steps", "rate", "warmup", "batch",
//   "decay", "drop": share of steps without the words, "seed", "save_every", "sample_every", "noise": "usual" | "even" | "middle", "bytes": true for 8-bit averages in the optimizer,
//   "items": [{"pixels": file of height x width x 3 bytes, "width", "height", "words", "key"}], "format": "fp16" | "bf16" of the saved LoRA, "samples": [{"words", "key", "width", "height", "seed"}], "sample_steps", "sample_cfg",
//   "check_every": how often the error is measured on the same few pictures with the same noise}
// key: a name for the text, under which what the text encoder makes of it is kept; the pictures' latents are kept beside their pixels. Nothing is worked out twice, whatever stops the program.
// In, one per line: "stop" (saves the state and ends; the same job goes on from there), "stop keep" (writes the LoRA as well), "pace MS" (a pause after each step). The end of the input is a stop, too. Out: one JSON object per line.
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <iostream>
#include "pipeline_anima.hpp"
#include "train_anima.hpp"
#include "train_moss.hpp"
using namespace b4a; using namespace b4a::train;
namespace fs = std::filesystem;
static fs::path path_of(const std::string& s) { return fs::path(reinterpret_cast<const char8_t*>(s.c_str())); }
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static std::string quoted(const std::string& s) { std::string o = "\""; char b[8]; for (unsigned char c : s) if (c == '"' || c == '\\') { o += '\\'; o += char(c); } else if (c < 32) { snprintf(b, 8, "\\u%04x", c); o += b; } else o += char(c); return o + "\""; }
static void say(const std::string& s) { static std::mutex m; std::lock_guard<std::mutex> l(m); fputs((s + "\n").c_str(), stdout); fflush(stdout); }
static void tell(const std::string& what) { say("{\"ev\":\"note\",\"text\":" + quoted(what) + "}"); }

struct Words { std::string text, key; }; struct Item { std::string pixels; int w = 0, h = 0; Words words; }; struct Sample { Words words; int w = 512, h = 512; uint64_t seed = 1; };
struct Job {
    std::string family, model, encoder, vae, tokenizer, tokenizer2, name, trigger, noise = "usual", format = "fp16"; fs::path folder; int rank = 32, steps = 2000, warmup = 0, batch = 1, save_every = 250, sample_every = 250, sample_steps = 25, check_every = 50; float alpha = 32, rate = 1e-4f, decay = 0.01f, drop = 0.05f, sample_cfg = 3; uint64_t seed = 1; bool bytes = true; std::vector<Item> items; std::vector<Sample> samples;
    explicit Job(const std::string& file) {
        std::ifstream f(path_of(file), std::ios::binary); if (!f) throw std::runtime_error("cannot open " + file); std::string s((std::istreambuf_iterator<char>(f)), {}); const Json j = Json::parse(s.data(), s.data() + s.size());
        const auto text = [&](const Json& o, const char* k, std::string& to, bool must = true) { if (auto* v = o.get(k)) to = v->s; if (must && to.empty()) throw std::runtime_error(std::string("the job lacks ") + k); }; const auto num = [](const Json& o, const char* k, auto& to) { if (auto* v = o.get(k)) to = std::remove_reference_t<decltype(to)>(v->num()); };
        std::string folder_; text(j, "family", family); text(j, "model", model); text(j, "encoder", encoder); text(j, "vae", vae); text(j, "tokenizer", tokenizer); text(j, "tokenizer2", tokenizer2, family == "anima"); text(j, "folder", folder_); text(j, "name", name); text(j, "trigger", trigger, false); text(j, "noise", noise); text(j, "format", format); folder = path_of(folder_);
        num(j, "rank", rank); alpha = float(rank); num(j, "alpha", alpha); num(j, "steps", steps); num(j, "rate", rate); num(j, "warmup", warmup); num(j, "batch", batch); num(j, "decay", decay); num(j, "drop", drop); num(j, "seed", seed); num(j, "save_every", save_every); num(j, "sample_every", sample_every); num(j, "sample_steps", sample_steps); num(j, "check_every", check_every); num(j, "sample_cfg", sample_cfg); if (auto* v = j.get("bytes")) bytes = v->i != 0;
        const auto words = [&](const Json& o) { Words w; if (auto* v = o.get("words")) w.text = v->s; text(o, "key", w.key); return w; };
        for (auto& o : j.at("items").a) { Item i; text(o, "pixels", i.pixels); num(o, "width", i.w); num(o, "height", i.h); i.words = words(o); if (i.w < 256 || i.h < 256 || i.w > 2048 || i.h > 2048 || i.w % 64 || i.h % 64) throw std::runtime_error("a picture's sides must be multiples of 64 from 256 to 2048"); items.push_back(std::move(i)); }
        if (auto* l = j.get("samples")) for (auto& o : l->a) { Sample i; num(o, "width", i.w); num(o, "height", i.h); num(o, "seed", i.seed); i.words = words(o); if (i.w < 256 || i.h < 256 || i.w > 1024 || i.h > 1024 || i.w % 64 || i.h % 64) throw std::runtime_error("a sample's sides must be multiples of 64 from 256 to 1024"); samples.push_back(std::move(i)); }
        if (items.empty()) throw std::runtime_error("there are no pictures to learn from"); if (steps < 1 || batch < 1 || batch > 64 || !(rate > 0 && rate < 1) || !(drop >= 0 && drop <= 1) || sample_steps < 1) throw std::runtime_error("a setting is out of its range"); if (noise != "usual" && noise != "even" && noise != "middle") throw std::runtime_error("noise: usual, even or middle"); if (format != "fp16" && format != "bf16") throw std::runtime_error("format: fp16 or bf16");
    }
};
// Numbers that were worked out once. A file is complete or not there.
static bool had(const fs::path& p, std::vector<float>& v) { std::ifstream f(p, std::ios::binary | std::ios::ate); if (!f) return false; const size_t n = size_t(f.tellg()); if (!n || n % 2) return false; std::vector<sycl::half> h(n / 2); f.seekg(0); f.read(reinterpret_cast<char*>(h.data()), std::streamsize(n)); if (!f) return false; v.assign(h.begin(), h.end()); return true; }
// A short name for a model file, so that what one encoder made is not taken for another's.
static std::string sort_of(const std::string& file) { const auto p = path_of(file); std::error_code e; const auto n = p.filename().u8string(); uint64_t h = 1469598103934665603u ^ uint64_t(fs::file_size(p, e)); if (e) throw std::runtime_error("cannot open " + file); for (auto c : n) h = (h ^ uint8_t(c)) * 1099511628211u; char b[20]; snprintf(b, 20, ".%08x", unsigned(h ^ h >> 32)); return b; }
static void hold(const fs::path& p, const std::vector<float>& v) { std::vector<sycl::half> h(v.begin(), v.end()); auto t = p; t += ".new"; { std::ofstream f(t, std::ios::binary); f.write(reinterpret_cast<const char*>(h.data()), std::streamsize(h.size() * 2)); if (!f) throw std::runtime_error("cannot write into the training's folder; is the drive full?"); } fs::rename(t, p); }

// What an image model family needs to know to be trained.
class Pupil {
public:
    virtual ~Pupil() = default; virtual Slots& slots() = 0; virtual size_t vram() const = 0;
    virtual double learn(size_t item, bool silent, float time, uint64_t seed, float weight) = 0;  // silent: without its words. Returns the loss
    virtual double measure(size_t item, float time, uint64_t seed) = 0;  // the loss alone
    virtual std::vector<uint8_t> paint(const Sample& s, int steps, float cfg, const std::function<bool()>& go) = 0;
    virtual std::string line(const std::string& matrix) const = 0;  // the matrix's name in the LoRA's file
    virtual const char* kind() const = 0;
};
static std::vector<uint8_t> pixels(const Item& i) { std::ifstream f(path_of(i.pixels), std::ios::binary); std::vector<uint8_t> v(size_t(i.w) * i.h * 3); f.read(reinterpret_cast<char*>(v.data()), std::streamsize(v.size())); if (!f) throw std::runtime_error("cannot read " + i.pixels); return v; }
static std::string kohya(std::string s) { std::replace(s.begin(), s.end(), '.', '_'); return "lora_unet_" + s; }
using Stop = std::function<bool()>;
// A picture with its noise, and the direction from the one to the other, which the model is to name.
static void mix(const std::vector<float>& latent, float time, uint64_t seed, std::vector<float>& x, std::vector<float>& to) { std::vector<float> noise(latent.size()); Noise(seed).fill(noise); x.resize(noise.size()); to.resize(noise.size()); for (size_t k = 0; k < x.size(); k++) { x[k] = noise[k] * time + latent[k] * (1 - time); to[k] = noise[k] - latent[k]; } }
static double apart(const std::vector<float>& a, const std::vector<float>& b) { double s = 0; for (size_t k = 0; k < a.size(); k++) s += (double(a[k]) - b[k]) * (double(a[k]) - b[k]); return s / double(a.size()); }
class Moss : public Pupil {
public:
    Moss(const Job& j, const Stop& stop) : q_(open_unit()) {
        const auto cache = j.folder / "cache"; fs::create_directories(cache); std::vector<const Words*> all{&none_}; const auto text = sort_of(j.encoder) + ".text", latent = sort_of(j.vae) + ".latent"; for (auto& i : j.items) all.push_back(&i.words); for (auto& s : j.samples) all.push_back(&s.words);
        { std::unique_ptr<TextEncoder> reader; std::unique_ptr<Tokenizer> words; int at = 0, of = 0; for (auto* w : all) of += !fs::exists(cache / path_of(w->key + text));
            for (auto* w : all) { if (stop()) return; auto& rows = texts_[w->key]; if (!rows.empty() || had(cache / path_of(w->key + text), rows)) continue; if (!reader) { tell("loading the prompt reader"); words = std::make_unique<Tokenizer>(TokenFiles(j.tokenizer)); reader = std::make_unique<TextEncoder>(q_, j.encoder); }
                const auto a = w->text.find_first_not_of(" \t\r\n"), b = w->text.find_last_not_of(" \t\r\n"); auto ids = words->encode("<|im_start|>user\n" + (a == std::string::npos ? "" : w->text.substr(a, b - a + 1)) + "<|im_end|>\n<|im_start|>assistant\n<think>\n"); if (ids.size() > 4096) ids.resize(4096); rows = reader->run(ids); hold(cache / path_of(w->key + text), rows); say("{\"ev\":\"texts\",\"at\":" + std::to_string(++at) + ",\"of\":" + std::to_string(of) + "}"); } }
        { std::unique_ptr<Encoder> eye; int at = 0; for (auto& i : j.items) { if (stop()) return; Seen s; s.h = i.h / 16; s.w = i.w / 16; s.key = i.words.key; const auto p = path_of(i.pixels + latent); if (!had(p, s.latent) || s.latent.size() != size_t(LATENT) * s.h * s.w) { if (!eye) { tell("loading the picture encoder"); eye = std::make_unique<Encoder>(q_, j.vae); } s.latent = eye->encode(pixels(i).data(), s.h, s.w); hold(p, s.latent); } seen_.push_back(std::move(s)); say("{\"ev\":\"pictures\",\"at\":" + std::to_string(++at) + ",\"of\":" + std::to_string(j.items.size()) + "}"); } }
        int most = 0; const auto length = [&](const std::string& k) { return int(std::max(texts_.at(k).size(), texts_.at("").size()) / TEXT); }; for (auto& s : seen_) most = std::max(most, s.h * s.w + length(s.key)); for (auto& s : j.samples) most = std::max(most, s.w * s.h / 256 + length(s.words.key));
        tell("loading the image model"); vae_ = j.vae; m_ = std::make_unique<MossTrainer>(q_, j.model, most, j.rank, j.alpha, j.bytes);
    }
    Slots& slots() override { return m_->slots; } size_t vram() const override { return m_->vram(); } const char* kind() const override { return "moss-image-base"; } std::string line(const std::string& m) const override { return kohya(m); }
    double learn(size_t item, bool silent, float time, uint64_t seed, float weight) override {
        auto& s = seen_.at(item); const auto& rows = texts_.at(silent ? "" : s.key); const size_t n = s.latent.size(); std::vector<float> x, to; mix(s.latent, time, seed, x, to);
        const auto p = m_->prompt(rows.data(), int(rows.size() / TEXT), s.h, s.w); m_->times({time}); return m_->learn(x.data(), p, 0, to.data(), weight * 2.0f / float(n));
    }
    double measure(size_t item, float time, uint64_t seed) override {
        auto& s = seen_.at(item); const auto& rows = texts_.at(s.key); std::vector<float> x, to; mix(s.latent, time, seed, x, to); std::vector<float> v(x.size()); const auto p = m_->prompt(rows.data(), int(rows.size() / TEXT), s.h, s.w); m_->times({time}); m_->step(x.data(), p, 0, v.data()); return apart(v, to);
    }
    std::vector<uint8_t> paint(const Sample& s, int steps, float cfg, const std::function<bool()>& go) override {
        const int h = s.h / 16, w = s.w / 16; const auto prompt = [&](const std::string& k) { auto& r = texts_.at(k); return m_->prompt(r.data(), int(r.size() / TEXT), h, w); }; const auto yes = prompt(s.words.key), no = prompt(""); const auto t = simple_times(steps); m_->times(t); std::vector<float> x(size_t(LATENT) * h * w), v(x.size()), u(x.size()); Noise(s.seed).fill(x);
        const Model model = [&](const std::vector<float>& in, size_t i, std::vector<float>& end) { m_->step(in.data(), yes, i, v.data()); if (cfg != 1) { m_->step(in.data(), no, i, u.data()); for (size_t k = 0; k < v.size(); k++) v[k] = u[k] + cfg * (v[k] - u[k]); } for (size_t k = 0; k < v.size(); k++) end[k] = in[k] - t[i] * v[k]; }; if (!euler(x, t, model, [&](size_t) { return go(); })) return {}; Decoder d(q_, vae_); return d.decode(x.data(), h, w);
    }
private:
    struct Seen { std::vector<float> latent; int h = 0, w = 0; std::string key; }; sycl::queue q_; Words none_; std::map<std::string, std::vector<float>> texts_; std::vector<Seen> seen_; std::string vae_; std::unique_ptr<MossTrainer> m_;
};
class Anima : public Pupil {
public:
    Anima(const Job& j, const Stop& stop) : q_(open_unit()), vae_(j.vae) {
        using namespace anima; const auto cache = j.folder / "cache"; fs::create_directories(cache); std::vector<const Words*> all{&none_}; for (auto& i : j.items) all.push_back(&i.words); for (auto& s : j.samples) all.push_back(&s.words); const auto text = sort_of(j.model) + sort_of(j.encoder) + ".text", latent = sort_of(j.vae) + ".latent";
        { std::unique_ptr<ace::Reader> reader; std::unique_ptr<Adapter> adapter; std::unique_ptr<Tokenizer> words; std::unique_ptr<T5Tokens> t5; int at = 0, of = 0; for (auto* w : all) of += !fs::exists(cache / path_of(w->key + text));
            for (auto* w : all) { if (stop()) return; auto& rows = texts_[w->key]; if (!rows.empty() || had(cache / path_of(w->key + text), rows)) continue;
                if (!reader) { tell("loading the prompt reader"); words = std::make_unique<Tokenizer>(TokenFiles(j.tokenizer)); t5 = std::make_unique<T5Tokens>(j.tokenizer2); reader = std::make_unique<ace::Reader>(q_, j.encoder); SafeTensors f(j.model); f.prefix = f.find("net.x_embedder.proj.1.weight") ? "net." : f.find("model.diffusion_model.x_embedder.proj.1.weight") ? "model.diffusion_model." : ""; adapter = std::make_unique<Adapter>(f); }
                auto ids = words->encode(w->text); if (ids.empty()) ids = {151643}; auto second = t5->encode(w->text); if (ids.size() > TEXTS) ids.resize(TEXTS); if (second.size() > TEXTS) { second.resize(TEXTS); second.back() = 1; } ace::Room room(q_, int(ids.size())); rows = adapter->run(reader->run(room, ids), second); hold(cache / path_of(w->key + text), rows); say("{\"ev\":\"texts\",\"at\":" + std::to_string(++at) + ",\"of\":" + std::to_string(of) + "}"); } }
        { std::unique_ptr<anima::Encoder> eye; int at = 0; for (auto& i : j.items) { if (stop()) return; Seen s; s.h = i.h / 16; s.w = i.w / 16; s.key = i.words.key; const auto p = path_of(i.pixels + latent); if (!had(p, s.latent) || s.latent.size() != size_t(Z) * s.h * s.w * 4) { if (!eye) { tell("loading the picture encoder"); eye = std::make_unique<anima::Encoder>(q_, j.vae); } s.latent = eye->encode(pixels(i).data(), s.h * 2, s.w * 2); hold(p, s.latent); } seen_.push_back(std::move(s)); say("{\"ev\":\"pictures\",\"at\":" + std::to_string(++at) + ",\"of\":" + std::to_string(j.items.size()) + "}"); } }
        int most = 0, longest = 0; for (auto& s : seen_) most = std::max(most, s.h * s.w); for (auto& s : j.samples) most = std::max(most, s.w * s.h / 256); for (auto& [k, r] : texts_) longest = std::max(longest, int(r.size() / TD)); tell("loading the image model"); m_ = std::make_unique<AnimaTrainer>(q_, j.model, most, longest, j.rank, j.alpha, j.bytes);
    }
    Slots& slots() override { return m_->slots; } size_t vram() const override { return m_->vram(); } const char* kind() const override { return "anima"; } std::string line(const std::string& m) const override { return kohya(m); }
    double learn(size_t item, bool silent, float time, uint64_t seed, float weight) override { std::vector<float> x, to; ready(item, silent, time, seed, x, to); return m_->learn(x.data(), 0, to.data(), weight * 2.0f / float(x.size())); }
    double measure(size_t item, float time, uint64_t seed) override { std::vector<float> x, to; ready(item, false, time, seed, x, to); std::vector<float> v(x.size()); m_->paint(x.data(), 0, v.data()); return apart(v, to); }
    std::vector<uint8_t> paint(const Sample& s, int steps, float cfg, const std::function<bool()>& go) override {
        const int h = s.h / 16, w = s.w / 16; m_->size(h, w); const auto t = simple_times(steps, anima::SHIFT); m_->times(t); std::vector<float> x(size_t(anima::Z) * h * w * 4), v(x.size()), u(x.size()); Noise(s.seed).fill(x);
        const Model model = [&](const std::vector<float>& in, size_t i, std::vector<float>& end) { m_->words(texts_.at(s.words.key)); m_->paint(in.data(), i, v.data()); if (cfg != 1) { m_->words(texts_.at("")); m_->paint(in.data(), i, u.data()); for (size_t k = 0; k < v.size(); k++) v[k] = u[k] + cfg * (v[k] - u[k]); } for (size_t k = 0; k < v.size(); k++) end[k] = in[k] - t[i] * v[k]; }; if (!euler(x, t, model, [&](size_t) { return go(); })) return {}; anima::Decoder d(q_, vae_); return d.decode(x.data(), h * 2, w * 2);
    }
private:
    void ready(size_t item, bool silent, float time, uint64_t seed, std::vector<float>& x, std::vector<float>& to) { auto& s = seen_.at(item); m_->words(texts_.at(silent ? "" : s.key)); m_->size(s.h, s.w); m_->times({time}); mix(s.latent, time, seed, x, to); }
    struct Seen { std::vector<float> latent; int h = 0, w = 0; std::string key; }; sycl::queue q_; Words none_; std::map<std::string, std::vector<float>> texts_; std::vector<Seen> seen_; std::string vae_; std::unique_ptr<AnimaTrainer> m_;
};

// How much noise a step starts from, 0 .. 1. usual: as MOSS-Image was made, sigmoid(1.09 + 0.95 N) below 0.95, stretched to 1, and one in a hundred from anywhere (its technical report; the
// numbers as sd-scripts, Apache-2.0, documents them). For Anima it is middle, as its trainers use. even: all the same, bent by 3 towards the noise. middle: sigmoid(N).
static float time_of(const std::string& how, std::mt19937_64& r) {
    std::uniform_real_distribution<double> u(0, 1); std::normal_distribution<double> n; double t; const auto s = [](double x) { return 1 / (1 + std::exp(-x)); };
    if (how == "middle") t = s(n(r)); else if (how == "even") t = shifted(u(r), 3); else if (u(r) < 0.01) t = u(r); else { do t = s(1.09 + 0.95 * n(r)); while (t > 0.95); t /= 0.95; } return float(std::max(1e-3, std::min(1.0, t)));
}
static void save(const Job& j, Pupil& p, int step, const fs::path& to) {
    std::string head = "{\"__metadata__\":{", body; const auto note = [&](const char* k, const std::string& v) { head += quoted(k) + ":" + quoted(v) + ","; }; char b[40]; const auto number = [&](double v) { snprintf(b, 40, "%g", v); return std::string(b); };
    note("modelspec.architecture", std::string(p.kind()) + "/lora"); note("modelspec.title", j.name); if (!j.trigger.empty()) note("modelspec.trigger_phrase", j.trigger); note("ss_network_module", "networks.lora"); note("ss_network_dim", std::to_string(j.rank)); note("ss_network_alpha", number(j.alpha)); note("ss_learning_rate", number(j.rate)); note("ss_steps", std::to_string(step)); note("ss_num_train_images", std::to_string(j.items.size())); head += "\"software\":\"balrog4arc\"}";
    const auto put = [&](const std::string& name, const std::vector<float>& v, const std::string& shape) { const bool b16 = j.format == "bf16"; std::vector<uint16_t> h(v.size()); for (size_t i = 0; i < v.size(); i++) { if (b16) { const sycl::ext::oneapi::bfloat16 x = v[i]; std::memcpy(&h[i], &x, 2); } else { const sycl::half x = v[i]; std::memcpy(&h[i], &x, 2); } } const size_t at = body.size(); body.append(reinterpret_cast<const char*>(h.data()), h.size() * 2); head += "," + quoted(name) + ":{\"dtype\":\"" + (b16 ? "BF16" : "F16") + "\",\"shape\":[" + shape + "],\"data_offsets\":[" + std::to_string(at) + "," + std::to_string(body.size()) + "]}"; };
    for (auto& s : p.slots().all()) for (size_t k = 0; k < s.parts.size(); k++) { if (s.parts[k].name.empty()) continue; std::vector<float> d, u; p.slots().get(s, k, d, u); for (float v : u) if (!std::isfinite(v)) throw std::runtime_error("the LoRA left the range of numbers; try a smaller learning rate"); const auto n = p.line(s.parts[k].name), r = std::to_string(s.rank); put(n + ".lora_down.weight", d, r + "," + std::to_string(s.K)); put(n + ".lora_up.weight", u, std::to_string(s.parts[k].rows) + "," + r); put(n + ".alpha", {j.alpha}, ""); }
    head += "}"; while (head.size() % 8) head += ' '; const uint64_t n = head.size(); auto t = to; t += ".new"; { std::ofstream f(t, std::ios::binary); f.write(reinterpret_cast<const char*>(&n), 8); f << head; f.write(body.data(), std::streamsize(body.size())); if (!f) throw std::runtime_error("cannot write the LoRA; is the drive full?"); } fs::rename(t, to); const auto u8 = to.u8string(); say("{\"ev\":\"saved\",\"at\":" + std::to_string(step) + ",\"file\":" + quoted(std::string(u8.begin(), u8.end())) + "}");
}
constexpr char MARK[8] = {'b', '4', 'a', 't', 'r', 'n', '0', '1'};
static void keep(const Job& j, Pupil& p, int step) { const auto to = j.folder / "state.bin"; auto t = to; t += ".new"; { std::ofstream f(t, std::ios::binary); const int32_t v[4] = {step, j.rank, j.bytes, 0}; f.write(MARK, 8); f.write(reinterpret_cast<const char*>(v), 16); p.slots().keep(f); f.flush(); if (!f) throw std::runtime_error("cannot write the state of the training; is the drive full?"); } fs::rename(t, to); }

int main(int argc, char** argv) try {
    if (argc != 2) { puts("train job.json"); return 2; } const Job j(argv[1]); fs::create_directories(j.folder); std::atomic<bool> stop{false}, wanted{false}; std::atomic<int> pace{0};
    std::thread([&] { for (std::string s; std::getline(std::cin, s);) { if (s.rfind("stop", 0) == 0) { if (s.rfind("stop keep", 0) == 0) wanted = true; stop = true; } else if (s.rfind("pace ", 0) == 0) pace = std::min(60000, std::max(0, std::atoi(s.c_str() + 5))); } stop = true; }).detach();  // the input ends with the server: then nobody would hear of this training any more
    const Stop halt = [&] { return stop.load(); };
    std::unique_ptr<Pupil> p; if (j.family == "moss-image") p = std::make_unique<Moss>(j, halt); else if (j.family == "anima") p = std::make_unique<Anima>(j, halt); else throw std::runtime_error("only MOSS-Image and Anima can be trained"); if (stop) { say("{\"ev\":\"stopped\",\"at\":0}"); return 0; }
    int step = 0; if (std::ifstream f(j.folder / "state.bin", std::ios::binary); f) { char m[8]; int32_t v[4]; f.read(m, 8); f.read(reinterpret_cast<char*>(v), 16); if (!f || std::memcmp(m, MARK, 8) || v[1] != j.rank || v[2] != int(j.bytes)) throw std::runtime_error("the training in this folder was started with other settings (rank or optimizer); choose another name"); p->slots().load(f); step = v[0]; } else p->slots().begin(j.seed);
    char b[300]; snprintf(b, sizeof b, "{\"ev\":\"ready\",\"at\":%d,\"of\":%d,\"vram_gib\":%.3f,\"numbers\":%zu}", step, j.steps, double(p->vram()) / (1 << 30), p->slots().count()); say(b);
    const auto show = [&] { for (size_t i = 0; i < j.samples.size() && !stop; i++) { auto& s = j.samples[i]; const auto rgb = p->paint(s, j.sample_steps, j.sample_cfg, [&] { return !stop; }); if (rgb.empty()) return; snprintf(b, sizeof b, "sample-%06d-%zu.ppm", step, i); const auto to = j.folder / b; { std::ofstream f(to, std::ios::binary); f << "P6\n" << s.w << " " << s.h << "\n255\n"; f.write(reinterpret_cast<const char*>(rgb.data()), std::streamsize(rgb.size())); } const auto u8 = to.u8string(); say("{\"ev\":\"sample\",\"at\":" + std::to_string(step) + ",\"number\":" + std::to_string(i) + ",\"file\":" + quoted(std::string(u8.begin(), u8.end())) + "}"); } };
    // The error of a step depends on how much noise it began with, far more than on what was learned. This one is always measured at the same places, so it moves only when the LoRA does.
    const auto check = [&] { double sum = 0; const size_t n = std::min<size_t>(4, j.items.size()); const float at[] = {0.3f, 0.5f, 0.7f, 0.9f}; for (size_t i = 0; i < 8; i++) { if (stop) return; sum += p->measure(i % n * j.items.size() / n, at[(i + i / 4) % 4], 1000 + i); } snprintf(b, sizeof b, "{\"ev\":\"check\",\"at\":%d,\"loss\":%.6f}", step, sum / 8); say(b); };
    if (!step && j.check_every) check(); if (!step && j.sample_every) show(); const size_t N = j.items.size(); std::vector<size_t> order(N); size_t turn = size_t(-1); bool kept = true;
    while (step < j.steps && !stop) { const double t0 = now(); double loss = 0; float time = 0;
        // Everything by chance hangs on the seed and the number of the step alone, so a training that was stopped goes on as if it had not been.
        for (int k = 0; k < j.batch; k++) { const size_t at = size_t(step) * j.batch + k; if (at / N != turn) { turn = at / N; for (size_t i = 0; i < N; i++) order[i] = i; std::mt19937_64 r(j.seed * 7919 + turn); for (size_t i = N; i-- > 1;) std::swap(order[i], order[r() % (i + 1)]); } std::mt19937_64 r(j.seed * 1000003 + at); for (int i = 0; i < 8; i++) r(); const float t = time_of(j.noise == "usual" && j.family == "anima" ? "middle" : j.noise, r); const bool silent = std::uniform_real_distribution<float>(0, 1)(r) < j.drop; const uint64_t seed = r(); loss += p->learn(order[at % N], silent, t, seed, 1e4f / j.batch) / j.batch; time += t / j.batch; }
        const double length = p->slots().length(1e-4); if (!std::isfinite(length)) throw std::runtime_error("the gradients left the range of numbers; try a smaller learning rate"); Adam a; a.lr = j.rate * (j.warmup > 0 ? std::min(1.0f, float(step + 1) / j.warmup) : 1.0f); a.decay = j.decay; a.scale = float(1e-4 * std::min(1.0, 1.0 / std::max(length, 1e-12))); a.step = ++step; p->slots().update(a); kept = false;
        snprintf(b, sizeof b, "{\"ev\":\"step\",\"at\":%d,\"of\":%d,\"loss\":%.5f,\"noise\":%.3f,\"gradient\":%.4f,\"seconds\":%.3f}", step, j.steps, loss, time, length, now() - t0); say(b); if (j.check_every && (step % j.check_every == 0 || step == j.steps)) check(); if (int w = pace) std::this_thread::sleep_for(std::chrono::milliseconds(w));
        if (j.save_every && step % j.save_every == 0 && step < j.steps) { snprintf(b, sizeof b, "-%06d.safetensors", step); save(j, *p, step, j.folder / path_of(j.name + b)); keep(j, *p, step); kept = true; } if (j.sample_every && step % j.sample_every == 0) show(); }
    if (!kept) keep(j, *p, step); if (wanted && !kept && step && step < j.steps) { snprintf(b, sizeof b, "-%06d.safetensors", step); save(j, *p, step, j.folder / path_of(j.name + b)); } if (step >= j.steps) { save(j, *p, step, j.folder / path_of(j.name + ".safetensors")); say("{\"ev\":\"done\",\"at\":" + std::to_string(step) + "}"); } else say("{\"ev\":\"stopped\",\"at\":" + std::to_string(step) + "}"); fflush(stdout); std::_Exit(0);
} catch (const std::exception& e) { say("{\"ev\":\"failed\",\"text\":" + quoted(e.what()) + "}"); fflush(stdout); std::_Exit(1); }
