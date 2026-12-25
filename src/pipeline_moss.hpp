// From a prompt to a picture with MOSS-Image: reads the prompt, runs the steps, turns the result into pixels.
#pragma once
#include <atomic>
#include <chrono>
#include "engine_moss_cpu.hpp"
#include "sample_moss.hpp"
#include "text_qwen35.hpp"
#include "tokenizer.hpp"
#include "vae_flux2.hpp"

namespace b4a::moss {
// What Tokenizer asks for, from a folder with vocab.json, merges.txt and tokenizer_config.json, as Hugging Face stores it.
struct TokenFiles {
    std::map<std::string, std::string> strs{{"tokenizer.ggml.pre", "qwen35"}}, made; std::map<std::string, std::vector<std::string>> str_arrays; std::map<std::string, std::vector<int64_t>> int_arrays; std::map<std::string, int64_t> ints;
    explicit TokenFiles(const std::string& dir) {
        auto text = [&](const char* n) { std::ifstream f(std::filesystem::path(reinterpret_cast<const char8_t*>((dir + "/" + n).c_str())), std::ios::binary); if (!f) throw std::runtime_error("cannot read " + dir + "/" + n); return std::string(std::istreambuf_iterator<char>(f), {}); }; auto json = [&](const char* n) { const auto s = text(n); return Json::parse(s.data(), s.data() + s.size()); };
        auto& t = str_arrays["tokenizer.ggml.tokens"]; auto& k = int_arrays["tokenizer.ggml.token_type"]; auto put = [&](size_t id, const std::string& s, int kind) { if (id > 1 << 22) throw std::runtime_error("implausible vocabulary"); if (t.size() <= id) { t.resize(id + 1); k.resize(id + 1, 5); } t[id] = s; k[id] = kind; };
        for (auto& [s, id] : json("vocab.json").o) put(size_t(id.i), s, 1);
        const Json conf = json("tokenizer_config.json"); for (auto& [id, v] : conf.at("added_tokens_decoder").o) put(size_t(std::stoul(id)), v.at("content").s, v.at("special").i ? 3 : 4);
        auto& m = str_arrays["tokenizer.ggml.merges"]; std::istringstream in(text("merges.txt")); for (std::string l; std::getline(in, l);) { if (!l.empty() && l.back() == '\r') l.pop_back(); if (!l.empty() && l.rfind("#version", 0) != 0) m.push_back(l); }
    }
};
struct Files { std::string model, encoder, vae, tokenizer, device = XMX ? "arc" : "xe"; };
struct Request { std::string prompt, negative; int width = 1024, height = 1024, steps = 8; float cfg = 1.0f; uint64_t seed = 0; bool er_sde = false; std::vector<std::pair<std::string, float>> loras; std::string model, vae; };  // model, vae: other files than the ones loaded, empty for those of the start
struct Times { double load = 0, loras = 0, read = 0, steps = 0, decode = 0; };

// What a picture needs, whatever it runs on.
class Pipeline {
public:
    virtual ~Pipeline() = default;
    virtual size_t vram() const = 0;  // bytes of the weights and working memory: on the CPU, of system RAM and without the working memory
    // step(done, of) may return false to stop; the picture is then empty.
    virtual std::vector<uint8_t> make(const Request& r, const std::function<bool(int, int)>& step, Times* times = nullptr) = 0;
    std::vector<float> last;  // the latent picture of the last run
};
struct OnCard { static constexpr int MOST = 0; using Device = sycl::queue; using Reader = TextEncoder; using Image = Engine; using Pixels = Decoder; using Words = Prompt; static Device open() { return open_unit(); } };
struct OnCpu { static constexpr int MOST = 1024 * 1024;  // at 47 s per step
    using Device = cpu::Threads; using Reader = cpu::TextEncoder; using Image = cpu::Engine; using Pixels = cpu::Decoder; using Words = cpu::Engine::Prompt; static Device open() { return Device(); } };

template <class On> class PipelineOn : public Pipeline {
public:
    explicit PipelineOn(const Files& f, int most_tokens, std::function<void(const std::string&)> say) : say_(say ? say : [](const std::string&) {}), words_(TokenFiles(f.tokenizer)), first_(f), most_(most_tokens) {
        say_("loading the prompt reader"); reader_ = std::make_unique<typename On::Reader>(q_, f.encoder); use(f.model, f.vae); }
    size_t vram() const override { return reader_->vram() + (engine_ ? engine_->vram() : 0) + (decoder_ ? decoder_->vram() : 0); }
    std::vector<uint8_t> make(const Request& r, const std::function<bool(int, int)>& step, Times* times) override {
        if (r.width % 64 || r.height % 64 || r.width < 256 || r.height < 256 || r.width > 2048 || r.height > 2048) throw std::runtime_error("the picture's sides must be multiples of 64 from 256 to 2048"); if (r.steps < 1 || r.steps > 200) throw std::runtime_error("steps must be from 1 to 200");
        if (On::MOST && r.width * r.height > On::MOST) throw std::runtime_error("pictures on the CPU can have at most 1024 x 1024 pixels");
        Times t; double at = now(); auto lap = [&](double& to) { const double n = now(); to += n - at; at = n; };
        use(r.model.empty() ? first_.model : r.model, r.vae.empty() ? first_.vae : r.vae); lap(t.load);
        if (r.loras != set_) { std::vector<std::pair<const Lora*, float>> l; std::map<std::string, std::unique_ptr<Lora>> open; for (auto& [p, s] : r.loras) { auto& o = open[p]; if (!o) { o = std::make_unique<Lora>(p); say_(std::to_string(o->used) + " matrices of the LoRA fit" + (o->unknown ? ", " + std::to_string(o->unknown) + " tensors do not: " + o->first_unknown : "")); } l.push_back({o.get(), s}); } set_ = {{"", 0.0f}}; engine_->loras(l); set_ = r.loras; } lap(t.loras);
        const int h = r.height / 16, w = r.width / 16; const bool two = r.cfg != 1.0f; auto prompt = [&](const std::string& s) { const auto a = s.find_first_not_of(" \t\r\n"), b = s.find_last_not_of(" \t\r\n"); auto ids = words_.encode("<|im_start|>user\n" + (a == std::string::npos ? "" : s.substr(a, b - a + 1)) + "<|im_end|>\n<|im_start|>assistant\n<think>\n"); if (ids.size() > 4096) ids.resize(4096); const auto rows = reader_->run(ids); return engine_->prompt(rows.data(), int(ids.size()), h, w); };
        const typename On::Words yes = prompt(r.prompt); typename On::Words no; if (two) no = prompt(r.negative); lap(t.read);
        auto s = simple_times(r.steps); if (r.er_sde) er_sde_times(s); engine_->times({s.begin(), s.end() - 1}); std::vector<float> x(size_t(LATENT) * h * w), v(x.size()), u(two ? x.size() : 0); Noise(r.seed).fill(x);
        const Model model = [&](const std::vector<float>& in, size_t i, std::vector<float>& end) { engine_->step(in.data(), yes, i, v.data()); if (two) { engine_->step(in.data(), no, i, u.data()); for (size_t k = 0; k < v.size(); k++) v[k] = u[k] + (v[k] - u[k]) * r.cfg; } for (size_t k = 0; k < end.size(); k++) end[k] = in[k] - v[k] * s[i]; if (!std::isfinite(end[0])) throw std::runtime_error("the image model left the range of numbers"); };
        const Done done = [&](size_t i) { return step(int(i) + 1, r.steps); }; const bool whole = r.er_sde ? er_sde(x, s, r.seed + 1, model, done) : euler(x, s, model, done); lap(t.steps); if (!whole) return {};
        last = x; auto rgb = decoder_->decode(x.data(), h, w); lap(t.decode); if (times) *times = t; return rgb;
    }
private:
    static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
    // Loads what is not loaded yet. The old one leaves first: there is no room for two. If the new one fails, the next picture loads again what it needs.
    void use(const std::string& model, const std::string& vae) {
        if (!engine_ || model != model_) { engine_.reset(); set_.clear(); say_("loading the image model"); engine_ = std::make_unique<typename On::Image>(q_, model, most_); model_ = model; }
        if (!decoder_ || vae != vae_) { decoder_.reset(); say_("loading the image decoder"); decoder_ = std::make_unique<typename On::Pixels>(q_, vae); vae_ = vae; }
    }
    std::function<void(const std::string&)> say_; Tokenizer words_; Files first_; int most_; std::string model_, vae_; typename On::Device q_ = On::open(); std::unique_ptr<typename On::Reader> reader_; std::unique_ptr<typename On::Image> engine_; std::unique_ptr<typename On::Pixels> decoder_; std::vector<std::pair<std::string, float>> set_;
};
// f.device: "arc" (the graphics card), "xe" (a graphics unit without XMX, only in moss_xe.exe, which has no "arc") or "cpu".
inline std::unique_ptr<Pipeline> open_pipeline(const Files& f, int most_tokens = 4096 + 512, std::function<void(const std::string&)> say = {}) {
    if (f.device == "cpu") return std::make_unique<PipelineOn<OnCpu>>(f, most_tokens, say); if (f.device == (XMX ? "arc" : "xe")) return std::make_unique<PipelineOn<OnCard>>(f, most_tokens, say); throw std::runtime_error(f.device == "xe" ? "for the Iris Xe there is a program of its own, moss_xe.exe" : "the device can be " + std::string(XMX ? "arc" : "xe") + " or cpu, not " + f.device);
}
} // namespace b4a::moss
