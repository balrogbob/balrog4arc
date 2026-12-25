// From a prompt to a picture with MOSS-Image: reads the prompt, runs the steps, turns the result into pixels.
#pragma once
#include <atomic>
#include <chrono>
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
struct Files { std::string model, encoder, vae, tokenizer; };
struct Request { std::string prompt, negative; int width = 1024, height = 1024, steps = 8; float cfg = 1.0f; uint64_t seed = 0; bool er_sde = false; std::vector<std::pair<std::string, float>> loras; };
struct Times { double loras = 0, read = 0, steps = 0, decode = 0; };

class Pipeline {
public:
    explicit Pipeline(const Files& f, int most_tokens = 4096 + 512, std::function<void(const std::string&)> say = {}) : say_(say ? say : [](const std::string&) {}), words_(TokenFiles(f.tokenizer)) {
        say_("loading the prompt reader"); reader_ = std::make_unique<TextEncoder>(q_, f.encoder); say_("loading the image model"); engine_ = std::make_unique<Engine>(q_, f.model, most_tokens); say_("loading the image decoder"); decoder_ = std::make_unique<Decoder>(q_, f.vae); }
    size_t vram() const { return reader_->vram() + engine_->vram() + decoder_->vram(); }
    // step(done, of) may return false to stop; the picture is then empty.
    std::vector<uint8_t> make(const Request& r, const std::function<bool(int, int)>& step, Times* times = nullptr) {
        if (r.width % 64 || r.height % 64 || r.width < 256 || r.height < 256 || r.width > 2048 || r.height > 2048) throw std::runtime_error("the picture's sides must be multiples of 64 from 256 to 2048"); if (r.steps < 1 || r.steps > 200) throw std::runtime_error("steps must be from 1 to 200");
        Times t; double at = now(); auto lap = [&](double& to) { const double n = now(); to += n - at; at = n; };
        if (r.loras != set_) { std::vector<std::pair<const Lora*, float>> l; std::map<std::string, std::unique_ptr<Lora>> open; for (auto& [p, s] : r.loras) { auto& o = open[p]; if (!o) { o = std::make_unique<Lora>(p); say_(std::to_string(o->used) + " matrices of the LoRA fit" + (o->unknown ? ", " + std::to_string(o->unknown) + " tensors do not: " + o->first_unknown : "")); } l.push_back({o.get(), s}); } set_ = {{"", 0.0f}}; engine_->loras(l); set_ = r.loras; } lap(t.loras);
        const int h = r.height / 16, w = r.width / 16; const bool two = r.cfg != 1.0f; auto prompt = [&](const std::string& s) { const auto a = s.find_first_not_of(" \t\r\n"), b = s.find_last_not_of(" \t\r\n"); auto ids = words_.encode("<|im_start|>user\n" + (a == std::string::npos ? "" : s.substr(a, b - a + 1)) + "<|im_end|>\n<|im_start|>assistant\n<think>\n"); if (ids.size() > 4096) ids.resize(4096); const auto rows = reader_->run(ids); return engine_->prompt(rows.data(), int(ids.size()), h, w); };
        const Prompt yes = prompt(r.prompt); Prompt no; if (two) no = prompt(r.negative); lap(t.read);
        auto s = simple_times(r.steps); if (r.er_sde) er_sde_times(s); engine_->times({s.begin(), s.end() - 1}); std::vector<float> x(size_t(LATENT) * h * w), v(x.size()), u(two ? x.size() : 0); Noise(r.seed).fill(x);
        const Model model = [&](const std::vector<float>& in, size_t i, std::vector<float>& end) { engine_->step(in.data(), yes, i, v.data()); if (two) { engine_->step(in.data(), no, i, u.data()); for (size_t k = 0; k < v.size(); k++) v[k] = u[k] + (v[k] - u[k]) * r.cfg; } for (size_t k = 0; k < end.size(); k++) end[k] = in[k] - v[k] * s[i]; if (!std::isfinite(end[0])) throw std::runtime_error("the image model left the range of numbers"); };
        const Done done = [&](size_t i) { return step(int(i) + 1, r.steps); }; const bool whole = r.er_sde ? er_sde(x, s, r.seed + 1, model, done) : euler(x, s, model, done); lap(t.steps); if (!whole) return {};
        last = x; auto rgb = decoder_->decode(x.data(), h, w); lap(t.decode); if (times) *times = t; return rgb;
    }
    std::vector<float> last;  // the latent picture of the last run
private:
    static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
    std::function<void(const std::string&)> say_; Tokenizer words_; sycl::queue q_{sycl::gpu_selector_v, sycl::property::queue::in_order()}; std::unique_ptr<TextEncoder> reader_; std::unique_ptr<Engine> engine_; std::unique_ptr<Decoder> decoder_; std::vector<std::pair<std::string, float>> set_;
};
} // namespace b4a::moss
