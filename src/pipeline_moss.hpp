// From a prompt to a picture with MOSS-Image: reads the prompt, runs the steps, turns the result into pixels.
#pragma once
#include <atomic>
#include <chrono>
#include "engine_moss_cpu.hpp"
#include "sample_moss.hpp"
#include "text_qwen35.hpp"
#include "token_files.hpp"
#include "vae_flux2.hpp"

namespace b4a::moss {
struct Files { std::string model, encoder, vae, tokenizer, family, second_tokenizer, device = XMX ? "arc" : "xe"; bool later = false; };  // later: load nothing before the first picture asks for it
struct Request { std::string prompt, negative; int width = 1024, height = 1024, steps = 8; float cfg = 1.0f; uint64_t seed = 0; bool er_sde = false; std::vector<std::pair<std::string, float>> loras; std::string model, vae;  // model, vae: other files than the ones loaded, empty for those of the start
    std::string second; float share = 0;  // another image model to blend in, and how much of the result it is, 0 to 1
    // A picture to start from, [height][width][3], how much of the way from noise it goes again (1: all of it), and, one per 16 x 16 pixels, what may change (1) or stays (0). No mask: everything may.
    std::vector<uint8_t> source, mask; float strength = 1.0f;
    // For masks with AnyPaint's LoRA: a small picture of the whole with the marked places filled in, [small_h][small_w][3].
    std::vector<uint8_t> small; int small_w = 0, small_h = 0;
    // Control files, each with the picture it goes by, [height][width][3]. Anima: without a picture of its own it goes by source and the marked places.
    // MOSS-Image: map says what the picture is, 1 a color map, 2 a depth map, both from the same file; until: the share of the way from noise that it guides.
    struct Steer { std::string path; float strength = 1.0f; std::vector<uint8_t> picture; int map = 0; float until = 1.0f; }; std::vector<Steer> steers; std::string depth; bool fine = false;  // depth: Depth Anything 3, which makes a depth map of the source and nothing else
    int up_w = 0, up_h = 0; };  // not 0: nothing is made, SeedVR2 brings source to this size (upscale_seedvr.hpp; model and vae are its files)
constexpr int ROOM = (XMX ? 7936 : 4096) + 512 + 576;  // tokens: a picture of 1984 x 1024 pixels (1024 x 1024 without XMX), a prompt, and a reference of 384 x 384
constexpr int BESIDE = 1088 * 1088;  // pixels the card can decode with all three models in its memory
struct Times { double load = 0, loras = 0, read = 0, encode = 0, steps = 0, decode = 0; };

// What a picture needs, whatever it runs on.
class Pipeline {
public:
    virtual ~Pipeline() = default;
    virtual size_t vram() const = 0;  // bytes of the weights and working memory: on the CPU, of system RAM and without the working memory
    // step(done, of) may return false to stop; the picture is then empty.
    virtual std::vector<uint8_t> make(const Request& r, const std::function<bool(int, int)>& step, Times* times = nullptr) = 0;
    virtual void rest() = 0;  // gives all its memory back until the next picture
    std::vector<float> last;  // the latent picture of the last run
};
struct OnCard { static constexpr int MOST = 0; using Device = sycl::queue; using Reader = TextEncoder; using Image = Engine; using Pixels = Decoder; using Latent = Encoder; using Words = Prompt; static Device open() { return open_unit(); } };
struct OnCpu { static constexpr int MOST = 1024 * 1024;  // at 47 s per step
    using Device = cpu::Threads; using Reader = cpu::TextEncoder; using Image = cpu::Engine; using Pixels = cpu::Decoder; using Latent = cpu::Encoder; using Words = cpu::Engine::Prompt; static Device open() { return Device(); } };

template <class On> class PipelineOn : public Pipeline {
public:
    explicit PipelineOn(const Files& f, int most_tokens, std::function<void(const std::string&)> say) : say_(say ? say : [](const std::string&) {}), first_(f), most_(most_tokens) {
        if (!f.later) use(f.model, f.vae); }
    void rest() override { reader_.reset(); engine_.reset(); decoder_.reset(); set_.clear(); }
    size_t vram() const override { return (reader_ ? reader_->vram() : 0) + (engine_ ? engine_->vram() : 0) + (decoder_ ? decoder_->vram() : 0); }
    std::vector<uint8_t> make(const Request& r, const std::function<bool(int, int)>& step, Times* times) override {
        if (r.width % 64 || r.height % 64 || r.width < 256 || r.height < 256 || r.width > 2048 || r.height > 2048) throw std::runtime_error("the picture's sides must be multiples of 64 from 256 to 2048"); if (r.steps < 1 || r.steps > 200) throw std::runtime_error("steps must be from 1 to 200"); const size_t bytes = size_t(r.width) * r.height * 3; for (auto& c : r.steers) if (c.map < 1 || c.map > 2 || c.picture.size() != bytes || c.path != r.steers[0].path || &c - r.steers.data() > 1 || (&c != &r.steers[0] && c.map == r.steers[0].map) || !(c.until >= 0 && c.until <= 1)) throw std::runtime_error("MOSS-Image takes one color map and one depth map from one control file");
        if (On::MOST && r.width * r.height > On::MOST) throw std::runtime_error("pictures on the CPU can have at most 1024 x 1024 pixels");
        const bool from = !r.source.empty(); if (from && (r.source.size() != size_t(r.width) * r.height * 3 || !(r.strength > 0 && r.strength <= 1))) throw std::runtime_error("the picture to start from does not fit"); if (!r.mask.empty() && (!from || r.mask.size() != size_t(r.width / 16) * (r.height / 16))) throw std::runtime_error("the mask does not fit"); if (r.small.size() != size_t(r.small_w) * r.small_h * 3) throw std::runtime_error("the reference picture does not fit"); const int rh = r.small_h / 16, rw = r.small_w / 16;
        Times t; double at = now(); auto lap = [&](double& to) { const double n = now(); to += n - at; at = n; };
        use(r.model.empty() ? first_.model : r.model, r.vae.empty() ? first_.vae : r.vae, r.second, r.share); lap(t.load);
        auto wanted = r.loras; if (!r.steers.empty()) wanted.push_back({r.steers[0].path, 1.0f});
        if (wanted != set_) { std::vector<std::pair<const Lora*, float>> l; std::map<std::string, std::unique_ptr<Lora>> open; for (auto& [p, s] : wanted) { auto& o = open[p]; if (!o) { o = std::make_unique<Lora>(p); say_(std::to_string(o->used) + " matrices of the LoRA fit" + (o->unknown ? ", " + std::to_string(o->unknown) + " tensors do not: " + o->first_unknown : "")); } l.push_back({o.get(), s}); } set_ = {{"", 0.0f}}; engine_->loras(l); set_ = wanted; } lap(t.loras);
        const int h = r.height / 16, w = r.width / 16; const bool two = r.cfg != 1.0f; auto prompt = [&](const std::string& s) { const auto a = s.find_first_not_of(" \t\r\n"), b = s.find_last_not_of(" \t\r\n"); auto ids = words_->encode("<|im_start|>user\n" + (a == std::string::npos ? "" : s.substr(a, b - a + 1)) + "<|im_end|>\n<|im_start|>assistant\n<think>\n"); if (ids.size() > 4096) ids.resize(4096); const auto rows = reader_->run(ids); return engine_->prompt(rows.data(), int(ids.size()), h, w, rh, rw); };
        const typename On::Words yes = prompt(r.prompt); typename On::Words no; if (two) no = prompt(r.negative); lap(t.read);
        std::vector<float> known, noise, seen; if (from) { typename On::Latent e(q_, r.vae.empty() ? first_.vae : r.vae); known = e.encode(r.source.data(), h, w); if (rh) seen = e.encode(r.small.data(), rh, rw); }
        // The maps stand side by side as 256 more channels of the picture, a missing one is zeros. Once per picture, so they are encoded here and not kept.
        std::vector<float> maps; if (!r.steers.empty()) { typename On::Latent e(q_, r.vae.empty() ? first_.vae : r.vae); const size_t L = size_t(LATENT) * h * w; maps.assign(2 * L, 0.0f); for (auto& c : r.steers) { const auto m = e.encode(c.picture.data(), h, w); for (size_t k = 0; k < L; k++) maps[(c.map - 1) * L + k] = m[k] * c.strength; } } engine_->guide(maps.empty() ? nullptr : maps.data(), h * w); lap(t.encode);
        const float until = r.steers.empty() ? 2.0f : float(shifted(1.0 - r.steers[0].until, 5.0)) - 1e-4f;
        // With a strength below 1 the steps are the last ones of a longer way: the picture is not all noise at the start.
        auto s = simple_times(from ? std::max(r.steps, int(std::lround(r.steps / r.strength))) : r.steps); s.erase(s.begin(), s.end() - r.steps - 1); if (r.er_sde) er_sde_times(s); engine_->times(s); if (rh) { engine_->reference(seen.data(), rh, rw, h, w, s.size() - 1); lap(t.encode); } std::vector<float> x(size_t(LATENT) * h * w), v(x.size()), u(two ? x.size() : 0); Noise(r.seed).fill(x);
        if (from) { noise = x; for (size_t k = 0; k < x.size(); k++) x[k] = noise[k] * s[0] + known[k] * (1 - s[0]); } const size_t P = size_t(h) * w; std::vector<float> held;
        const Model model = [&](const std::vector<float>& now, size_t i, std::vector<float>& end) {
            // What stays is put back before each step with the noise that step expects, so that what changes is made to fit it.
            if (!r.mask.empty()) { held = now; for (size_t k = 0; k < held.size(); k++) if (!r.mask[k % P]) held[k] = noise[k] * s[i] + known[k] * (1 - s[i]); } const auto& in = r.mask.empty() ? now : held; const bool guided = s[i] >= until; engine_->step(in.data(), yes, i, v.data(), guided); if (two) { engine_->step(in.data(), no, i, u.data(), guided); for (size_t k = 0; k < v.size(); k++) v[k] = u[k] + (v[k] - u[k]) * r.cfg; } for (size_t k = 0; k < end.size(); k++) end[k] = in[k] - v[k] * s[i]; if (!r.mask.empty()) for (size_t k = 0; k < end.size(); k++) if (!r.mask[k % P]) end[k] = known[k]; if (!std::isfinite(end[0])) throw std::runtime_error("the image model left the range of numbers"); };
        const Done done = [&](size_t i) { return step(int(i) + 1, r.steps); }; const bool whole = r.er_sde ? er_sde(x, s, r.seed + 1, model, done) : euler(x, s, model, done); lap(t.steps); if (!whole) return {};
        last = x; if (!On::MOST && r.width * r.height > BESIDE) reader_.reset();  // the decoder needs 3 GiB for two megapixels. The next picture loads the reader again
        auto rgb = decoder_->decode(x.data(), h, w); lap(t.decode); if (times) *times = t; return rgb;
    }
private:
    static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
    // Loads what is not loaded yet. The old one leaves first: there is no room for two. If the new one fails, the next picture loads again what it needs.
    void use(std::string model, const std::string& vae, std::string second = "", float share = 0) {
        if (!(share >= 0 && share <= 1)) throw std::runtime_error("the share of the second model must be from 0 to 1"); if (share == 1 && !second.empty()) model = second; if (share == 0 || share == 1 || second == model) second.clear(); if (second.empty()) share = 0;  // all of one model is that model, bit for bit
        if (!reader_) { if (first_.encoder.empty()) throw std::runtime_error("no image model is set up"); say_("loading the prompt reader"); if (!words_) words_ = std::make_unique<Tokenizer>(TokenFiles(first_.tokenizer)); reader_ = std::make_unique<typename On::Reader>(q_, first_.encoder); }
        if (!engine_ || model != model_ || second != second_ || share != share_) { if (!second.empty()) Weights(model, second, share);  // two that do not fit are refused while the old one is still there
            engine_.reset(); set_.clear(); say_(second.empty() ? "loading the image model" : "blending two image models"); engine_ = std::make_unique<typename On::Image>(q_, model, most_, second, share); model_ = model; second_ = second; share_ = share; }
        if (!decoder_ || vae != vae_) { decoder_.reset(); say_("loading the image decoder"); decoder_ = std::make_unique<typename On::Pixels>(q_, vae); vae_ = vae; }
    }
    std::function<void(const std::string&)> say_; std::unique_ptr<Tokenizer> words_; Files first_; int most_; std::string model_, vae_, second_; float share_ = 0; typename On::Device q_ = On::open(); std::unique_ptr<typename On::Reader> reader_; std::unique_ptr<typename On::Image> engine_; std::unique_ptr<typename On::Pixels> decoder_; std::vector<std::pair<std::string, float>> set_;
};
// f.device: "arc" (the graphics card), "xe" (a graphics unit without XMX, only in moss_xe.exe, which has no "arc") or "cpu".
inline std::unique_ptr<Pipeline> open_pipeline(const Files& f, int most_tokens = ROOM, std::function<void(const std::string&)> say = {}) {
    if (f.device == "cpu") return std::make_unique<PipelineOn<OnCpu>>(f, most_tokens, say); if (f.device == (XMX ? "arc" : "xe")) return std::make_unique<PipelineOn<OnCard>>(f, most_tokens, say); throw std::runtime_error(f.device == "xe" ? "for the Iris Xe there is a program of its own, moss_xe.exe" : "the device can be " + std::string(XMX ? "arc" : "xe") + " or cpu, not " + f.device);
}
} // namespace b4a::moss
