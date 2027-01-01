// From a prompt to a picture with Anima: Qwen3-0.6B reads the prompt, the text adapter makes the model's rows of it, the steps run, Qwen-Image's VAE turns the result into pixels.
#pragma once
#include "engine_anima.hpp"
#include "pipeline_moss.hpp"
#include "tokens_t5.hpp"
#include "vae_qwen_image.hpp"

namespace b4a::anima {
constexpr double SHIFT = 3.0;  // how the steps' times are bent towards the noise
constexpr int PIXELS = 2048 * 2048, READ = 1024;  // the largest picture; the most tokens a prompt may have

class Pipeline : public moss::Pipeline {
public:
    Pipeline(const Files& f, std::function<void(const std::string&)> say) : say_(say ? say : [](const std::string&) {}), first_(f), wide_(f.family != "anima-int8") { if (!f.later) use(f.model, f.vae, {}, READ * 4); }
    size_t vram() const override { return (reader_ ? reader_->vram() : 0) + (engine_ ? engine_->vram() : 0) + (decoder_ ? decoder_->vram() : 0) + (encoder_ ? encoder_->vram() : 0) + steering(); }
    void rest() override { controls_.clear(); reader_.reset(); engine_.reset(); adapter_.reset(); decoder_.reset(); encoder_.reset(); }
    std::vector<uint8_t> make(const Request& r, const std::function<bool(int, int)>& step, Times* times) override {
        if (r.width % 64 || r.height % 64 || r.width < 256 || r.height < 256 || r.width > 2048 || r.height > 2048 || r.width * r.height > PIXELS) throw std::runtime_error("the picture's sides must be multiples of 64 from 256 to 2048"); if (r.steps < 1 || r.steps > 200) throw std::runtime_error("steps must be from 1 to 200");
        const size_t bytes = size_t(r.width) * r.height * 3, blocks = bytes / 768; const bool from = !r.source.empty(); if (from && (r.source.size() != bytes || !(r.strength > 0 && r.strength <= 1))) throw std::runtime_error("the picture to start from does not fit"); if (!r.mask.empty() && (!from || r.mask.size() != blocks)) throw std::runtime_error("the mask does not fit");
        for (auto& c : r.steers) if (c.picture.empty() ? r.mask.empty() : c.picture.size() != bytes) throw std::runtime_error("the control picture does not fit"); if (!r.second.empty() && r.share > 0) throw std::runtime_error("two Anima models cannot be blended yet");
        Times t; double at = now(); auto lap = [&](double& to) { const double n = now(); to += n - at; at = n; }; const int h = r.height / 16, w = r.width / 16; const bool two = r.cfg != 1.0f;
        use(r.model.empty() ? first_.model : r.model, r.vae.empty() ? first_.vae : r.vae, r.loras, h * w); std::vector<std::string> wanted; for (auto& c : r.steers) wanted.push_back(c.path); steer(wanted); lap(t.load);
        const auto prompt = [&](const std::string& s) { const auto rows = adapter_->run(read(s), t5_->encode(s)); return engine_->prompt(rows); }; const Prompt yes = prompt(r.prompt); Prompt no; if (two) no = prompt(r.negative); lap(t.read);
        engine_->size(h, w); std::vector<float> known, noise; if (from) { if (!encoder_) encoder_ = std::make_unique<Encoder>(q_, vae_); known = encoder_->encode(r.source.data(), h * 2, w * 2); }
        Controls controls; for (auto& c : r.steers) { auto& control = *controls_.at(c.path); if (c.picture.empty() && !control.marks()) throw std::runtime_error("this control file needs a picture to go by"); if (!c.picture.empty() && control.marks()) throw std::runtime_error("this control file is for marked places in the picture to start from"); control.look(c.picture.empty() ? r.source.data() : c.picture.data(), c.picture.empty() ? r.mask.data() : nullptr, h, w, engine_->tokens()); controls.push_back({&control, c.strength}); } lap(t.encode);
        // With a strength below 1 the steps are the last ones of a longer way: the picture is not all noise at the start.
        auto s = simple_times(from ? std::max(r.steps, int(std::lround(r.steps / r.strength))) : r.steps, SHIFT); s.erase(s.begin(), s.end() - r.steps - 1); if (r.er_sde) er_sde_times(s, SHIFT); engine_->times(s); std::vector<float> x(size_t(Z) * h * w * 4), v(x.size()), u, held; if (two) u.resize(x.size()); Noise(r.seed).fill(x);
        if (from) { noise = x; for (size_t k = 0; k < x.size(); k++) x[k] = noise[k] * s[0] + known[k] * (1 - s[0]); } const size_t W = size_t(w) * 2, P = W * h * 2; const auto stays = [&](size_t k) { const size_t at = k % P; return !r.mask[at / W / 2 * w + at % W / 2]; };
        const Model model = [&](const std::vector<float>& now, size_t i, std::vector<float>& end) {
            // What stays is put back before each step with the noise that step expects, so that what changes is made to fit it.
            if (!r.mask.empty()) { held = now; for (size_t k = 0; k < held.size(); k++) if (stays(k)) held[k] = noise[k] * s[i] + known[k] * (1 - s[i]); } const auto& in = r.mask.empty() ? now : held;
            engine_->step(in.data(), yes, i, v.data(), controls); if (two) { engine_->step(in.data(), no, i, u.data(), controls); for (size_t k = 0; k < v.size(); k++) v[k] = u[k] + r.cfg * (v[k] - u[k]); } for (size_t k = 0; k < v.size(); k++) end[k] = in[k] - s[i] * v[k]; if (!r.mask.empty()) for (size_t k = 0; k < end.size(); k++) if (stays(k)) end[k] = known[k]; };
        const Done done = [&](size_t i) { return step(int(i) + 1, r.steps); }; const bool whole = r.er_sde ? er_sde(x, s, r.seed + 1, model, done) : euler(x, s, model, done); lap(t.steps); if (!whole) return {};
        last = x; auto rgb = decoder_->decode(x.data(), h * 2, w * 2); lap(t.decode); if (times) *times = t; return rgb;
    }
private:
    static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
    std::vector<float> read(const std::string& s) { auto ids = words_->encode(s); if (ids.empty()) ids = {151643}; if (ids.size() > READ) throw std::runtime_error("the prompt has " + std::to_string(ids.size()) + " tokens; Anima reads at most " + std::to_string(READ)); ace::Room room(q_, int(ids.size())); return reader_->run(room, ids); }
    size_t steering() const { size_t n = 0; for (auto& [p, c] : controls_) n += c->vram(); return n; }
    // The control files a picture needs. They stay for the next one; they hold products with the image model's matrices, so they leave with it.
    void steer(const std::vector<std::string>& paths) { for (auto it = controls_.begin(); it != controls_.end();) it = std::find(paths.begin(), paths.end(), it->first) == paths.end() ? controls_.erase(it) : std::next(it); for (auto& p : paths) if (!controls_.count(p)) { say_("loading a control file"); controls_[p] = std::make_unique<Control>(q_, p, engine_->file()); } }
    void use(const std::string& model, const std::string& vae, const std::vector<std::pair<std::string, float>>& loras, int tokens) {
        if (first_.encoder.empty() || model.empty() || vae.empty()) throw std::runtime_error("no image model is set up"); if (!words_) words_ = std::make_unique<Tokenizer>(TokenFiles(first_.tokenizer)); if (!t5_) t5_ = std::make_unique<T5Tokens>(first_.second_tokenizer);
        if (!reader_) { say_("loading the prompt reader"); reader_ = std::make_unique<ace::Reader>(q_, first_.encoder); }
        if (!engine_ || model != model_ || loras != set_ || tokens > engine_->most()) { std::vector<std::unique_ptr<Lora>> open; std::vector<std::pair<const Lora*, float>> l; for (auto& [p, s] : loras) { open.push_back(std::make_unique<Lora>(p, Engine::names(), "Anima")); auto& o = *open.back(); say_(std::to_string(o.used) + " matrices of the LoRA fit" + (o.unknown ? ", " + std::to_string(o.unknown) + " other tensors do not (" + o.first_unknown + ")" : "")); if (s != 0) l.push_back({&o, s}); }
            controls_.clear(); engine_.reset(); adapter_.reset(); loras_.clear(); say_("loading the image model"); auto e = std::make_unique<Engine>(q_, model, std::max(tokens, READ * 4), wide_, l); adapter_ = std::make_unique<Adapter>(e->file()); engine_ = std::move(e); loras_ = std::move(open); model_ = model; set_ = loras; }
        if (!decoder_ || vae != vae_) { decoder_.reset(); encoder_.reset(); say_("loading the image decoder"); decoder_ = std::make_unique<Decoder>(q_, vae); vae_ = vae; }
    }
    std::function<void(const std::string&)> say_; Files first_; const bool wide_; sycl::queue q_ = open_unit(); std::unique_ptr<Tokenizer> words_; std::unique_ptr<T5Tokens> t5_; std::unique_ptr<ace::Reader> reader_; std::unique_ptr<Engine> engine_; std::unique_ptr<Adapter> adapter_; std::unique_ptr<Decoder> decoder_; std::unique_ptr<Encoder> encoder_; std::vector<std::unique_ptr<Lora>> loras_;  // the engine's file still adds them to what control files read
    std::map<std::string, std::unique_ptr<Control>> controls_;
    std::string model_, vae_; std::vector<std::pair<std::string, float>> set_;
};
} // namespace b4a::anima
