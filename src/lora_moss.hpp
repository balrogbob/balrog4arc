// LoRA files for MOSS-Image, or for the model whose matrices are named. Trainers name the same matrices in several ways: "diffusion_model.", "transformer." or nothing in front, lora_A/lora_B or
// lora_down/lora_up, or kohya's lora_unet_ names with every dot an underscore. All of them are read. What cannot be used is refused or counted, never skipped in silence.
#pragma once
#include <algorithm>
#include "safetensors.hpp"

namespace b4a::moss {
class Lora {
public:
    struct Pair { std::string down, up; int rank = 0; float scale = 1.0f; };
    int used = 0, unknown = 0; std::string first_unknown;
    explicit Lora(const std::string& path, const std::vector<std::string>& of = names(), const char* model = "MOSS-Image") : f_(path) {
        std::map<std::string, std::string> by_line; std::map<std::string, bool> known; for (auto& n : of) { known[n] = true; }
        for (auto& n : of) { std::string u = n; std::replace(u.begin(), u.end(), '.', '_'); by_line[u] = n; }
        for (auto& [key, t] : f_.tensors) {
            size_t cut = std::string::npos; bool down = false; std::string kind; for (auto& [s, d] : {std::pair<const char*, bool>{".lora_A.", true}, {".lora_down.", true}, {".lora_B.", false}, {".lora_up.", false}}) if ((cut = key.rfind(s)) != std::string::npos) { down = d; kind = "matrix"; break; }
            if (cut == std::string::npos) for (const char* s : {".alpha", ".dora_scale"}) { const size_t n = std::strlen(s); if (key.size() > n && key.compare(key.size() - n, n, s) == 0) { cut = key.size() - n; kind = s; } }
            std::string name = cut == std::string::npos ? key : key.substr(0, cut); for (const char* p : {"base_model.model.", "diffusion_model.", "transformer.", "model."}) if (name.rfind(p, 0) == 0) name = name.substr(std::strlen(p));
            if (name.rfind("lora_unet_", 0) == 0) { auto it = by_line.find(name.substr(10)); name = it == by_line.end() ? "" : it->second; }
            if (known.count("video_embedder") && t.dims.size() == (name == "video_embedder.weight" ? 2 : 1) && ((name == "video_embedder.weight" && t.dims[1] == 384) || name == "video_embedder.bias")) { (t.dims.size() == 2 ? wide_ : wide_bias_) = key; continue; }
            if (kind.empty() || !known.count(name)) { unknown++; if (first_unknown.empty()) first_unknown = key; continue; }
            if (kind == ".dora_scale") throw std::runtime_error("this LoRA is a DoRA, which is not supported yet");
            auto& p = pairs_[name]; if (kind == ".alpha") { p.scale = f_.floats(key).at(0); alpha_[name] = true; continue; } if (t.dims.size() != 2) throw std::runtime_error("the LoRA's " + key + " is not a matrix"); if (down) { p.down = key; p.rank = int(t.dims[0]); } else p.up = key; }
        for (auto it = pairs_.begin(); it != pairs_.end();) { auto& p = it->second; if (p.down.empty() || p.up.empty() || p.rank < 1 || f_.at(p.up).dims[1] != uint64_t(p.rank)) throw std::runtime_error("the LoRA's " + it->first + " is incomplete"); if (alpha_.count(it->first)) p.scale /= float(p.rank); used++; ++it; }
        if (!used) throw std::runtime_error("this file is not a LoRA for " + std::string(model) + ": none of its " + std::to_string(f_.tensors.size()) + " tensors fits" + (first_unknown.empty() ? "" : ", the first is " + first_unknown));
    }
    const Pair* find(const std::string& name) const { auto it = pairs_.find(name); return it == pairs_.end() ? nullptr : &it->second; }
    // A control file for color and depth brings a whole way in of its own, [3072][384]: the picture's 128 channels, then those of the color map, then of the depth map.
    bool wide() const { return !wide_.empty() && !wide_bias_.empty(); }
    std::vector<float> way_in() const { return f_.floats(wide_); }
    std::vector<float> way_in_bias() const { return f_.floats(wide_bias_); }
    std::vector<float> down(const Pair& p) const { return f_.floats(p.down); }
    std::vector<float> up(const Pair& p) const { return f_.floats(p.up); }
    void add(const Pair& p, float strength, float* w, int N, int K) const { auto a = down(p), b = up(p); if (a.size() != size_t(p.rank) * K || b.size() != size_t(N) * p.rank) throw std::runtime_error("the LoRA's " + p.down + " has an unexpected size");
        for (int n = 0; n < N; n++) for (int r = 0; r < p.rank; r++) { const float f = b[size_t(n) * p.rank + r] * strength * p.scale; const float* x = &a[size_t(r) * K]; float* y = w + size_t(n) * K; for (int k = 0; k < K; k++) y[k] += f * x[k]; } }
private:
    static std::vector<std::string> names() { std::vector<std::string> o{"text_embedder.proj", "video_embedder", "final_linear_video", "time_embedding.0", "time_embedding.2", "shared_block_modulation", "video_head_modulation"};
        for (int i = 0; i < 2; i++) for (const char* n : {"qkv", "proj", "ffn_up", "ffn_gate", "ffn_down"}) o.push_back("text_embedder.blocks." + std::to_string(i) + "." + n);
        for (int i = 0; i < 42; i++) for (const char* n : {"qkv", "q", "k", "v", "o", "ffn_up_gate", "ffn_down"}) o.push_back("layers." + std::to_string(i) + ".proj." + n); return o; }
    SafeTensors f_; std::string wide_, wide_bias_; std::map<std::string, Pair> pairs_; std::map<std::string, bool> alpha_;
};
// Does a control file's way in, [3072][384], belong to this image model? Some models were saved with theirs on another scale: the picture would fall apart.
inline void fits(const std::vector<float>& all, const std::vector<float>& usual, size_t bias) {
    if (all.size() != 3 * usual.size() || bias != 3072) throw std::runtime_error("the control file has an unexpected size");
    double a = 0, b = 0; for (size_t n = 0; n < 3072; n++) for (size_t k = 0; k < 128; k++) { const double x = all[n * 384 + k], y = usual[n * 128 + k]; a += (x - y) * (x - y); b += y * y; }
    if (!(a < b * 0.25)) throw std::runtime_error("the control file for color and depth does not fit this image model: its first layer differs too much. Choose another image model, such as MOSS-Image SFT or Base");
}
} // namespace b4a::moss
