// Two MOSS-Image files as one: every matrix, norm and bias is (1 - share) of the first plus share of the second. The engines read their weights through this,
// so a blend is made while they load, matrix by matrix, and neither file is ever whole in memory.
#pragma once
#include <future>
#include <memory>
#include "moss_weights.hpp"

namespace b4a::moss {
// Finds what stands before the names in this file. False: it is no MOSS-Image model with joined int8 matrices.
inline bool moss_names(SafeTensors& f) {
    for (const char* p : {"", "model.diffusion_model.", "diffusion_model."}) { f.prefix = p; if (f.find("shared_block_modulation.weight")) break; }
    return f.find("shared_block_modulation.weight") && f.find("layers.41.proj.qkv.weight") && !f.find("layers.42.proj.qkv.weight");
}
class Weights : public SafeTensors {
public:
    // second: empty for one file alone, which is then read as if this class were not there.
    explicit Weights(const std::string& path, const std::string& second = "", float share = 0) : SafeTensors(path), share_(share) {
        if (second.empty()) return; if (!(share > 0 && share < 1)) throw std::runtime_error("the share of the second model must lie between 0 and 1"); two_ = std::make_unique<SafeTensors>(second); moss_names(*this); moss_names(*two_); compare(*this, *two_, "second"); compare(*two_, *this, "first"); }
    const SafeTensors* second() const { return two_.get(); }
    float share() const { return share_; }
    std::vector<float> floats(const std::string& name) const {
        auto a = SafeTensors::floats(name); if (!two_) return a; const auto b = two_->floats(name); if (a.size() != b.size()) throw std::runtime_error(name + " has another size in the second model");
        for (size_t i = 0; i < a.size(); i++) a[i] = a[i] * (1 - share_) + b[i] * share_; return a; }
private:
    static std::string shape(const SafeTensor& t) { std::string s; for (auto d : t.dims) s += (s.empty() ? "" : " x ") + std::to_string(d); return s + " " + t.type; }
    // What the engine reads of a must be in b, with the same shape. fp16, bf16 and fp32 go together, int8 only with int8.
    static void compare(const SafeTensors& a, const SafeTensors& b, const char* other) {
        const auto ends = [](const std::string& s, const char* e) { const size_t n = std::strlen(e); return s.size() >= n && s.compare(s.size() - n, n, e) == 0; };
        for (auto& [key, t] : a.tensors) { if (key.compare(0, a.prefix.size(), a.prefix)) continue; const std::string n = key.substr(a.prefix.size()); bool ours = false; for (const char* p : {"layers.", "text_embedder.", "video_embedder.", "final_linear_video.", "final_norm_video.", "time_embedding.", "shared_block_modulation.", "video_head_modulation."}) ours |= n.rfind(p, 0) == 0;
            if (!ours || !(ends(n, ".weight") || ends(n, ".bias"))) continue; const auto* o = b.find(n); if (!o) throw std::runtime_error("these two models cannot be blended: the " + std::string(other) + " one has no " + n);
            if (o->dims != t.dims || (o->type == "I8") != (t.type == "I8")) throw std::runtime_error("these two models cannot be blended: " + n + " is " + shape(t) + " in one and " + shape(*o) + " in the other"); } }
    std::unique_ptr<SafeTensors> two_; float share_ = 0;
};
// The files' int8 rows are rotated in groups of 256, all in the same way, so the sum of two rotated rows is the rotated sum. Each row then gets a scale of its own
// again. The numbers themselves are never averaged: the two files' scales differ.
inline Packed load_matrix(const Weights& f, const std::string& name, size_t N, size_t K, bool pairs = false) {
    if (!f.second()) return load_matrix(static_cast<const SafeTensors&>(f), name, N, K, pairs);
    auto other = std::async(std::launch::async, [&] { return read_matrix(*f.second(), name, N, K); }); auto a = read_matrix(f, name, N, K); const auto b = other.get(); const float share = f.share();
    spread(N / 8, [&](size_t g) { std::vector<float> v(K); for (size_t r = g * 8; r < g * 8 + 8; r++) { int8_t* x = &a.w[r * K]; const int8_t* y = &b.w[r * K]; const float p = a.scale[r] * (1 - share), q = b.scale[r] * share; float top = 0;
        for (size_t k = 0; k < K; k++) { v[k] = float(x[k]) * p + float(y[k]) * q; top = std::max(top, std::fabs(v[k])); }
        const float to = top > 0 ? 127.0f / top : 0.0f; for (size_t k = 0; k < K; k++) { const float z = v[k] * to; x[k] = int8_t(int(z + (z < 0 ? -0.5f : 0.5f))); } if (top > 0) a.scale[r] = top / 127.0f; } });
    return pack(a.w.data(), a.scale.data(), N, K, pairs);
}
} // namespace b4a::moss
