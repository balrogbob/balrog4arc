// The Loop adapter of Qwen4-35B-A3B (Qwen4-35B-A3B-Loop.safetensors, format strata_dual_coda_loop_v1). The math follows Strata's
// q4lite/q4_loop (see third_party/NOTICE.txt):
//   pass 0 runs layers 0 .. c1 - 1 as they are. The anchor is the streams entering layer c0, m the streams after layer c1 - 1.
//   Each extra pass p = 1 .. T - 1 starts again from the anchor, and before each core layer l:
//       h += sigmoid(gate_l) * up_l(silu(down_l(rms(m - h) * (1 + norm_l))))     (one norm over all four streams, eps 1e-6)
//   then runs layer l with its own caches and the LoRAs core_lora.pass_p.l; m is h after the pass.
//   A LoRA adds 0.25 * B(A x) to a sub-layer's output, x being that sub-layer's mixed and normalized input: "attn" on the token mixer,
//   "mlp" on the experts and shared expert together. The coda layers (c1 ..) carry coda_lora.<universal|compact>.l, scaled by
//   cd_omega from the first </think> on.
#pragma once
#include <sycl/sycl.hpp>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace q4loop {
constexpr int MAX_RANK = 128, TOK = 8, THINK_END = 248069;

// ns[t, k] = (m - x) * rsqrt(mean_k (m - x)^2 + eps) * w1[k] over rows of K.
inline void dual_norm(sycl::queue& q, int n, const float* x, const float* m, const float* w1, float* ns, int K, float eps) {
    constexpr int G = 512;
    q.parallel_for(sycl::nd_range<1>(size_t(n) * G, G), [=](sycl::nd_item<1> it) {
        const size_t t = it.get_group_linear_id(); const int i = int(it.get_local_linear_id()); const float *xr = x + t * K, *mr = m + t * K; float s = 0;
        for (int k = i; k < K; k += G) { const float d = mr[k] - xr[k]; s += d * d; }
        const float inv = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>()) / float(K) + eps);
        for (int k = i; k < K; k += G) ns[t * K + k] = (mr[k] - xr[k]) * inv * w1[k];
    });
}
// tmp[t, r] = act(sum_k in[t, k] * A[r, k]), times cd where flag[t] is set. One work-group per rank row and TOK tokens.
inline void low_a(sycl::queue& q, int n, const float* in, int ld, const float* A, int rank, int K, float* tmp, bool silu, const float* flag, float cd) {
    constexpr int G = 256; const int groups = (n + TOK - 1) / TOK;
    q.parallel_for(sycl::nd_range<2>({size_t(groups), size_t(rank) * G}, {1, G}), [=](sycl::nd_item<2> it) {
        const int g = int(it.get_group(0)), r = int(it.get_group(1)), i = int(it.get_local_id(1)), t0 = g * TOK, tn = std::min(TOK, n - t0); const float* ar = A + size_t(r) * K; float acc[TOK] = {};
        for (int k = i; k < K; k += G) { const float a = ar[k]; for (int t = 0; t < TOK; t++) if (t < tn) acc[t] += a * in[size_t(t0 + t) * ld + k]; }
        for (int t = 0; t < TOK; t++) { if (t >= tn) break; const float v = sycl::reduce_over_group(it.get_group(), acc[t], sycl::plus<float>());  // tn is the same for the whole group
            if (i == 0) { float y = silu ? v / (1.0f + sycl::exp(-v)) : v; if (flag && flag[t0 + t] > 0.5f) y *= cd; tmp[size_t(t0 + t) * rank + r] = y; } }
    });
}
// out[t, j] += gate[j] * sum_r tmp[t, r] * B[j, r] (gate 1 if none). One sub-group per output column, its lanes splitting the rank.
inline void low_b(sycl::queue& q, int n, const float* tmp, int rank, const float* B, int N, float* out, int ldo, const float* gate) {
    constexpr int G = 256, SG = 16; const int groups = (n + TOK - 1) / TOK;
    q.parallel_for(sycl::nd_range<2>({size_t(groups), size_t(N) * SG}, {1, G}), [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const int lane = int(sg.get_local_linear_id()), j = int(it.get_global_id(1) / SG), t0 = int(it.get_group(0)) * TOK, tn = std::min(TOK, n - t0); const float* br = B + size_t(j) * rank; float acc[TOK] = {};
        for (int r = lane; r < rank; r += SG) { const float b = br[r]; for (int t = 0; t < TOK; t++) if (t < tn) acc[t] += b * tmp[size_t(t0 + t) * rank + r]; }
        const float gj = gate ? gate[j] : 1.0f; for (int t = 0; t < TOK; t++) { if (t >= tn) break; const float v = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>()); if (lane == 0) out[size_t(t0 + t) * ldo + j] += gj * v; }
    });
}

// A safetensors header: {"name": {"dtype": .., "shape": [..], "data_offsets": [a, b]}, "__metadata__": {"key": "value"}}.
struct TInfo { std::string dtype; std::vector<int64_t> shape; uint64_t a = 0, b = 0; };
struct Json {
    const std::string& s; size_t i = 0;
    void ws() { while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) i++; }
    bool lit(char c) { ws(); if (i < s.size() && s[i] == c) { i++; return true; } return false; }
    void need(char c) { if (!lit(c)) throw std::runtime_error("loop file: bad header"); }
    std::string str() { ws(); need('"'); std::string r; while (i < s.size() && s[i] != '"') { if (s[i] == '\\' && i + 1 < s.size()) i++; r += s[i++]; } need('"'); return r; }
    double num() { ws(); char* e = nullptr; const double v = std::strtod(s.c_str() + i, &e); if (e == s.c_str() + i) throw std::runtime_error("loop file: bad number"); i = size_t(e - s.c_str()); return v; }
    void skip() { ws(); if (i >= s.size()) throw std::runtime_error("loop file: bad header"); if (s[i] == '"') { str(); return; }
        if (s[i] == '{' || s[i] == '[') { const char close = s[i] == '{' ? '}' : ']', open = s[i]; i++; if (lit(close)) return; do { if (open == '{') { str(); need(':'); } skip(); } while (lit(',')); need(close); return; }
        while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']') i++; }
};

struct Lora { float *a = nullptr, *b = nullptr; int rank = 0; };
struct Mix { float *w1 = nullptr, *a = nullptr, *b = nullptr, *g = nullptr; };

class Adapter {
public:
    int passes = 0, c0 = 0, c1 = 0, coda_n = 0;
    std::string summary;
    // rows: the most tokens of one call (a slice of a prompt, or a pass).
    Adapter(sycl::queue q, const std::string& path, const std::string& coda, int T, int D, int hc, int layers, int rows) : q_(q), D_(D), hd_(hc * D), rows_(rows) {
        if (T < 2 || T > 3) throw std::runtime_error("loop: B4A_LOOP_PASSES must be 2 or 3 (the file holds core_lora.pass_1 and pass_2)");
        if (coda != "universal" && coda != "compact") throw std::runtime_error("loop: B4A_LOOP_CODA must be universal or compact");
        std::ifstream f(path, std::ios::binary); std::map<std::string, TInfo> T_; std::map<std::string, std::string> meta; const uint64_t data0 = header(f, path, T_, meta);
        if (meta["format"] != "strata_dual_coda_loop_v1") throw std::runtime_error("loop: " + path + " is not a strata_dual_coda_loop_v1 file");
        int a0, a1, b0, b1; if (std::sscanf(meta["core_layers"].c_str(), "%d..%d", &a0, &a1) != 2 || std::sscanf(meta["coda_layers"].c_str(), "%d..%d", &b0, &b1) != 2 || b0 != a1 + 1 || b1 != layers - 1)
            throw std::runtime_error("loop: the file's core and coda layers do not fit this model's " + std::to_string(layers) + " layers");
        c0 = a0; c1 = a1 + 1; coda_n = b1 - b0 + 1; passes = T;
        auto get = [&](const std::string& name, std::vector<float>& out, std::vector<int64_t>* shape = nullptr) {
            auto it = T_.find(name); if (it == T_.end()) throw std::runtime_error("loop: no tensor " + name); const TInfo& t = it->second; uint64_t k = 1; for (int64_t d : t.shape) k *= uint64_t(d);
            if (t.dtype != "BF16" || t.b - t.a != k * 2) throw std::runtime_error("loop: " + name + " is not BF16 of its size"); std::vector<uint16_t> raw(k); f.seekg(std::streamoff(data0 + t.a)); f.read(reinterpret_cast<char*>(raw.data()), std::streamsize(k * 2));
            if (!f) throw std::runtime_error("loop: " + name + " is cut short"); out.resize(k); for (uint64_t i = 0; i < k; i++) { const uint32_t w = uint32_t(raw[i]) << 16; std::memcpy(&out[i], &w, 4); } if (shape) *shape = t.shape; };
        const int core = c1 - c0; size_t bytes = 0; mix_.resize(core);
        for (int i = 0; i < core; i++) { const std::string p = "mixers." + std::to_string(c0 + i) + "."; std::vector<float> w1, a, b, g; std::vector<int64_t> sa; get(p + "norm.weight", w1); get(p + "mix_a.weight", a, &sa); get(p + "mix_b.weight", b); get(p + "gate.weight", g);
            if (int(w1.size()) != hd_ || sa.size() != 2 || sa[1] != hd_ || int(g.size()) != hd_ || sa[0] > MAX_RANK || int64_t(b.size()) != sa[0] * hd_) throw std::runtime_error("loop: mixer " + std::to_string(c0 + i) + " has the wrong shape");
            rank_mix_ = int(sa[0]); for (float& v : w1) v += 1.0f; for (float& v : g) v = 1.0f / (1.0f + std::exp(-v)); mix_[i] = {up(w1), up(a), up(b), up(g)}; bytes += (w1.size() + a.size() + b.size() + g.size()) * 4; }
        auto pair = [&](const std::string& base, Lora& dst) { std::vector<float> a, b; std::vector<int64_t> sa, sb; get(base + "_a.weight", a, &sa); get(base + "_b.weight", b, &sb);
            if (sa.size() != 2 || sb.size() != 2 || sa[0] != sb[1] || sa[0] > MAX_RANK || sa[1] != D || sb[0] != D) throw std::runtime_error("loop: " + base + " has the wrong shape");
            for (float& v : b) v *= 0.25f; dst = {up(a), up(b), int(sa[0])}; bytes += (a.size() + b.size()) * 4; };
        const char* kinds[2] = {"attn", "mlp"}; core_.resize(size_t(T - 1) * core * 2); coda_.resize(size_t(coda_n) * 2);
        for (int p = 1; p < T; p++) for (int i = 0; i < core; i++) for (int k = 0; k < 2; k++) pair("core_lora.pass_" + std::to_string(p) + "." + std::to_string(c0 + i) + "." + kinds[k], core_[(size_t(p - 1) * core + i) * 2 + k]);
        for (int i = 0; i < coda_n; i++) for (int k = 0; k < 2; k++) pair("coda_lora." + coda + "." + std::to_string(c1 + i) + "." + kinds[k], coda_[size_t(i) * 2 + k]);
        get("meta.cd_omega", cd_); if (int(cd_.size()) < coda_n) throw std::runtime_error("loop: meta.cd_omega is shorter than the coda"); for (float& v : cd_) v = std::clamp(v, 0.0f, 1.0f);
        ns_ = take(size_t(rows) * hd_); tmp_ = take(size_t(rows) * MAX_RANK); bytes += (size_t(rows) * hd_ + size_t(rows) * MAX_RANK) * 4; q_.wait_and_throw();
        char s[200]; std::snprintf(s, sizeof s, "%d passes over layers %d-%d, %s coda, %.0f MiB", T, c0, c1 - 1, coda.c_str(), double(bytes) / (1 << 20)); summary = s;
    }
    // Reads the header; returns where the data starts.
    static uint64_t header(std::ifstream& f, const std::string& path, std::map<std::string, TInfo>& T_, std::map<std::string, std::string>& meta) {
        if (!f) throw std::runtime_error("loop: cannot open " + path);
        uint64_t n = 0; f.read(reinterpret_cast<char*>(&n), 8); if (!f || !n || n > (64u << 20)) throw std::runtime_error("loop: " + path + " is not a safetensors file");
        std::string h(n, '\0'); f.read(h.data(), std::streamsize(n)); if (!f) throw std::runtime_error("loop: " + path + " is cut short");
        Json j{h}; j.need('{');
        if (!j.lit('}')) do { const std::string name = j.str(); j.need(':');
            if (name == "__metadata__") { j.need('{'); if (!j.lit('}')) { do { const std::string k = j.str(); j.need(':'); meta[k] = j.str(); } while (j.lit(',')); j.need('}'); } continue; }
            TInfo t; j.need('{'); do { const std::string k = j.str(); j.need(':');
                if (k == "dtype") t.dtype = j.str(); else if (k == "shape") { j.need('['); if (!j.lit(']')) { do t.shape.push_back(int64_t(j.num())); while (j.lit(',')); j.need(']'); } }
                else if (k == "data_offsets") { j.need('['); t.a = uint64_t(j.num()); j.need(','); t.b = uint64_t(j.num()); j.need(']'); } else j.skip(); } while (j.lit(',')); j.need('}'); T_[name] = t;
        } while (j.lit(','));
        return 8 + n;
    }
    // The VRAM the adapter will take, for the loader's plan.
    static uint64_t vram(const std::string& path, const std::string& coda, int T, int D, int hc, int rows) {
        std::ifstream f(path, std::ios::binary); std::map<std::string, TInfo> T_; std::map<std::string, std::string> meta; header(f, path, T_, meta); uint64_t b = (uint64_t(rows) * hc * D + uint64_t(rows) * MAX_RANK) * 4;
        for (const auto& [name, t] : T_) { bool use = name.rfind("mixers.", 0) == 0 || name.rfind("coda_lora." + coda + ".", 0) == 0; for (int p = 1; p < T; p++) use = use || name.rfind("core_lora.pass_" + std::to_string(p) + ".", 0) == 0; if (use) b += (t.b - t.a) * 2; }
        return b;
    }
    ~Adapter() { try { q_.wait(); } catch (...) {} for (void* p : allocs_) sycl::free(p, q_); }
    Adapter(const Adapter&) = delete; Adapter& operator=(const Adapter&) = delete;
    float* buffer(size_t n) { return take(n); }  // VRAM that lives as long as the adapter
    bool core(int l) const { return l >= c0 && l < c1; }
    // Whether layer l carries a LoRA on this pass: the core on extra passes, the coda on pass 0.
    bool has(int pass, int l) const { return pass >= 1 ? core(l) : l >= c1 && l < c1 + coda_n; }
    // h [n, hc * D] += the cross-pass mixer of core layer l, from m (the last pass's exit streams).
    void mixer(int l, float* h, const float* m, int n) {
        const Mix& x = mix_[l - c0];
        for (int s = 0; s < n; s += rows_) { const int k = std::min(rows_, n - s); float* hs = h + size_t(s) * hd_; dual_norm(q_, k, hs, m + size_t(s) * hd_, x.w1, ns_, hd_, 1e-6f);
            low_a(q_, k, ns_, hd_, x.a, rank_mix_, hd_, tmp_, true, nullptr, 1.0f); low_b(q_, k, tmp_, rank_mix_, x.b, hd_, hs, hd_, x.g); }
    }
    // y [n, D] += 0.25 * B(A x) for kind 0 (token mixer) or 1 (experts); flag[t] marks the tokens after </think> (coda only).
    void lora(int kind, int pass, int l, const float* x, float* y, int n, const float* flag) {
        const Lora* r = nullptr; float cd = 1; const bool coda = pass == 0;
        if (coda) { r = &coda_[size_t(l - c1) * 2 + kind]; cd = cd_[l - c1]; } else r = &core_[(size_t(pass - 1) * (c1 - c0) + (l - c0)) * 2 + kind];
        for (int s = 0; s < n; s += rows_) { const int k = std::min(rows_, n - s); low_a(q_, k, x + size_t(s) * D_, D_, r->a, r->rank, D_, tmp_, false, coda && cd != 1.0f ? flag + s : nullptr, cd); low_b(q_, k, tmp_, r->rank, r->b, D_, y + size_t(s) * D_, D_, nullptr); }
    }

private:
    sycl::queue q_; int D_, hd_, rows_, rank_mix_ = 0; std::vector<Mix> mix_; std::vector<Lora> core_, coda_; std::vector<float> cd_; std::vector<void*> allocs_; float *ns_ = nullptr, *tmp_ = nullptr;
    float* take(size_t n) { float* p = sycl::malloc_device<float>(n, q_); if (!p) throw std::runtime_error("loop: out of VRAM for the adapter"); allocs_.push_back(p); return p; }
    float* up(const std::vector<float>& v) { float* p = take(v.size()); q_.memcpy(p, v.data(), v.size() * 4).wait_and_throw(); return p; }
};
}  // namespace q4loop
