// MOSS-Image's reader of prompts: Qwen3.5-9B without its last matrix, from the int8 .safetensors file ComfyUI uses. It gives one row of 4096 per token.
// 24 layers keep a state that every token updates (gated delta net), 8 attend. Follows Hugging Face transformers' modeling_qwen3_5.py (Apache-2.0).
// Its int8 matrices have the same rotation as the image model's, so kernels_moss.hpp runs them. A prompt is short and passes once, so nothing is cached.
#pragma once
#include "engine_moss.hpp"

namespace b4a::moss {
constexpr int QD = 4096, QF = 12288, QKH = 16, QVH = 32, QAH = 16, QAK = 4, QHD = 256;
template <int N> MOSS_FN void storeh(half* p, es::simd<half, N> v) { es::block_store<uint32_t, N / 2>(reinterpret_cast<uint32_t*>(p), es::simd<uint32_t, N / 2>(v.template bit_cast_view<uint32_t>()), es::properties{es::alignment<4>}); }
template <int N> MOSS_FN es::simd<float, N> swish(es::simd<float, N> v) { es::simd<float, N> e = es::exp(es::max(es::min(es::simd<float, N>(-v), es::simd<float, N>(80.0f)), es::simd<float, N>(-80.0f))); return v * es::inv(es::simd<float, N>(e + 1.0f)); }

// Channels are [q: 16 heads | k: 16 heads | v: 32 heads] of 128. Each is mixed over the last 4 tokens; q and k then get length 1. conv: [4][8192]
inline sycl::event delta_conv(sycl::queue& q, const half* in, const float* conv, int T, float* out) {
    return launch<1, 0>(q, size_t(T) * 64, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const int id = int(it.get_global_linear_id()), t = id / 64, h = id % 64; es::simd<float, 128> v = 0.0f;
        for (int i = t < 3 ? 3 - t : 0; i < 4; i++) { es::simd<float, 128> x = es::convert<float>(loadh<128>(in + size_t(t - 3 + i) * 8192 + h * 128)), w; w.template select<64, 1>(0) = loadf<64>(conv + i * 8192 + h * 128); w.template select<64, 1>(64) = loadf<64>(conv + i * 8192 + h * 128 + 64); v += x * w; }
        v = swish<128>(v); if (h < 32) { es::simd<float, 1> m = es::reduce<float>(es::simd<float, 128>(v * v), std::plus<>()) + 1e-6f; m = es::rsqrt(m); const float r = m[0] * (h < 16 ? 0.08838834764831845f : 1.0f); v *= r; }
        es::block_store<float, 64>(out + size_t(id) * 128, es::simd<float, 64>(v.template select<64, 1>(0)), es::properties{es::alignment<4>}); es::block_store<float, 64>(out + size_t(id) * 128 + 64, es::simd<float, 64>(v.template select<64, 1>(64)), es::properties{es::alignment<4>}); });
}
// One thread carries 4 rows of a head's state through all tokens. ab: [token][beta of 32 heads | alpha of 32 heads]. out: [token][4096]
inline sycl::event delta_state(sycl::queue& q, const float* c, const float* ab, const float* dt, const float* a, int T, float* out) {
    return launch<1, 0>(q, size_t(QVH) * 32, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const int id = int(it.get_global_linear_id()), h = id / 32, r = id % 32 * 4, kh = h / 2; es::simd<float, 512> s = 0.0f; const float rate = loadf<1>(a + h)[0], bias = loadf<1>(dt + h)[0];
        for (int t = 0; t < T; t++) { const float* x = c + size_t(t) * 8192; es::simd<float, 128> k; k.template select<64, 1>(0) = loadf<64>(x + 2048 + kh * 128); k.template select<64, 1>(64) = loadf<64>(x + 2048 + kh * 128 + 64);
            es::simd<float, 1> al = loadf<1>(ab + t * 64 + 32 + h), be = loadf<1>(ab + t * 64 + h); al = es::exp(es::simd<float, 1>(al + bias)) + 1.0f; al = es::log(al) * -rate; al = es::exp(al); be = es::inv(es::simd<float, 1>(es::exp(es::simd<float, 1>(-be)) + 1.0f)); const float decay = al[0], b = be[0]; es::simd<float, 4> v = loadf<4>(x + 4096 + h * 128 + r);
#pragma unroll
            for (int i = 0; i < 4; i++) { es::simd<float, 128> y = s.template select<128, 1>(i * 128) * decay; const float d = (v[i] - es::reduce<float>(es::simd<float, 128>(y * k), std::plus<>())) * b; y += k * d; s.template select<128, 1>(i * 128) = y; }
            k.template select<64, 1>(0) = loadf<64>(x + kh * 128); k.template select<64, 1>(64) = loadf<64>(x + kh * 128 + 64); es::simd<float, 4> o;
#pragma unroll
            for (int i = 0; i < 4; i++) o[i] = es::reduce<float>(es::simd<float, 128>(s.template select<128, 1>(i * 128) * k), std::plus<>());
            es::block_store<float, 4>(out + size_t(t) * QD + h * 128 + r, o, es::properties{es::alignment<4>}); } });
}
inline sycl::event delta_out(sycl::queue& q, const float* o, const half* z, const float* w, int T, half* out) {
    return launch<1, 0>(q, size_t(T) * QVH, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const size_t at = size_t(it.get_global_linear_id()) * 128; es::simd<float, 128> v; v.template select<64, 1>(0) = loadf<64>(o + at); v.template select<64, 1>(64) = loadf<64>(o + at + 64);
        es::simd<float, 1> m = es::reduce<float>(es::simd<float, 128>(v * v), std::plus<>()) * (1.0f / 128) + 1e-6f; m = es::rsqrt(m); const float r = m[0]; v *= r;
#pragma unroll
        for (int i = 0; i < 2; i++) { es::simd<float, 64> y = v.template select<64, 1>(i * 64) * loadf<64>(w + i * 64); y *= swish<64>(es::convert<float>(loadh<64>(z + at + i * 64))); storeh<64>(out + at + i * 64, es::convert<half>(y)); } });
}
// Queries or keys: normalized per head, scaled, and the first quarter turned by the position. in: [token][heads][stride], out: [token][heads][256]
inline sycl::event turn_rows(sycl::queue& q, const half* in, int stride, int heads, const float* w, const float* rope, int T, half* out) {
    return launch<1, 0>(q, size_t(T) * heads, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const int id = int(it.get_global_linear_id()), t = id / heads; es::simd<float, 256> v = es::convert<float>(es::simd<half, 256>(0)); 
#pragma unroll
        for (int i = 0; i < 2; i++) v.template select<128, 1>(i * 128) = es::convert<float>(loadh<128>(in + size_t(id) * stride + i * 128));
        es::simd<float, 1> m = es::reduce<float>(es::simd<float, 256>(v * v), std::plus<>()) * (1.0f / 256) + 1e-6f; m = es::rsqrt(m); const float r = m[0];
#pragma unroll
        for (int i = 0; i < 4; i++) { es::simd<float, 64> y = v.template select<64, 1>(i * 64) * loadf<64>(w + i * 64); v.template select<64, 1>(i * 64) = y * r; }
        es::simd<float, 32> co = loadf<32>(rope + size_t(t) * 64), si = loadf<32>(rope + size_t(t) * 64 + 32), a = v.template select<32, 1>(0), b = v.template select<32, 1>(32); v.template select<32, 1>(0) = a * co - b * si; v.template select<32, 1>(32) = b * co + a * si;
#pragma unroll
        for (int i = 0; i < 4; i++) storeh<64>(out + size_t(id) * 256 + i * 64, es::convert<half>(es::simd<float, 64>(v.template select<64, 1>(i * 64)))); });
}
// One thread per token and head, over the tokens up to its own; the best score so far is kept, as in attention<false>. raw: [token][16][query | gate]
inline sycl::event attend_rows(sycl::queue& q, const half* qs, const half* ks, const half* vs, const half* raw, int T, half* out) {
    return launch<1, 0>(q, size_t(T) * QAH, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const int id = int(it.get_global_linear_id()), t = id / QAH, kh = id % QAH / 4; es::simd<half, 256> x; x.template select<128, 1>(0) = loadh<128>(qs + size_t(id) * 256); x.template select<128, 1>(128) = loadh<128>(qs + size_t(id) * 256 + 128); es::simd<float, 256> v = 0.0f; float best = -1e30f, sum = 0;
        for (int k = 0; k <= t; k++) { const size_t at = (size_t(k) * QAK + kh) * 256; es::simd<float, 64> s = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; i++) s += es::convert<float>(es::simd<half, 64>(x.template select<64, 1>(i * 64))) * es::convert<float>(loadh<64>(ks + at + i * 64));
            const float f = es::reduce<float>(s, std::plus<>()), top = f > best ? f : best; if (top > best) { es::simd<float, 1> d = best - top; d = es::exp(es::max(d, es::simd<float, 1>(-86.0f))); const float l = d[0]; v *= l; sum *= l; best = top; }
            if (f - best < -86.0f) continue; es::simd<float, 1> e = f - best; e = es::exp(e); const float p = e[0]; sum += p;
#pragma unroll
            for (int i = 0; i < 4; i++) v.template select<64, 1>(i * 64) += es::convert<float>(loadh<64>(vs + at + i * 64)) * p; }
        const float one = 1.0f / sum;
#pragma unroll
        for (int i = 0; i < 4; i++) { es::simd<float, 64> g = es::convert<float>(loadh<64>(raw + size_t(id) * 512 + 256 + i * 64)), y = v.template select<64, 1>(i * 64) * one; g = es::inv(es::simd<float, 64>(es::exp(es::max(es::min(es::simd<float, 64>(-g), es::simd<float, 64>(80.0f)), es::simd<float, 64>(-80.0f))) + 1.0f)); storeh<64>(out + size_t(id) * 256 + i * 64, es::convert<half>(es::simd<float, 64>(y * g))); } });
}
inline sycl::event gate_rows(sycl::queue& q, half* up, const half* gate, int T) {  // up *= x / (1 + exp(-x)) of the gate
    return launch<1, 0>(q, size_t(T) * 12, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const size_t at = size_t(it.get_global_linear_id()) * 1024; for (int i = 0; i < 1024; i += 64) { es::simd<float, 64> y = es::convert<float>(loadh<64>(up + at + i)) * swish<64>(es::convert<float>(loadh<64>(gate + at + i))); storeh<64>(up + at + i, es::convert<half>(y)); } });
}

class TextEncoder {
    struct Int8 { int8_t* w; float* s; }; struct Layer { float *n1, *n2; Int8 up, gate, down, qkv, z, o, k, v; half* ab = nullptr; float *conv = nullptr, *dt = nullptr, *a = nullptr, *norm = nullptr, *qw = nullptr, *kw = nullptr; bool attends; };
public:
    TextEncoder(sycl::queue q, const std::string& path) : q_(std::move(q)), mem_(q_), f_(path) {
        for (const char* p : {"model.language_model.", "language_model.model.", "model."}) { f_.prefix = p; if (f_.find("embed_tokens.weight")) break; }
        if (!f_.find("layers.31.mlp.up_proj.weight") || f_.at("embed_tokens.weight").dims != std::vector<uint64_t>{248320, QD}) throw std::runtime_error(path + " is not Qwen3.5-9B in int8");
        for (int i = 0; i < 32; i++) { const std::string p = "layers." + std::to_string(i) + "."; Layer l{}; l.attends = i % 4 == 3; l.n1 = norm(p + "input_layernorm.weight", QD); l.n2 = norm(p + "post_attention_layernorm.weight", QD); l.up = int8(p + "mlp.up_proj", QF, QD); l.gate = int8(p + "mlp.gate_proj", QF, QD); l.down = int8(p + "mlp.down_proj", QD, QF);
            if (l.attends) { const std::string s = p + "self_attn."; l.qkv = int8(s + "q_proj", 8192, QD); l.k = int8(s + "k_proj", 1024, QD); l.v = int8(s + "v_proj", 1024, QD); l.o = int8(s + "o_proj", QD, QD); l.qw = norm(s + "q_norm.weight", QHD, 1.0f / 16); l.kw = norm(s + "k_norm.weight", QHD); }
            else { const std::string s = p + "linear_attn."; l.qkv = int8(s + "in_proj_qkv", 8192, QD); l.z = int8(s + "in_proj_z", QD, QD); l.o = int8(s + "out_proj", QD, QD); auto w = f_.floats(s + "in_proj_b.weight"), wa = f_.floats(s + "in_proj_a.weight"); w.insert(w.end(), wa.begin(), wa.end()); if (w.size() != size_t(64) * QD) throw std::runtime_error(s + " has an unexpected size"); l.ab = mem_.put<half>(pack_half(w.data(), 64, QD, false));
                auto c = vec(s + "conv1d.weight", 8192 * 4), turned = c; for (size_t k = 0; k < 8192; k++) for (size_t j = 0; j < 4; j++) turned[j * 8192 + k] = c[k * 4 + j]; l.conv = mem_.put<float>(turned); l.dt = mem_.put<float>(vec(s + "dt_bias", QVH)); auto a = vec(s + "A_log", QVH); for (auto& x : a) x = std::exp(x); l.a = mem_.put<float>(a); l.norm = mem_.put<float>(vec(s + "norm.weight", 128)); }
            layers_.push_back(l); }
        last_ = vec("norm.weight", QD); for (auto& x : last_) x += shift_; scales_ = f_.floats("embed_tokens.weight_scale"); if (scales_.size() != 248320) throw std::runtime_error("the prompt reader's words have no scales"); zero_ = mem_.put<float>(std::vector<float>(QD, 0.0f)); one_ = mem_.put<float>(std::vector<float>(QD, 1.0f)); q_.wait_and_throw();
    }
    size_t vram() const { return mem_.used; }
    std::vector<float> run(const std::vector<int>& ids) {
        const int n = int(ids.size()), T = (n + PAD - 1) / PAD * PAD; if (n < 1 || n > 4096) throw std::runtime_error("a prompt may have 1 to 4096 tokens"); const size_t S = size_t(T); std::vector<float> x(S * QD, 0.0f);
        for (int t = 0; t < n; t++) { if (ids[t] < 0 || ids[t] >= 248320) throw std::runtime_error("a token beyond the vocabulary"); int8_t row[QD]; f_.read(f_.at("embed_tokens.weight"), row, size_t(ids[t]) * QD, QD); float* o = &x[size_t(t) * QD]; for (int k = 0; k < QD; k++) o[k] = float(row[k]) * scales_[ids[t]];
            for (int s = 1; s < 256; s *= 4) for (int i = 0; i < QD; i++) if (!(i / s % 4)) { float *p = o + i, a = p[0], b = p[s], c = p[2 * s], d = p[3 * s], h = (a + b + c + d) * 0.5f; p[0] = h - d; p[s] = h - c; p[2 * s] = h - b; p[3 * s] = h - a; } }  // the rotation is its own inverse
        std::vector<float> rope(S * 64); for (int t = 0; t < T; t++) for (int i = 0; i < 32; i++) { const double a = t * std::pow(1e7, -i / 32.0); rope[t * 64 + i] = float(std::cos(a)); rope[t * 64 + 32 + i] = float(std::sin(a)); }
        Memory m(q_); float *X = m.put<float>(x), *R = m.put<float>(rope), *xs = m.dev<float>(S), *c = m.dev<float>(S * 8192), *o = m.dev<float>(S * QD), *ab = m.dev<float>(S * 64); auto* z = m.dev<int8_t>(S * QF); half *y = m.dev<half>(S * QF), *g = m.dev<half>(S * QF), *h = m.dev<half>(S * QD), *k = m.dev<half>(S * 1024);
        for (auto& l : layers_) {
            quantize<QD, true, float>(q_, X, l.n1, zero_, T, z, xs); matrix<QD, Tail::Store>(q_, l.qkv.w, l.qkv.s, 8192, z, xs, T, y);
            if (l.attends) { matrix<QD, Tail::Store>(q_, l.k.w, l.k.s, 1024, z, xs, T, g); matrix<QD, Tail::Store>(q_, l.v.w, l.v.s, 1024, z, xs, T, g + S * 1024); half* qr = reinterpret_cast<half*>(c); turn_rows(q_, y, 512, QAH, l.qw, R, T, qr); turn_rows(q_, g, 256, QAK, l.kw, R, T, k); attend_rows(q_, qr, k, g + S * 1024, y, T, h); }
            else { matrix<QD, Tail::Store>(q_, l.z.w, l.z.s, QD, z, xs, T, g); to_half<true>(q_, X, l.n1, nullptr, QD, T, h); dense<Out::Float>(q_, l.ab, nullptr, h, QD, 64, T, ab); delta_conv(q_, y, l.conv, T, c); delta_state(q_, c, ab, l.dt, l.a, T, o); delta_out(q_, o, g, l.norm, T, h); }
            quantize<QD, false, half>(q_, h, nullptr, nullptr, T, z, xs); matrix<QD, Tail::Add>(q_, l.o.w, l.o.s, QD, z, xs, T, X, one_);
            quantize<QD, true, float>(q_, X, l.n2, zero_, T, z, xs); matrix<QD, Tail::Store>(q_, l.up.w, l.up.s, QF, z, xs, T, y); matrix<QD, Tail::Store>(q_, l.gate.w, l.gate.s, QF, z, xs, T, g); gate_rows(q_, y, g, T); quantize<QF, false, half>(q_, y, nullptr, nullptr, T, z, xs); matrix<QF, Tail::Add>(q_, l.down.w, l.down.s, QD, z, xs, T, X, one_); }
        x.resize(size_t(n) * QD); q_.memcpy(x.data(), X, x.size() * 4).wait_and_throw(); q_.throw_asynchronous();
        for (int t = 0; t < n; t++) { float* r = &x[size_t(t) * QD]; double s = 0; for (int i = 0; i < QD; i++) s += double(r[i]) * r[i]; const float f = float(1 / std::sqrt(s / QD + 1e-6)); if (!std::isfinite(f)) throw std::runtime_error("the prompt reader met a value beyond fp16's range"); for (int i = 0; i < QD; i++) r[i] *= f * last_[i]; }
        return x;
    }
private:
    static constexpr float shift_ = 1.0f;  // the file stores the norms as their distance from 1
    std::vector<float> vec(const std::string& n, size_t size) const { auto v = f_.floats(n); if (v.size() != size) throw std::runtime_error(n + " has an unexpected size"); return v; }
    float* norm(const std::string& n, size_t size, float by = 1.0f) { auto v = vec(n, size); for (auto& x : v) x = (x + shift_) * by; return mem_.put<float>(v); }
    Int8 int8(const std::string& n, size_t N, size_t K) { auto m = load_matrix(f_, n, N, K); return {mem_.put<int8_t>(m.w), mem_.put<float>(m.scale)}; }
    sycl::queue q_; Memory mem_; SafeTensors f_; std::vector<Layer> layers_; std::vector<float> last_, scales_; float *zero_, *one_;
};
} // namespace b4a::moss
