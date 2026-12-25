// What Pixal3D sees: DINOv3 ViT-L reads each picture, NAF sharpens its rows with a guide made from the picture itself, and every 3D point collects the rows at the place where
// each camera sees it. The sharp map is never made as a whole (it would take 2 GiB per picture): its values are worked out at the points alone.
// Follows facebookresearch/dinov3 as in transformers (Apache-2.0), valeoai/NAF (Apache-2.0) and TencentARC/Pixal3D (MIT); the code is our own.
#pragma once
#include "engine_pixal.hpp"

namespace b4a::pixal {
constexpr double DISTANCE = 3.1192049980163574, VIEW = 0.3490658503988659;  // the cameras' distance and opening, those that the model learned with several views
constexpr double TURN = 6.283185307179586;
constexpr int EYE = 1024, EYE_HEADS = 16;

// y = x turned by its place, summed over a square of pixels, from the guide [channel / 16][y][x][16]. A head's 64 channels are 4 blocks: the first turns with the third by the row, the second with the fourth by the column.
// Adds up `side` x `side` pixels from (y, x) on, each the mean of SHRINK x SHRINK of the guide's. turns: [place][cos of 16, sin of 16].
MOSS_FN es::simd<float, 64> guide_sum(const half* g, size_t R, size_t P, int head, int y, int x, int side, int shrink, const float* turns) {
    es::simd<float, 64> all = 0.0f;
    for (int i = 0; i < side; i++) for (int j = 0; j < side; j++) { es::simd<float, 64> v = 0.0f;
        for (int a = 0; a < shrink; a++) for (int b = 0; b < shrink; b++) {
#pragma unroll
            for (int k = 0; k < 4; k++) v.template select<16, 1>(k * 16) += es::convert<float>(loadh<16>(g + size_t(head * 4 + k) * P + size_t((y + i) * shrink + a + 1) * R + ((x + j) * shrink + b + 1) * 16)); }
#pragma unroll
        for (int k = 0; k < 2; k++) { const float* t = turns + size_t(k ? x + j : y + i) * 32; es::simd<float, 16> c = loadf<16>(t), s = loadf<16>(t + 16), p = v.template select<16, 1>(k * 16), q = v.template select<16, 1>(k * 16 + 32); all.template select<16, 1>(k * 16) += p * c - q * s; all.template select<16, 1>(k * 16 + 32) += q * c + p * s; } }
    all *= 1.0f / (side * side * shrink * shrink); return all;
}
inline sycl::event guide_keys(sycl::queue& q, Picture g, int h, int target, const float* turns, float* keys) {  // [h][h][256]
    const size_t R = g.row(), P = g.plane(); const half* p = g.p; const int side = target / h, shrink = g.h / target;
    return launch<1, 0>(q, size_t(h) * h * 4, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const int id = int(it.get_global_linear_id()), at = id / 4, k = id % 4; es::block_store<float, 64>(keys + size_t(at) * 256 + k * 64, guide_sum(p, R, P, k, at / h * side, at % h * side, side, shrink, turns), es::properties{es::alignment<4>}); });
}
// Per point: soft, the rows and weights of the 4 patches around it; sharp, the 4 pixels (x, y) and weights. Adds [1024 plain][1024 sharpened] to out, or only the first without a guide.
struct Sight { int row[4]; float part[4]; int x[4], y[4]; float share[4]; };
template <bool SHARP> sycl::event look(sycl::queue& q, const Sight* at, const float* rows, const float* keys, Picture g, int h, int target, const float* turns, int T, float* out) {
    const size_t R = SHARP ? g.row() : 0, P = SHARP ? g.plane() : 0; const half* p = g.p; const int side = SHARP ? target / h : 1, shrink = SHARP ? g.h / target : 1;
    return launch<1, 0>(q, size_t(T) * (SHARP ? 5 : 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const int id = int(it.get_global_linear_id()), t = SHARP ? id / 5 : id, part = SHARP ? id % 5 : 0; es::simd<int, 20> raw; raw.template select<16, 1>(0) = loadi(reinterpret_cast<const int*>(at + t)); raw.template select<4, 1>(16) = es::block_load<int, 4>(reinterpret_cast<const int*>(at + t) + 16, es::properties{es::alignment<4>}); auto real = raw.template bit_cast_view<float>(); float* to = out + size_t(t) * EYE * (SHARP ? 2 : 1);
        if (!part) { for (int c = 0; c < EYE; c += 64) { es::simd<float, 64> v = loadf<64>(to + c);
#pragma unroll
                for (int k = 0; k < 4; k++) { const int r = raw[k]; const float f = real[4 + k]; v += loadf<64>(rows + size_t(r) * EYE + c) * f; } es::block_store<float, 64>(to + c, v, es::properties{es::alignment<4>}); } return; }
        if constexpr (SHARP) { const int head = part - 1; es::simd<float, 256> sum = 0.0f;
            for (int k = 0; k < 4; k++) { const int x = raw[8 + k], y = raw[12 + k]; const float share = real[16 + k]; es::simd<float, 64> a = guide_sum(p, R, P, head, y, x, 1, shrink, turns) * 0.125f; int y0 = y / side - 4, x0 = x / side - 4; y0 = y0 < 0 ? 0 : y0 > h - 9 ? h - 9 : y0; x0 = x0 < 0 ? 0 : x0 > h - 9 ? h - 9 : x0;  // at the edge the window moves inside
                es::simd<float, 96> s = -1e30f; for (int i = 0; i < 81; i++) { es::simd<float, 64> d = loadf<64>(keys + size_t((y0 + i / 9) * h + x0 + i % 9) * 256 + head * 64) * a; s.template select<1, 1>(i) = es::reduce<float>(d, std::plus<>()); }
                const float top = es::hmax<float>(s); s = es::exp(es::max(es::simd<float, 96>(s - top), es::simd<float, 96>(-80.0f))); s.template select<15, 1>(81) = 0.0f; const float all = es::reduce<float>(s, std::plus<>()); es::simd<float, 1> one = es::inv(es::simd<float, 1>(all)) * share; const float f = one[0]; s *= f;
                for (int i = 0; i < 81; i++) { const float w = s[i]; const float* r = rows + size_t((y0 + i / 9) * h + x0 + i % 9) * EYE + head * 256;
#pragma unroll
                    for (int c = 0; c < 256; c += 64) sum.template select<64, 1>(c) += loadf<64>(r + c) * w; } }
#pragma unroll
            for (int c = 0; c < 256; c += 64) { float* o = to + EYE + head * 256 + c; es::simd<float, 64> v = sum.template select<64, 1>(c) + loadf<64>(o); es::block_store<float, 64>(o, v, es::properties{es::alignment<4>}); } } });
}

class Eyes {
    struct Layer { half *qkv, *o, *up, *down; float *qkv_bias, *o_bias, *up_bias, *down_bias, *n1, *n2; };
    struct Conv { half* w; float* b; }; struct Tower { Conv in; Conv c[2][2]; std::vector<float> mul[2][2], add[2][2]; };
public:
    static constexpr int SIDE = 1024;  // of the pictures
    Eyes(sycl::queue q, const std::string& path) : q_(std::move(q)), mem_(q_), f_(path) {
        if (!f_.find("layer.23.attention.q_proj.weight") || f_.find("layer.24.attention.q_proj.weight") || !f_.find("naf.image_encoder.rope.periods")) throw std::runtime_error(path + " is not DINOv3 ViT-L with the NAF upsampler"); const size_t E = EYE;
        const auto wide = [&](const std::vector<float>& w, size_t N, size_t K) { return mem_.put<half>(pack_half(w.data(), N, K, false)); };
        patch_ = wide(vec("embeddings.patch_embeddings.weight", E * 768), E, 768); patch_bias_ = mem_.put<float>(vec("embeddings.patch_embeddings.bias", E)); first_ = vec("embeddings.cls_token", E); const auto r = vec("embeddings.register_tokens", 4 * E); first_.insert(first_.end(), r.begin(), r.end());
        for (int i = 0; i < 24; i++) { const std::string p = "layer." + std::to_string(i) + ".", a = p + "attention."; Layer l; std::vector<float> w, b; for (const char* n : {"q", "k", "v"}) { const auto x = vec(a + n + "_proj.weight", E * E); w.insert(w.end(), x.begin(), x.end()); if (f_.find(a + n + "_proj.bias")) { const auto y = vec(a + n + "_proj.bias", E); b.insert(b.end(), y.begin(), y.end()); } else b.resize(b.size() + E, 0.0f); }
            l.qkv = wide(w, 3 * E, E); l.qkv_bias = mem_.put<float>(b); const auto s1 = vec(p + "layer_scale1.lambda1", E), s2 = vec(p + "layer_scale2.lambda1", E);
            // The attention's kernel has heads of 128 channels; of these, 64 stay empty. What comes out is scaled by the layer's factors, which go into the weights here.
            { const auto x = vec(a + "o_proj.weight", E * E); auto y = vec(a + "o_proj.bias", E); std::vector<float> z(2 * E * E, 0.0f); for (size_t n = 0; n < E; n++) { y[n] *= s1[n]; for (size_t k = 0; k < E; k++) z[n * 2 * E + k / 64 * 128 + k % 64] = x[n * E + k] * s1[n]; } l.o = wide(z, E, 2 * E); l.o_bias = mem_.put<float>(y); }
            l.up = wide(vec(p + "mlp.up_proj.weight", 4 * E * E), 4 * E, E); l.up_bias = mem_.put<float>(vec(p + "mlp.up_proj.bias", 4 * E)); { auto x = vec(p + "mlp.down_proj.weight", 4 * E * E), y = vec(p + "mlp.down_proj.bias", E); for (size_t n = 0; n < E; n++) { y[n] *= s2[n]; for (size_t k = 0; k < 4 * E; k++) x[n * 4 * E + k] *= s2[n]; } l.down = wide(x, E, 4 * E); l.down_bias = mem_.put<float>(y); }
            for (int n = 0; n < 2; n++) { auto x = vec(p + "norm" + std::to_string(n + 1) + ".weight", E); const auto y = vec(p + "norm" + std::to_string(n + 1) + ".bias", E); x.insert(x.end(), y.begin(), y.end()); (n ? l.n2 : l.n1) = mem_.put<float>(x); } layers_.push_back(l); }
        for (int t = 0; t < 2; t++) { const std::string p = t ? "naf.image_encoder.sem_encoder." : "naf.image_encoder.encoder."; const int k = t ? 3 : 1; tower_[t].in = conv(p + "0", 3, k); for (int b = 0; b < 2; b++) for (int c = 0; c < 2; c++) { const std::string n = p + std::to_string(b + 1) + "."; tower_[t].c[b][c] = conv(n + "conv" + std::to_string(c + 1), 128, k); tower_[t].mul[b][c] = vec(n + "norm" + std::to_string(c + 1) + ".weight", 128); tower_[t].add[b][c] = vec(n + "norm" + std::to_string(c + 1) + ".bias", 128); } }
        periods_ = vec("naf.image_encoder.rope.periods", 16);
    }
    size_t vram() const { return mem_.used; }
    // The rows of one picture, rgb [size][size][3] from 0 to 1: 5 of summary, then one per 16 x 16 pixels, each normalized.
    std::vector<float> read(const std::vector<float>& rgb, int size) {
        const int h = size / 16, n = SUMMARY + h * h, S = (n + PAD - 1) / PAD * PAD; const size_t E = EYE; Memory m(q_); float* x = m.dev<float>(S * E); half *a = m.dev<half>(S * E * 4), *qs = m.dev<half>(S * E * 2), *ks = m.dev<half>(S * E * 2), *out = m.dev<half>(S * E * 2), *y = m.dev<half>(S * E * 3); bf16* vs = m.dev<bf16>(S * E * 2);
        const float mean[3] = {0.485f, 0.456f, 0.406f}, dev[3] = {0.229f, 0.224f, 0.225f}; std::vector<sycl::half> in(size_t(S) * 768, sycl::half(0.0f)); spread(h * h, [&](size_t t) { for (int c = 0; c < 3; c++) for (int y = 0; y < 16; y++) for (int z = 0; z < 16; z++) in[(t + SUMMARY) * 768 + c * 256 + y * 16 + z] = (rgb[((t / h * 16 + y) * size + t % h * 16 + z) * 3 + c] - mean[c]) / dev[c]; });
        q_.memcpy(a, in.data(), in.size() * 2).wait_and_throw(); dense<Out::Float>(q_, patch_, patch_bias_, a, 768, EYE, S, x); q_.memcpy(x, first_.data(), first_.size() * 4);
        std::vector<float> r(size_t(S) * 128, 0.0f); for (int t = 0; t < S; t++) for (int j = 0; j < 64; j++) { double v = 0; if (t >= SUMMARY && t < n && j < 32) { const int p = t - SUMMARY; v = TURN * (((j < 16 ? p / h : p % h) + 0.5) / h * 2 - 1) / std::pow(100.0, j % 16 / 16.0); } r[t * 128 + j] = float(std::cos(v)); r[t * 128 + 64 + j] = float(std::sin(v)); } const float* rope = m.put<float>(r);
        for (auto& l : layers_) { to_half<2>(q_, x, l.n1, l.n1 + E, EYE, S, a); dense<Out::Half>(q_, l.qkv, nullptr, a, EYE, 3 * EYE, S, y); heads_at<EYE_HEADS, 64, false, true>(q_, y, l.qkv_bias, nullptr, nullptr, rope, 0, S, S, qs, ks, vs); attention<false, false, EYE_HEADS>(q_, qs, ks, vs, n, S, out); dense<Out::Add>(q_, l.o, l.o_bias, out, 2 * EYE, EYE, S, x);
            to_half<2>(q_, x, l.n2, l.n2 + E, EYE, S, out); dense<Out::Half>(q_, l.up, l.up_bias, out, EYE, 4 * EYE, S, a); gelu(q_, a, S * E * 4); dense<Out::Add>(q_, l.down, l.down_bias, a, 4 * EYE, EYE, S, x); }
        std::vector<float> o(size_t(n) * E); q_.memcpy(o.data(), x, o.size() * 4).wait_and_throw();
        spread(n, [&](size_t t) { float* v = &o[t * E]; double s = 0, d = 0; for (size_t c = 0; c < E; c++) s += v[c]; s /= E; for (size_t c = 0; c < E; c++) d += (v[c] - s) * (v[c] - s); const float f = float(1 / std::sqrt(d / E + 1e-5)); for (size_t c = 0; c < E; c++) v[c] = (v[c] - float(s)) * f; }); return o;
    }
    // One set of points to be seen, on a grid of R steps; target: the size of the sharpened map, 0 for none. out: [point][1024 or 2048], the mean over all pictures.
    struct Look { const std::vector<Spot>* at; int R, target; std::vector<float> out; };
    // pictures: [size][size][3], 0 to 1; turns: how far round the object each camera stands, in quarters: 0 front, 1 the side whose picture faces left, 2 back, 3 the other. summary: [5][1024], the mean over the pictures.
    void see(const std::vector<std::vector<float>>& pictures, const std::vector<int>& quarters, int size, std::vector<Look>& looks, std::vector<float>& summary) {
        const int h = size / 16; summary.assign(SUMMARY * EYE, 0.0f); Memory m(q_); std::vector<float*> sums; for (auto& l : looks) { const size_t n = l.at->size() * EYE * (l.target ? 2 : 1); sums.push_back(m.dev<float>(n)); q_.fill(sums.back(), 0.0f, n); } bool sharp = false; for (auto& l : looks) sharp |= l.target > 0;
        for (size_t v = 0; v < pictures.size(); v++) { const auto r = read(pictures[v], size); for (size_t i = 0; i < summary.size(); i++) summary[i] += r[i] / pictures.size(); if (looks.empty()) continue; Memory t(q_); const float* rows = t.put<float>(std::vector<float>(r.begin() + SUMMARY * EYE, r.end())); Picture g; if (sharp) g = guide(t, pictures[v], size);
            for (size_t k = 0; k < looks.size(); k++) { const Look& l = looks[k]; const int T = int(l.at->size()); const Sight* s = sights(t, *l.at, l.R, quarters[v], size, h, l.target); if (!l.target) { look<false>(q_, s, rows, nullptr, g, h, 0, nullptr, T, sums[k]); continue; }
                std::vector<float> c(size_t(l.target) * 32); for (int p = 0; p < l.target; p++) for (int j = 0; j < 16; j++) { const double a = TURN * ((p + 0.5) / l.target * 2 - 1) / periods_[j]; c[p * 32 + j] = float(std::cos(a)); c[p * 32 + 16 + j] = float(std::sin(a)); }
                const float* turns = t.put<float>(c); float* keys = t.dev<float>(size_t(h) * h * 256); guide_keys(q_, g, h, l.target, turns, keys); for (int t0 = 0; t0 < T; t0 += 8192) look<true>(q_, s + t0, rows, keys, g, h, l.target, turns, std::min(8192, T - t0), sums[k] + size_t(t0) * 2 * EYE); q_.wait_and_throw(); }
            q_.wait_and_throw(); }
        for (size_t k = 0; k < looks.size(); k++) { auto& o = looks[k].out; o.resize(looks[k].at->size() * EYE * (looks[k].target ? 2 : 1)); q_.memcpy(o.data(), sums[k], o.size() * 4).wait_and_throw(); for (auto& f : o) f /= pictures.size(); }
    }
    // Where the point p (-0.5 to 0.5; z up, the front towards -y) stands in the picture of a camera, 0 to 1.
    static void project(const double* p, int quarter, double* u) { static const int c[4] = {1, 0, -1, 0}, s[4] = {0, 1, 0, -1}; const double right = p[0] * c[quarter] + p[1] * s[quarter], far = p[1] * c[quarter] - p[0] * s[quarter] + DISTANCE, f = 0.5 / std::tan(VIEW / 2); u[0] = f * right / far + 0.5; u[1] = -f * p[2] / far + 0.5; }
private:
    const Sight* sights(Memory& m, const std::vector<Spot>& at, int R, int quarter, int size, int h, int target) {
        std::vector<Sight> s(at.size()); spread(at.size(), [&](size_t i) { const double p[3] = {at[i].x / (R - 1.0) - 0.5, -(at[i].z / (R - 1.0) - 0.5), at[i].y / (R - 1.0) - 0.5}; double u[2]; project(p, quarter, u); for (double& x : u) x += 0.5 / size; Sight& o = s[i];
            const auto four = [&](int n, int* x, int* y, float* w) { double a[2], f[2]; int b[2]; for (int k = 0; k < 2; k++) { a[k] = u[k] * n - 0.5; b[k] = int(std::floor(a[k])); f[k] = a[k] - b[k]; } for (int k = 0; k < 4; k++) { const int dx = k & 1, dy = k >> 1; x[k] = std::clamp(b[0] + dx, 0, n - 1); y[k] = std::clamp(b[1] + dy, 0, n - 1); w[k] = float((dx ? f[0] : 1 - f[0]) * (dy ? f[1] : 1 - f[1])); } };
            int x[4], y[4]; four(h, x, y, o.part); for (int k = 0; k < 4; k++) o.row[k] = y[k] * h + x[k]; if (target) four(target, o.x, o.y, o.share); });
        return m.put<Sight>(s);
    }
    // The upsampler's own look at the picture: 256 channels for every pixel.
    Picture guide(Memory& m, const std::vector<float>& rgb, int size) {
        const auto make = [&](Memory& t, int c) { Picture p{nullptr, c, size, size}; p.p = t.dev<half>(p.size()); return p; }; Picture all = make(m, 256), in = make(m, 16); { std::vector<sycl::half> h(in.size(), sycl::half(0.0f)); for (int y = 0; y < size; y++) for (int x = 0; x < size; x++) for (int c = 0; c < 3; c++) h[size_t(y + 1) * in.row() + (x + 1) * 16 + c] = rgb[(size_t(y) * size + x) * 3 + c]; q_.memcpy(in.p, h.data(), h.size() * 2).wait_and_throw(); } mirror_border(q_, in);
        Memory t(q_); Picture a = make(t, 128), b = make(t, 128); float *sum = t.dev<float>(size_t(8) * size * 32), *top = t.dev<float>(size_t(8) * size), *mul = t.dev<float>(128), *add = t.dev<float>(128);
        for (int k = 0; k < 2; k++) { const Tower& w = tower_[k]; const auto run = [&](const Conv& c, Picture x, Picture y) { if (k) convolve<3, false>(q_, c.w, c.b, x, y); else convolve<1, false>(q_, c.w, c.b, x, y); }; run(w.in, in, a);
            for (int i = 0; i < 4; i++) { sums(q_, a, sum, top); std::vector<float> s(size_t(8) * size * 32), mu(128), ad(128); q_.memcpy(s.data(), sum, s.size() * 4).wait_and_throw(); for (int g = 0; g < 8; g++) { double x = 0, y = 0; for (int r = 0; r < size; r++) for (int c = 0; c < 16; c++) { x += s[(size_t(g) * size + r) * 32 + c]; y += s[(size_t(g) * size + r) * 32 + 16 + c]; } const double n = 16.0 * size * size, mean = x / n, d = 1 / std::sqrt(y / n - mean * mean + 1e-5); for (int c = 0; c < 16; c++) { mu[g * 16 + c] = float(w.mul[i / 2][i % 2][g * 16 + c] * d); ad[g * 16 + c] = float(w.add[i / 2][i % 2][g * 16 + c] - mean * mu[g * 16 + c]); } }
                q_.memcpy(mul, mu.data(), 512); q_.memcpy(add, ad.data(), 512).wait_and_throw(); scale<true>(q_, a, mul, add, a); mirror_border(q_, a); Picture to = i == 3 ? Picture{all.p + size_t(k) * 8 * all.plane(), 128, size, size} : b; run(w.c[i / 2][i % 2], a, to); if (i < 3) std::swap(a, b); q_.wait_and_throw(); } }
        return all;
    }
    Conv conv(const std::string& n, int C, int k) { const int CP = (C + 15) / 16 * 16, P = k * k; const auto w = vec(n + ".weight", size_t(128) * C * P); std::vector<float> p(size_t(128) * P * CP, 0.0f); for (int r = 0; r < 128; r++) for (int c = 0; c < C; c++) for (int s = 0; s < P; s++) p[(size_t(r) * P + s) * CP + c] = w[(size_t(r) * C + c) * P + s]; return {mem_.put<half>(pack_half(p.data(), 128, size_t(P) * CP, false)), mem_.put<float>(vec(n + ".bias", 128))}; }
    std::vector<float> vec(const std::string& n, size_t size) const { auto v = f_.floats(n); if (v.size() != size) throw std::runtime_error(n + " has an unexpected size"); return v; }
    sycl::queue q_; Memory mem_; SafeTensors f_; std::vector<Layer> layers_; Tower tower_[2]; std::vector<float> first_, periods_; half* patch_; float* patch_bias_;
};
} // namespace b4a::pixal
