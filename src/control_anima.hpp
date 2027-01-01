// Control files for Anima (ControlNet-LLLite): a second picture, such as a line drawing, steers the one that is made. Small layers look at that picture and at a block's normed input, and change
// the input of a few of the block's matrices. The design follows kohya-ss/sd-scripts' control_net_lllite_anima.py (Apache-2.0); the code is our own.
// A matrix W gets W (x + U m + u) = W x + (W U) m + W u. So the matrices stay as they are, in int8 too, and W U, which is small, is added behind them.
#pragma once
#include "engine_ace.hpp"

namespace b4a::anima {
using namespace moss;

// x / (1 + exp(-x)) of every value, or, with g, of value * g[0] + g[1]. g: [token][2][R]. R is a multiple of 32.
template <bool FILM> sycl::event bend(sycl::queue& q, half* x, const half* g, int R, int T) {
    return launch<1, 0>(q, size_t(T), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const size_t t = it.get_global_linear_id();
        for (int c = 0; c < R; c += 32) { es::simd<float, 32> v = es::convert<float>(loadh<32>(x + t * R + c)); if constexpr (FILM) v = v * es::convert<float>(loadh<32>(g + t * 2 * R + c)) + es::convert<float>(loadh<32>(g + (t * 2 + 1) * R + c));
            es::simd<float, 32> e = es::exp(es::max(es::min(es::simd<float, 32>(-v), es::simd<float, 32>(80.0f)), es::simd<float, 32>(-80.0f))); v *= es::inv(es::simd<float, 32>(e + 1.0f)); es::simd<half, 32> o = es::convert<half>(v); es::block_store<uint32_t, 16>(reinterpret_cast<uint32_t*>(x + t * R + c), es::simd<uint32_t, 16>(o.template bit_cast_view<uint32_t>()), es::properties{es::alignment<4>}); } });
}
// y[token][0 .. N] += s * (w x + bias). w is packed as for dense(); x has XR values per token, of which the first K count, y has YR. One thread does 32 rows for 128 tokens.
inline sycl::event raise(sycl::queue& q, const half* w, const float* bias, const half* x, int K, int XR, int N, int T, float s, half* y, int YR) {
    if (K % 16 || N % 32 || T % PAD) throw std::runtime_error("a matrix of this size has no kernel"); const int GT = T / PAD;
    return launch<1, 0>(q, size_t(N / 32) * GT, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const int id = int(it.get_global_linear_id()), n0 = id / GT * 32; const half* W = w + size_t(n0) * K; es::simd<float, 32> bi = loadf<32>(bias + n0);
        for (int t0 = id % GT * PAD, end = t0 + PAD; t0 < end; t0 += 16) { es::simd<float, 512> acc = 0.0f; const half* X = x + size_t(t0) * XR;  // [8 rows][8 tokens][token][row]
            for (int k = 0; k < K; k += 16) { es::simd<half, 256> b;
#pragma unroll
                for (int t = 0; t < 16; t++) b.template select<16, 1>(t * 16) = loadh<16>(X + size_t(t) * XR + k);
#pragma unroll
                for (int g = 0; g < 4; g++) { es::simd<half, 128> a = loadh<128>(W + size_t(g) * 8 * K + size_t(k) * 8);
#pragma unroll
                    for (int h = 0; h < 2; h++) acc.template select<64, 1>(g * 128 + h * 64) = macs<float>(es::simd<float, 64>(acc.template select<64, 1>(g * 128 + h * 64)), a, es::simd<half, 128>(b.template select<128, 1>(h * 128))); } }
#pragma unroll
            for (int t = 0; t < 16; t++) { es::simd<float, 32> v;
#pragma unroll
                for (int g = 0; g < 4; g++) v.template select<8, 1>(g * 8) = acc.template select<8, 1>(g * 128 + t * 8);
                half* to = y + size_t(t0 + t) * YR + n0; v = es::convert<float>(loadh<32>(to)) + (v + bi) * s; es::simd<half, 32> o = es::convert<half>(v); es::block_store<uint32_t, 16>(reinterpret_cast<uint32_t*>(to), es::simd<uint32_t, 16>(o.template bit_cast_view<uint32_t>()), es::properties{es::alignment<4>}); } } });
}

class Control {
public:
    enum Place { Self, Cross, Forward, PLACES };  // behind the matrices for queries, keys and values; for the queries to the prompt; for the feed-forward's first
    // model: the image model's file, with its LoRAs.
    Control(sycl::queue q, const std::string& path, const SafeTensors& model) : q_(std::move(q)), mem_(q_), f_(path) {
        const auto* first = f_.find("lllite_conditioning1.conv1.weight"); if (!first || first->dims.size() != 4 || !f_.find("lllite_conditioning1.proj.weight")) throw std::runtime_error(path + " is not a control file for Anima"); if (f_.find("lllite_conditioning1.aspp.proj.0.weight")) throw std::runtime_error(path + " has layers (ASPP) that are not supported");
        seen_ = int(first->dims[1]); if (seen_ != 3 && seen_ != 4) throw std::runtime_error(path + " looks at " + std::to_string(seen_) + " channels; 3 and 4 are supported"); c1_ = conv("conv1", 4, 4, 0); c2_ = conv("conv2", 3, 1, 1); c3_ = conv("conv3", 4, 4, 0); while (f_.find(R + "resblocks." + std::to_string(blocks_.size()) + ".conv1.weight")) { const std::string p = "resblocks." + std::to_string(blocks_.size()) + "."; blocks_.push_back({conv(p + "conv1", 3, 1, 1), conv(p + "conv2", 3, 1, 1)}); }
        proj_ = conv("proj", 1, 1, 0); C_ = proj_.out; struct Spot { int which; Place place; int at, N; const char *name, *of; }; static constexpr Spot spots[] = {{0, Self, 0, AD, "self_attn_q_proj", "self_attn.q_proj"}, {1, Self, AD, AD, "self_attn_k_proj", "self_attn.k_proj"}, {2, Self, 2 * AD, AD, "self_attn_v_proj", "self_attn.v_proj"}, {3, Cross, 0, AD, "cross_attn_q_proj", "cross_attn.q_proj"}, {4, Forward, 0, AF, "mlp_layer1", "mlp.layer1"}}; size_t used = 0; const auto called = [](int l, const Spot& s) { return "lllite_dit_blocks_" + std::to_string(l) + "_" + s.name + "."; };
        // W U and W u for every layer: that is gigabytes of reading and multiplying, so the cores share it.
        struct Product { std::vector<float> wu, bias; }; std::vector<Product> products(size_t(AL) * 5); spread(size_t(AL), [&](size_t l) { for (auto& s : spots) { const std::string p = called(int(l), s); const auto* t = f_.find(p + "up.weight"); if (!t || t->dims.size() != 2) continue; const size_t m = size_t(t->dims[1]); Product& o = products[l * 5 + s.which]; o.wu.assign(size_t(s.N) * m, 0.0f); o.bias.resize(size_t(s.N));
            const auto W = ace::checked(model, "blocks." + std::to_string(l) + "." + s.of + ".weight", size_t(s.N) * AD), U = ace::checked(f_, p + "up.weight", size_t(AD) * m), u = ace::checked(f_, p + "up.bias", AD); for (size_t n = 0; n < size_t(s.N); n++) { const float* x = &W[n * AD]; float* y = &o.wu[n * m]; float sum = 0; for (size_t k = 0; k < AD; k++) { const float f = x[k]; const float* z = &U[k * m]; for (size_t j = 0; j < m; j++) y[j] += f * z[j]; sum += f * u[k]; } o.bias[n] = sum; } } });
        for (int l = 0; l < AL; l++) for (int place = 0; place < PLACES; place++) { Group g; std::vector<Spot> here; for (auto& s : spots) if (s.place == place && f_.find(called(l, s) + "down.weight")) here.push_back(s); if (!here.empty()) {
            const int M = int(f_.at(called(l, here[0]) + "down.weight").dims[0]); if (M % 32 || C_ % 16) throw std::runtime_error(path + " has layers of a width that is not supported"); g.R = M * int(here.size()); const size_t r = size_t(g.R); std::vector<float> down, db, mid(r * r, 0.0f);
            for (size_t i = 0; i < here.size(); i++) { const auto& s = here[i]; const std::string p = called(l, s); const auto get = [&](const char* n, size_t count) { return ace::checked(f_, p + n, count); }; const size_t m = size_t(M), c = size_t(C_);
                const auto a = get("down.weight", m * AD), b = get("down.bias", m); down.insert(down.end(), a.begin(), a.end()); db.insert(db.end(), b.begin(), b.end()); const auto w = get("mid.weight", m * (c + m)); Part part; part.at = s.at; part.N = s.N; part.M = M;
                part.look.resize(m * c); for (size_t n = 0; n < m; n++) { std::copy_n(&w[n * (c + m)], c, &part.look[n * c]); std::copy_n(&w[n * (c + m) + c], m, &mid[(i * m + n) * r + i * m]); } part.base = get("mid.bias", m); part.film = get("cond_to_film.weight", 2 * m * c); part.shift = get("cond_to_film.bias", 2 * m); part.depth = get("depth_embed", c);
                Product& made = products[size_t(l) * 5 + s.which]; if (made.wu.size() != size_t(s.N) * m) throw std::runtime_error(path + " has an unexpected size"); part.up = mem_.put<half>(pack_half(made.wu.data(), s.N, M, false)); part.bias = mem_.put<float>(made.bias); made = {}; g.parts.push_back(std::move(part)); used++; }
            g.down = mem_.put<half>(pack_half(down.data(), g.R, AD, false)); g.bias = mem_.put<float>(db); g.mid = mem_.put<half>(pack_half(mid.data(), g.R, g.R, false)); most_ = std::max(most_, g.R); } groups_.push_back(std::move(g)); }
        if (!used) throw std::runtime_error(path + " changes nothing that Anima has"); q_.wait_and_throw();
    }
    bool marks() const { return seen_ == 4; }  // whether it looks at marked places, too
    size_t vram() const { return mem_.used + (room_ ? room_->used : 0); }
    // rgb: [16 h][16 w][3], the picture to go by; mask, for a file that looks at marked places: one value per 16 x 16 pixels, 1 where the picture is made anew. S: h * w and what fills up the last group.
    void look(const uint8_t* rgb, const uint8_t* mask, int h, int w, int S) {
        if (marks() && !mask) throw std::runtime_error("this control file needs marked places"); const int H = h * 16, W = w * 16; std::vector<float> v(size_t(seen_) * H * W); for (size_t i = 0; i < size_t(H) * W; i++) { const bool gone = marks() && mask[i / W / 16 * w + i % W / 16]; for (int c = 0; c < 3; c++) v[c * size_t(H) * W + i] = gone ? 0.0f : rgb[i * 3 + c] / 127.5f - 1.0f; if (marks()) v[3 * size_t(H) * W + i] = gone ? 1.0f : -1.0f; }
        Map x = silu(norm(run(c1_, {seen_, H, W, std::move(v)}), "norm1")); x = silu(norm(run(c2_, x), "norm2")); x = silu(norm(run(c3_, x), "norm3")); for (size_t i = 0; i < blocks_.size(); i++) { const std::string p = "resblocks." + std::to_string(i) + "."; Map y = run(blocks_[i].first, silu(norm(x, p + "norm1"))); y = run(blocks_[i].second, silu(norm(y, p + "norm2"))); for (size_t k = 0; k < x.v.size(); k++) x.v[k] += y.v[k]; } x = run(proj_, x);
        const size_t P = size_t(h) * w, C = size_t(C_); const auto nm = f_.floats(R + "out_norm.weight"), nb = f_.floats(R + "out_norm.bias"); std::vector<float> rows(P * C); for (size_t t = 0; t < P; t++) { double m = 0, d = 0; for (size_t c = 0; c < C; c++) m += x.v[c * P + t]; m /= double(C); for (size_t c = 0; c < C; c++) { const double e = x.v[c * P + t] - m; d += e * e; } d = 1 / std::sqrt(d / double(C) + 1e-5); for (size_t c = 0; c < C; c++) rows[t * C + c] = float((x.v[c * P + t] - m) * d) * nm[c] + nb[c]; }
        seen = rows; room_.reset(); room_ = std::make_unique<Memory>(q_); a_ = room_->dev<half>(size_t(S) * most_); b_ = room_->dev<half>(size_t(S) * most_); std::vector<sycl::half> film;
        for (auto& g : groups_) { if (g.parts.empty()) continue; const size_t r = size_t(g.R); film.assign(size_t(S) * 2 * r, sycl::half(0.0f));
            spread((P + 63) / 64, [&](size_t block) { std::vector<float> c(C); for (size_t t = block * 64; t < std::min(P, block * 64 + 64); t++) for (size_t i = 0; i < g.parts.size(); i++) { const Part& p = g.parts[i]; const size_t m = size_t(p.M); for (size_t k = 0; k < C; k++) c[k] = rows[t * C + k] + p.depth[k];
                const auto dot = [&](const float* a) { float s = 0; for (size_t k = 0; k < C; k++) s += a[k] * c[k]; return s; }; for (size_t n = 0; n < m; n++) { const float mul = 1 + p.shift[n] + dot(&p.film[n * C]), add = p.shift[m + n] + dot(&p.film[(m + n) * C]), base = p.base[n] + dot(&p.look[n * C]); film[t * 2 * r + i * m + n] = mul; film[(t * 2 + 1) * r + i * m + n] = base * mul + add; } } });
            half* to = room_->dev<half>(film.size()); q_.memcpy(to, film.data(), film.size() * 2).wait_and_throw(); g.film = to; }
    }
    bool at(int layer, Place p) const { return !groups_[size_t(layer) * PLACES + p].parts.empty(); }
    // x: the block's normed input, [S][2048]. y: what the matrices of this place made of it, [S][YR].
    void add(int layer, Place place, const half* x, int S, float strength, half* y, int YR) {
        const Group& g = groups_[size_t(layer) * PLACES + place]; dense<Out::Half>(q_, g.down, g.bias, x, AD, g.R, S, a_); bend<false>(q_, a_, nullptr, g.R, S); dense<Out::Half>(q_, g.mid, nullptr, a_, g.R, g.R, S, b_); bend<true>(q_, b_, g.film, g.R, S);
        for (size_t i = 0; i < g.parts.size(); i++) { const Part& p = g.parts[i]; raise(q_, p.up, p.bias, b_ + i * p.M, p.M, g.R, p.N, S, strength, y + p.at, YR); }
    }
    std::vector<float> seen;  // for tests: what the layers are told about the picture
private:
    static constexpr int AD = 2048, AF = 8192, AL = 28; inline static const std::string R = "lllite_conditioning1.";
    struct Conv { int in, out, side, stride, pad; std::vector<float> w, b; }; struct Map { int c, h, w; std::vector<float> v; };
    struct Part { int at = 0, N = 0, M = 0; half* up = nullptr; float* bias = nullptr; std::vector<float> look, base, film, shift, depth; }; struct Group { int R = 0; half *down = nullptr, *mid = nullptr; float* bias = nullptr; const half* film = nullptr; std::vector<Part> parts; };
    Conv conv(const std::string& n, int side, int stride, int pad) { const auto& d = f_.at(R + n + ".weight").dims; if (d.size() != 4 || int(d[2]) != side || int(d[3]) != side) throw std::runtime_error(n + " has an unexpected size"); return {int(d[1]), int(d[0]), side, stride, pad, f_.floats(R + n + ".weight"), ace::checked(f_, R + n + ".bias", d[0])}; }
    static Map run(const Conv& c, const Map& x) { if (x.c != c.in) throw std::runtime_error("the control file's layers do not fit together"); Map y{c.out, (x.h + 2 * c.pad - c.side) / c.stride + 1, (x.w + 2 * c.pad - c.side) / c.stride + 1, {}}; y.v.resize(size_t(y.c) * y.h * y.w);
        spread(size_t(y.h), [&](size_t row) { for (int o = 0; o < c.out; o++) { float* to = &y.v[(size_t(o) * y.h + row) * y.w]; std::fill_n(to, y.w, c.b[o]); for (int i = 0; i < c.in; i++) for (int a = 0; a < c.side; a++) { const int r = int(row) * c.stride + a - c.pad; if (r < 0 || r >= x.h) continue; const float* from = &x.v[(size_t(i) * x.h + r) * x.w];
            for (int b = 0; b < c.side; b++) { const float f = c.w[((size_t(o) * c.in + i) * c.side + a) * c.side + b]; const int s = b - c.pad; if (c.stride == 1) { const int lo = std::max(0, -s), hi = std::min(y.w, x.w - s); for (int k = lo; k < hi; k++) to[k] += f * from[k + s]; } else for (int k = 0; k < y.w; k++) to[k] += f * from[k * c.stride + s]; } } } }); return y; }
    Map norm(Map x, const std::string& n) const { const auto w = ace::checked(f_, R + n + ".weight", x.c), b = ace::checked(f_, R + n + ".bias", x.c); int G = 8; while (G > 1 && x.c % G) G /= 2; const size_t P = size_t(x.h) * x.w, per = size_t(x.c / G); spread(size_t(G), [&](size_t g) { float* v = &x.v[g * per * P]; double m = 0, d = 0; for (size_t i = 0; i < per * P; i++) m += v[i]; m /= double(per * P); for (size_t i = 0; i < per * P; i++) { const double e = v[i] - m; d += e * e; } const float r = float(1 / std::sqrt(d / double(per * P) + 1e-5)), mean = float(m);
            for (size_t c = 0; c < per; c++) for (size_t i = 0; i < P; i++) v[c * P + i] = (v[c * P + i] - mean) * r * w[g * per + c] + b[g * per + c]; }); return x; }
    static Map silu(Map x) { spread(size_t(x.c), [&](size_t c) { const size_t P = size_t(x.h) * x.w; for (size_t i = c * P; i < (c + 1) * P; i++) x.v[i] /= 1.0f + std::exp(-x.v[i]); }); return x; }
    sycl::queue q_; Memory mem_; SafeTensors f_; int seen_ = 3, C_ = 0, most_ = 0; Conv c1_, c2_, c3_, proj_; std::vector<std::pair<Conv, Conv>> blocks_; std::vector<Group> groups_; std::unique_ptr<Memory> room_; half *a_ = nullptr, *b_ = nullptr;
};
} // namespace b4a::anima
