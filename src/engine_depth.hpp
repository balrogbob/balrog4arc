// How far away everything in a picture is: Depth Anything 3 (mono, large), a DINOv2 ViT-L whose rows of four layers a small pyramid of convolutions turns into a map. 334 million parameters, here in fp16.
// Anima's depth control file goes by such maps. Follows ByteDance-Seed/Depth-Anything-3 (Apache-2.0), and for the names in the file transformers' DINOv2; the code is our own.
#pragma once
#include "engine_cutout.hpp"

namespace b4a::depth {
using namespace b4a::moss; using cutout::Field; using pixal::store16; using pixal::heads_at; using pixal::gelu;

// Each row of `in`, [patch][k x k][C], becomes k x k places of the map.
inline sycl::event unfold(sycl::queue& q, const half* in, int k, Field b) {
    return launch<1, 0>(q, b.rows(), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const int t = int(it.get_global_linear_id()), y = t / b.w, x = t % b.w; const half* p = in + ((size_t(y / k) * (b.w / k) + x / k) * k * k + y % k * k + x % k) * b.c; for (int c = 0; c < b.c; c += 16) store16(b.p + size_t(t) * b.c + c, loadh<16>(p + c)); });
}
// Every second place of every second line.
inline sycl::event halve(sycl::queue& q, Field a, Field b) {
    return launch<1, 0>(q, b.rows(), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const int t = int(it.get_global_linear_id()); const half* p = a.p + (size_t(t / b.w * 2) * a.w + t % b.w * 2) * a.c; for (int c = 0; c < b.c; c += 16) store16(b.p + size_t(t) * b.c + c, loadh<16>(p + c)); });
}

class Depth {
    static constexpr int E = 1024, H = 16, SIDE = 14, LONG = 504, GRID = 37, F = 256, LAYERS = 24, CHUNK = 16384; static constexpr size_t ROOM = size_t(48) << 20;
    struct Mat { half* w = nullptr; float* b = nullptr; int K = 0, N = 0; }; struct Conv { Mat m; int side = 1; };
    struct Layer { Mat qkv, o, up, down; float *n1, *n2; }; struct Unit { Conv a, b; }; struct Fuse { Unit side, on; Conv out; };
public:
    Depth(sycl::queue q, const std::string& path) : q_(std::move(q)), mem_(q_), f_(path) {
        if (!f_.find(B + "encoder.layer.23.attention.attention.query.weight") || f_.find(B + "encoder.layer.24.norm1.weight") || !f_.find(R + "scratch.sky_output_conv2.2.weight") || f_.at(B + "embeddings.patch_embeddings.projection.weight").dims.at(0) != E || f_.at(R + "projects.0.weight").dims.at(1) != E) throw std::runtime_error(path + " is not Depth Anything 3, mono, large");
        { const auto c = f_.at(B + "embeddings.patch_embeddings.projection.weight").dims; if (c != decltype(c){E, 3, SIDE, SIDE}) throw std::runtime_error(path + " has patches of an unexpected size"); } patch_ = mat(f_.floats(B + "embeddings.patch_embeddings.projection.weight"), f_.floats(B + "embeddings.patch_embeddings.projection.bias"), E, 3 * SIDE * SIDE);
        first_ = f_.floats(B + "embeddings.cls_token"); places_ = f_.floats(B + "embeddings.position_embeddings"); if (first_.size() != E || places_.size() != size_t(GRID * GRID + 1) * E) throw std::runtime_error(path + " has an unexpected number of places");
        for (int i = 0; i < LAYERS; i++) { const std::string p = B + "encoder.layer." + std::to_string(i) + ".", a = p + "attention."; Layer l; std::vector<float> w, b; for (const char* n : {"query", "key", "value"}) { const auto x = f_.floats(a + "attention." + n + ".weight"), y = f_.floats(a + "attention." + n + ".bias"); w.insert(w.end(), x.begin(), x.end()); b.insert(b.end(), y.begin(), y.end()); } l.qkv = mat(w, b, 3 * E, E);
            // The attention's kernel has heads of 128 channels; of these, 64 stay empty. The layer's factors for what comes out go into the weights.
            const auto scaled = [&](const std::string& n, const std::string& by, size_t K) { auto x = f_.floats(n + ".weight"), y = f_.floats(n + ".bias"); const auto s = f_.floats(p + by + ".lambda1"); if (x.size() != E * K || y.size() != E || s.size() != E) throw std::runtime_error(n + " has an unexpected size"); for (size_t r = 0; r < E; r++) { y[r] *= s[r]; for (size_t k = 0; k < K; k++) x[r * K + k] *= s[r]; } return std::pair{x, y}; };
            { const auto [x, y] = scaled(a + "output.dense", "layer_scale1", E); std::vector<float> z(size_t(2) * E * E, 0.0f); for (size_t n = 0; n < E; n++) for (size_t k = 0; k < E; k++) z[n * 2 * E + k / 64 * 128 + k % 64] = x[n * E + k]; l.o = mat(z, y, E, 2 * E); }
            l.up = mat(f_.floats(p + "mlp.fc1.weight"), f_.floats(p + "mlp.fc1.bias"), 4 * E, E); { const auto [x, y] = scaled(p + "mlp.fc2", "layer_scale2", 4 * E); l.down = mat(x, y, E, 4 * E); } l.n1 = pair(p + "norm1"); l.n2 = pair(p + "norm2"); layers_.push_back(l); }
        norm_ = pair(B + "layernorm"); static const int C[4] = {256, 512, 1024, 1024};
        for (int i = 0; i < 4; i++) { const std::string n = std::to_string(i); to_[i] = conv(R + "projects." + n); if (to_[i].m.N != C[i]) throw std::runtime_error(path + " has a pyramid of an unexpected size"); if (i < 2) grow_[i] = transposed(R + "resize_layers." + n, C[i], i ? 2 : 4); const std::string s = std::to_string(i + 1), r = R + "scratch.refinenet" + s + "."; slim_[i] = conv(R + "scratch.layer" + s + "_rn");
            const auto unit = [&](const std::string& u) { return Unit{conv(r + u + ".conv1"), conv(r + u + ".conv2")}; }; if (i < 3) fuse_[i].side = unit("resConfUnit1"); fuse_[i].on = unit("resConfUnit2"); fuse_[i].out = conv(r + "out_conv"); }
        shrink_ = conv(R + "resize_layers.3"); neck_ = conv(R + "scratch.output_conv1"); for (int k = 0; k < 2; k++) { const std::string n = R + "scratch." + (k ? "sky_output_conv2." : "output_conv2."); ends_[k] = {conv(n + "0"), conv(n + "2")}; } room_ = mem_.dev<half>(ROOM);
    }
    size_t vram() const { return mem_.used; }
    // rgb: [h][w][3], 0 to 255. The same size back, gray: white is near, black is far, and the sky is black, too. The model looks at it with its longer side at 504, or, with `fine`, the shorter one.
    std::vector<uint8_t> map(const uint8_t* rgb, int h, int w, bool fine = false) {
        const double k = std::min(double(LONG) / (fine ? std::min(h, w) : std::max(h, w)), 1792.0 / std::max(h, w)); const auto side = [&](int n) { return std::max(2 * SIDE, (int(std::lround(n * k)) + SIDE / 2) / SIDE * SIDE); }; const int b = side(h), a = side(w); auto x = smaller(rgb, h, w, b, a); for (size_t i = 0; i < x.size(); i++) x[i] = (std::clamp(x[i] / 255.0f, 0.0f, 1.0f) - cutout::Cutter::MEAN[i % 3]) / cutout::Cutter::DEV[i % 3];
        std::vector<float> away, sky; look(x, b, a, away, sky); std::vector<float> seen; for (size_t i = 0; i < away.size(); i++) if (sky[i] < 0.3f) seen.push_back(away[i]); if (seen.empty()) seen = away; std::sort(seen.begin(), seen.end()); const auto at = [&](double p) { const double v = p * (seen.size() - 1); const size_t i = size_t(v); return seen[i] + (seen[std::min(i + 1, seen.size() - 1)] - seen[i]) * float(v - i); };
        const float lo = at(0.01), range = std::max(at(0.99) - lo, 1e-6f); for (size_t i = 0; i < away.size(); i++) away[i] = sky[i] < 0.3f ? 1.0f - std::clamp((away[i] - lo) / range, 0.0f, 1.0f) : 0.0f;
        std::vector<uint8_t> out(size_t(h) * w * 3); spread(h, [&](size_t y) { const auto place = [](double i, int n, int from, int& p, float& f) { const double v = std::clamp((i + 0.5) * from / n - 0.5, 0.0, from - 1.0); p = std::min(int(v), from - 2); f = float(v - p); }; int y0, x0; float fy, fx; place(double(y), h, b, y0, fy);
            for (int u = 0; u < w; u++) { place(u, w, a, x0, fx); const float *p = &away[size_t(y0) * a + x0], *n = p + a, v = (p[0] + (p[1] - p[0]) * fx) * (1 - fy) + (n[0] + (n[1] - n[0]) * fx) * fy; for (int c = 0; c < 3; c++) out[(y * w + u) * 3 + c] = uint8_t(v * 255 + 0.5f); } }); return out;
    }
    // x: [h][w][3], normalized; h and w are multiples of 14. far: how far each pixel is, in no unit; sky: above 0.3 where the sky is.
    void look(const std::vector<float>& x, int h, int w, std::vector<float>& away, std::vector<float>& sky) {
        const int ph = h / SIDE, pw = w / SIDE, L = ph * pw, n = 1 + L, S = (n + PAD - 1) / PAD * PAD; Memory m(q_); Field s[4];
        {   float* r = m.dev<float>(size_t(S) * E); half *a = m.dev<half>(size_t(S) * E * 4), *qs = m.dev<half>(size_t(S) * E * 2), *ks = m.dev<half>(size_t(S) * E * 2), *o = m.dev<half>(size_t(S) * E * 2), *y = m.dev<half>(size_t(S) * E * 3); bf16* vs = m.dev<bf16>(size_t(S) * E * 2);
            std::vector<sycl::half> in(size_t(S) * patch_.K, sycl::half(0.0f)); spread(L, [&](size_t t) { for (int c = 0; c < 3; c++) for (int i = 0; i < SIDE; i++) for (int j = 0; j < SIDE; j++) in[(t + 1) * patch_.K + (c * SIDE + i) * SIDE + j] = x[((t / pw * SIDE + i) * w + t % pw * SIDE + j) * 3 + c]; });
            q_.memcpy(a, in.data(), in.size() * 2).wait_and_throw(); dense<Out::Float>(q_, patch_.w, patch_.b, a, patch_.K, E, S, r); q_.memcpy(r, first_.data(), E * 4); const auto where = places(ph, pw); float* add = m.put<float>(where);
            launch<1, 0>(q_, n, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const size_t t = it.get_global_linear_id() * E; for (int c = 0; c < E; c += 64) es::block_store<float, 64>(r + t + c, es::simd<float, 64>(loadf<64>(r + t + c) + loadf<64>(add + t + c)), es::properties{es::alignment<4>}); });
            std::vector<float> still(size_t(S) * 128, 0.0f); for (int t = 0; t < S; t++) std::fill_n(&still[t * 128], 64, 1.0f); const float* rope = m.put<float>(still); int taken = 0;
            for (int i = 0; i < LAYERS; i++) { const Layer& l = layers_[i]; cutout::norm(q_, r, l.n1, l.n1 + E, E, S, a); dense<Out::Half>(q_, l.qkv.w, nullptr, a, E, 3 * E, S, y); heads_at<H, 64, false, true>(q_, y, l.qkv.b, nullptr, nullptr, rope, 0, S, S, qs, ks, vs); attention<false, false, H>(q_, qs, ks, vs, n, S, o); dense<Out::Add>(q_, l.o.w, l.o.b, o, 2 * E, E, S, r);
                cutout::norm(q_, r, l.n2, l.n2 + E, E, S, o); dense<Out::Half>(q_, l.up.w, l.up.b, o, E, 4 * E, S, a); gelu(q_, a, size_t(S) * E * 4); dense<Out::Add>(q_, l.down.w, l.down.b, a, 4 * E, E, S, r);
                if (i == 4 || i == 11 || i == 17 || i == 23) { s[taken] = make(m, ph, pw, E); cutout::norm(q_, r + E, norm_, norm_ + E, E, L, s[taken].p); taken++; } } q_.wait_and_throw(); }
        if (keep) { rows.resize(size_t(L) * E); std::vector<sycl::half> t(rows.size()); q_.memcpy(t.data(), s[3].p, t.size() * 2).wait_and_throw(); for (size_t i = 0; i < t.size(); i++) rows[i] = t[i]; }
        Field f[4]; for (int i = 0; i < 4; i++) { Field p = make(m, ph, pw, to_[i].m.N); convolve(to_[i], s[i], p); if (i < 2) { const int k = i ? 2 : 4; half* wide = m.dev<half>(up16(L) * grow_[i].N); line(grow_[i], p.p, up16(L), wide); Field big = make(m, ph * k, pw * k, p.c); unfold(q_, wide, k, big); p = big; } else if (i == 3) { Field all = make(m, ph, pw, p.c), part = make(m, (ph + 1) / 2, (pw + 1) / 2, p.c); convolve(shrink_, p, all); halve(q_, all, part); p = part; } f[i] = make(m, p.h, p.w, F); convolve(slim_[i], p, f[i]); }
        Field top; for (int i = 3; i >= 0; i--) { Field y = f[i]; if (i < 3) { y = unit(m, fuse_[i].side, f[i]); cutout::resize<true>(q_, top, y); } y = unit(m, fuse_[i].on, y); Field big = i ? make(m, f[i - 1].h, f[i - 1].w, F) : make(m, y.h * 2, y.w * 2, F); cutout::resize<false>(q_, y, big); top = make(m, big.h, big.w, F); convolve(fuse_[i].out, big, top); q_.wait_and_throw(); }
        Field neck = make(m, top.h, top.w, F / 2), full = make(m, h, w, F / 2); convolve(neck_, top, neck); cutout::resize<false>(q_, neck, full);
        for (int k = 0; k < 2; k++) { Field a = make(m, h, w, 32), b = make(m, h, w, 16); convolve(ends_[k].a, full, a); relu(a); convolve(ends_[k].b, a, b); std::vector<sycl::half> o(b.rows() * 16); q_.memcpy(o.data(), b.p, o.size() * 2).wait_and_throw(); auto& to = k ? sky : away; to.resize(b.rows()); for (size_t i = 0; i < to.size(); i++) { const float v = o[i * 16]; to[i] = k ? std::max(v, 0.0f) : std::exp(v); } } q_.wait_and_throw();
    }
    bool keep = false; std::vector<float> rows;  // for tests: the last layer's rows
private:
    inline static const std::string B = "model.backbone.", R = "model.head.";
    static size_t up16(size_t n) { return (n + 15) / 16 * 16; }
    Field make(Memory& m, int h, int w, int c) { Field f{nullptr, h, w, c}; f.p = m.dev<half>(up16(f.rows()) * c); return f; }  // the kernels work on 16 rows at once
    Mat mat(const std::vector<float>& w, std::vector<float> b, size_t N, size_t K) { if (w.size() != N * K || (!b.empty() && b.size() != N)) throw std::runtime_error("a matrix of the depth model has an unexpected size"); const size_t n = up16(N), k = up16(K); std::vector<float> z(n * k, 0.0f); for (size_t i = 0; i < N; i++) std::copy_n(w.begin() + i * K, K, z.begin() + i * k); if (!b.empty()) b.resize((n + 31) / 32 * 32, 0.0f); return {mem_.put<half>(pack_half(z.data(), n, k, false)), b.empty() ? nullptr : mem_.put<float>(b), int(k), int(n)}; }
    float* pair(const std::string& n) { auto a = f_.floats(n + ".weight"); const auto b = f_.floats(n + ".bias"); if (a.size() != E || b.size() != E) throw std::runtime_error(n + " has an unexpected size"); a.insert(a.end(), b.begin(), b.end()); return mem_.put<float>(a); }
    Conv conv(const std::string& n) {
        const auto d = f_.at(n + ".weight").dims; const auto w = f_.floats(n + ".weight"); std::vector<float> b; if (f_.find(n + ".bias")) b = f_.floats(n + ".bias"); const size_t N = d.at(0), C = d.at(1), P = d.at(2) * d.at(3), c16 = up16(C); std::vector<float> z(N * P * c16, 0.0f); for (size_t i = 0; i < N; i++) for (size_t c = 0; c < C; c++) for (size_t s = 0; s < P; s++) z[(i * P + s) * c16 + c] = w[(i * C + c) * P + s]; return {mat(z, b, N, P * c16), int(d[2])};
    }
    Mat transposed(const std::string& n, size_t C, size_t k) { const auto w = f_.floats(n + ".weight"), b = f_.floats(n + ".bias"); if (w.size() != C * C * k * k || b.size() != C) throw std::runtime_error(n + " has an unexpected size"); std::vector<float> z(w.size()), y(C * k * k); for (size_t s = 0; s < k * k; s++) for (size_t o = 0; o < C; o++) { y[s * C + o] = b[o]; for (size_t c = 0; c < C; c++) z[(s * C + o) * C + c] = w[(c * C + o) * k * k + s]; } return mat(z, y, C * k * k, C); }
    void line(const Mat& m, const half* x, size_t T, half* out) { for (size_t t = 0; t < T; t += CHUNK) dense<Out::Half>(q_, m.w, m.b, x + t * m.K, m.K, m.N, int(std::min<size_t>(CHUNK, T - t)), out + t * m.N); }
    void convolve(const Conv& c, Field a, Field b) {
        if (a.c * c.side * c.side != c.m.K || b.c != c.m.N || a.rows() != b.rows()) throw std::runtime_error("a convolution of the depth model does not fit"); const size_t all = up16(a.rows()); if (c.side == 1) { line(c.m, a.p, all, b.p); return; }
        const size_t step = std::min<size_t>(CHUNK, ROOM / c.m.K / 16 * 16); for (size_t t = 0; t < all; t += step) { const int T = int(std::min(step, all - t)); cutout::collect<false>(q_, a, c.side, t, T, nullptr, 0, room_); dense<Out::Half>(q_, c.m.w, c.m.b, room_, c.m.K, c.m.N, T, b.p + t * c.m.N); }
    }
    void relu(Field a) { cutout::relu(q_, a.p, up16(a.rows()) * a.c); }
    Field unit(Memory& m, const Unit& u, Field x) { Field a = make(m, x.h, x.w, x.c), b = make(m, x.h, x.w, x.c), c = make(m, x.h, x.w, x.c); cutout::resize<false>(q_, x, a); relu(a); convolve(u.a, a, b); relu(b); convolve(u.b, b, c); cutout::resize<true>(q_, x, c); return c; }
    // The model learned its places on a grid of 37 x 37; for another they are read in between, with cubic curves. Its authors add 0.1 to the grid's size, and so must everyone.
    std::vector<float> places(int ph, int pw) const {
        if (ph == GRID && pw == GRID) return places_; const auto weights = [](int n, std::vector<std::array<int, 4>>& at, std::vector<std::array<float, 4>>& by) { const double k = GRID / (n + 0.1), A = -0.75; for (int i = 0; i < n; i++) { const double v = (i + 0.5) * k - 0.5, f = v - std::floor(v); const int b = int(std::floor(v)); std::array<int, 4> p; for (int j = 0; j < 4; j++) p[j] = std::clamp(b - 1 + j, 0, GRID - 1); at.push_back(p);
                const auto in = [&](double d) { return ((A + 2) * d - (A + 3)) * d * d + 1; }; const auto out = [&](double d) { return ((A * d - 5 * A) * d + 8 * A) * d - 4 * A; }; by.push_back({float(out(f + 1)), float(in(f)), float(in(1 - f)), float(out(2 - f))}); } };
        std::vector<std::array<int, 4>> ya, xa; std::vector<std::array<float, 4>> yb, xb; weights(ph, ya, yb); weights(pw, xa, xb); std::vector<float> o(size_t(ph * pw + 1) * E, 0.0f); std::copy_n(places_.begin(), E, o.begin());
        spread(size_t(ph) * pw, [&](size_t t) { float* to = &o[(t + 1) * E]; for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) { const float f = yb[t / pw][i] * xb[t % pw][j], *p = &places_[size_t(ya[t / pw][i] * GRID + xa[t % pw][j] + 1) * E]; for (int c = 0; c < E; c++) to[c] += p[c] * f; } }); return o;
    }
    // A picture at another size, each pixel a mean with Lanczos' weights over the places it covers, as Pillow does it.
    static std::vector<float> smaller(const uint8_t* rgb, int h, int w, int b, int a) {
        const auto pass = [](int from, int to) { std::vector<std::pair<int, std::vector<float>>> o; const double k = double(from) / to, wide = std::max(k, 1.0); for (int i = 0; i < to; i++) { const double mid = (i + 0.5) * k; const int lo = std::max(0, int(mid - 3 * wide + 0.5)), hi = std::min(from, int(mid + 3 * wide + 0.5)); std::vector<float> f; double sum = 0; for (int p = lo; p < hi; p++) { const double d = (p + 0.5 - mid) / wide * 3.141592653589793, v = std::abs(d) < 1e-9 ? 1.0 : std::abs(d) >= 3 * 3.141592653589793 ? 0.0 : std::sin(d) / d * std::sin(d / 3) / (d / 3); f.push_back(float(v)); sum += v; } for (float& v : f) v = float(v / sum); o.push_back({lo, f}); } return o; };
        const auto across = pass(w, a), down = pass(h, b); std::vector<float> t(size_t(h) * a * 3, 0.0f), o(size_t(b) * a * 3, 0.0f);
        spread(h, [&](size_t y) { for (int x = 0; x < a; x++) for (size_t k = 0; k < across[x].second.size(); k++) for (int c = 0; c < 3; c++) t[(y * a + x) * 3 + c] += rgb[(y * w + across[x].first + k) * 3 + c] * across[x].second[k]; });
        spread(b, [&](size_t y) { for (size_t k = 0; k < down[y].second.size(); k++) { const float f = down[y].second[k], *p = &t[(down[y].first + k) * a * 3]; for (int i = 0; i < a * 3; i++) o[y * a * 3 + i] += p[i] * f; } }); return o;
    }
    sycl::queue q_; Memory mem_; SafeTensors f_; Mat patch_, grow_[2]; std::vector<float> first_, places_; std::vector<Layer> layers_; float* norm_; Conv to_[4], slim_[4], shrink_, neck_; Fuse fuse_[4]; Unit ends_[2]; half* room_;
};
} // namespace b4a::depth
