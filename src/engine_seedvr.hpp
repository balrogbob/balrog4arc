// SeedVR2-7B's transformer from its int8 .safetensors file, for one picture and its one step: noise and the encoded, enlarged picture in, the sharp one out, both as latents.
// The network follows ByteDance-Seed/SeedVR (Apache-2.0, models/dit and projects/video_diffusion_sr). Its blocks have the size of MOSS-Image's, so the matrices run in
// kernels_moss.hpp. Attention stays within windows of about 20 x 20 tokens, every second block's shifted by half a window; the prompt, which is fixed and comes with the
// file, takes part in every window with weights of its own, and what it learns there is averaged.
#pragma once
#include <deque>
#include <future>
#include "engine_moss.hpp"

namespace b4a::moss {
// Queries, keys and values of whole windows, as heads() leaves them, one window after the other. where[token] tells the row in y, or -1: empty, -2 - i: row i of the prompt, in ty.
// norms: [picture's q, k, prompt's q, k][128]; the queries' already hold the factor 1 / sqrt(128).
inline sycl::event window_heads(sycl::queue& q, const half* y, const half* ty, const float* norms, const float* rope, const int* where, int PS, int wins, half* qs, half* ks, bf16* vs) {
    return launch<1, 0>(q, size_t(wins) * HEADS * (PS / 16), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const int id = int(it.get_global_linear_id()), one = HEADS * (PS / 16), win = id / one, h = id % one / (PS / 16), t0 = id % (PS / 16) * 16; const size_t plane = size_t(PS) * HD, before = size_t(win) * HEADS * plane + h * plane;
        es::simd<uint32_t, 64> i(0u, 1u), step = (i >> 3) * 256u, in = i & 7u; es::simd<int, 16> from = es::block_load<int, 16>(where + size_t(win) * PS + t0, es::properties{es::alignment<4>});
        auto row = [&](int f) SYCL_ESIMD_FUNCTION -> const half* { return (f < 0 ? ty + size_t(f == -1 ? 0 : -2 - f) * 3 * DIM : y + size_t(f) * 3 * DIM) + h * HD; };
        auto turn = [&](const half* p, const float* w, int t, bool none) SYCL_ESIMD_FUNCTION -> es::simd<uint32_t, 64> {
            es::simd<float, 128> v = es::convert<float>(loadh<128>(p)); es::simd<float, 1> m = es::reduce<float>(es::simd<float, 128>(v * v), std::plus<>()) * (1.0f / HD) + 1e-5f; m = es::rsqrt(m); const float r = none ? 0.0f : float(m[0]); v *= r;
            const float* c = rope + (size_t(win) * PS + t) * 128; es::simd<float, 64> co = loadf<64>(c), si = loadf<64>(c + 64), a = v.template select<64, 1>(0) * loadf<64>(w), b = v.template select<64, 1>(64) * loadf<64>(w + 64); v.template select<64, 1>(0) = a * co - b * si; v.template select<64, 1>(64) = b * co + a * si;
            es::simd<half, 128> o = es::convert<half>(v); return o.template bit_cast_view<uint32_t>(); };
        for (int k = 0; k < 16; k++) { const int t = t0 + k, f = from[k]; const half* p = row(f); const float* w = norms + (f < 0 ? 2 * HD : 0); const uint32_t r = uint32_t(t & 7);
            scatter64(reinterpret_cast<uint32_t*>(qs + before + size_t(t / 8) * 8 * HD), es::simd<uint32_t, 64>(step + r * 32u + in * 4u), turn(p, w, t, f == -1));
            scatter64(reinterpret_cast<uint32_t*>(ks + before + size_t(t / 8) * 8 * HD), es::simd<uint32_t, 64>(step + in * 32u + r * 4u), turn(p + DIM, w + HD, t, f == -1)); }
        for (int k = 0; k < 16; k += 2) { es::simd<bf16, 256> z;
#pragma unroll
            for (int e = 0; e < 2; e++) { const int f = from[k + e]; es::simd<float, 128> v = es::convert<float>(loadh<128>(row(f) + 2 * DIM)); if (f == -1) v = 0.0f; z.template select<128, 2>(e) = es::convert<bf16>(v); }
            auto d = z.template bit_cast_view<uint32_t>(); uint32_t* to = reinterpret_cast<uint32_t*>(vs + before + size_t(t0) * HD); es::simd<uint32_t, 64> at = step + uint32_t(k / 2 * 32) + in * 4u;
            scatter64(to, at, es::simd<uint32_t, 64>(d.template select<64, 1>(0))); scatter64(to, es::simd<uint32_t, 64>(at + 2048u), es::simd<uint32_t, 64>(d.template select<64, 1>(64))); }
    });
}
// sum[token][DIM] += factor * the first n rows of every window.
inline sycl::event add_windows(sycl::queue& q, const half* a, int PS, int wins, int n, float factor, float* sum) {
    return launch<1, 0>(q, size_t(n), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const int t = int(it.get_global_linear_id());
        for (int c = 0; c < DIM; c += 64) { float* to = sum + size_t(t) * DIM + c; es::simd<float, 64> s = 0.0f; for (int w = 0; w < wins; w++) s += es::convert<float>(loadh<64>(a + (size_t(w) * PS + t) * DIM + c)); s *= factor; s += loadf<64>(to); es::block_store<float, 64>(to, s, es::properties{es::alignment<4>}); } });
}

class SeedEngine {
    static constexpr int LAYERS = 36, FF = 12288, ROOM = 8192, INPUT_ROW = 144;  // ROOM: tokens at once. INPUT_ROW: 33 numbers for each of 2 x 2 pixels, and zeros up to a multiple of 16
    struct Int8 { int8_t* w; float* s; }; struct Stream { Int8 qkv, o, up, down; float *up_bias, *turn; };  // turn: [8][DIM], see load()
    struct Layer { Stream s[2]; float* norms; bool bound; };  // picture, prompt
    // Which tokens stand in which window. Per batch of windows: rows, the picture's row of each token; slots, its place among the windows' places; where, the other way round.
    struct Batch { int wins, tokens; size_t slot, token; }; struct Plan { int size = 0, windows = 0; std::vector<Batch> batches; int *rows, *slots, *where, *counts; float* rope; };
public:
    SeedEngine(sycl::queue q, const std::string& path) : q_(std::move(q)), mem_(q_), f_(path) {
        if (!f_.find("blocks.35.mlp.txt.proj_out.weight") || f_.find("blocks.36.ada.vid.attn_gate") || !f_.find("positive_conditioning") || !f_.find("blocks.0.attn.proj_qkv.vid.weight_scale")) throw std::runtime_error(path + " is not a SeedVR2-7B model with int8 matrices");
        freq_ = vec("blocks.0.attn.rope.rope.freqs", 10); const auto e = embedding();
        // Three parts are read and put in order at a time, while one goes to the card.
        std::deque<std::future<Loaded>> ahead; int asked = 0; const auto next = [&] { while (asked < 2 * LAYERS && ahead.size() < 3) { const int n = asked++; ahead.push_back(std::async(std::launch::async, [this, n, &e] { return load("blocks." + std::to_string(n / 2) + ".", n % 2 ? "txt" : "vid", e); })); } Loaded r = ahead.front().get(); ahead.pop_front(); return r; };
        for (int i = 0; i < LAYERS; i++) { Layer l; const std::string b = "blocks." + std::to_string(i) + "."; std::vector<float> norms; float top[2] = {0, 0};
            for (int s = 0; s < 2; s++) { const std::string k = s ? "txt" : "vid"; l.s[s] = put(next()); int which = 0; for (const char* n : {"q", "k"}) { auto v = vec(b + "attn.norm_" + n + "." + k + ".weight", HD); std::vector<float> o(HD); for (int c = 0; c < HD; c++) { o[place(c)] = v[c] * (which ? 1.0f : 0.08838834764831845f); top[which] = std::max(top[which], std::fabs(v[c])); } norms.insert(norms.end(), o.begin(), o.end()); which++; } }
            l.norms = mem_.put<float>(norms); l.bound = double(top[0]) * top[1] * std::sqrt(double(HD)) < 60; layers_.push_back(l); }
        { const size_t K = 132; auto w = f_.floats("vid_in.proj.weight"); if (w.size() != K * DIM) throw std::runtime_error("vid_in.proj has an unexpected size"); std::vector<float> p(size_t(INPUT_ROW) * DIM, 0.0f); for (size_t n = 0; n < DIM; n++) std::copy_n(&w[n * K], K, &p[n * INPUT_ROW]); in_ = mem_.put<half>(pack_half(p.data(), DIM, INPUT_ROW, false)); in_bias_ = mem_.put<float>(vec("vid_in.proj.bias", DIM)); }
        { auto w = f_.floats("vid_out.proj.weight"); if (w.size() != size_t(64) * DIM) throw std::runtime_error("vid_out.proj has an unexpected size"); out_ = mem_.put<half>(pack_half(w.data(), 64, DIM, false)); out_bias_ = mem_.put<float>(vec("vid_out.proj.bias", 64)); }
        { const auto c = f_.floats("positive_conditioning"); if (c.size() % 5120 || c.size() / 5120 > PAD) throw std::runtime_error("positive_conditioning has an unexpected size"); words_ = int(c.size() / 5120); auto r = linear("txt_in", c, 5120, DIM); r.resize(size_t(PAD) * DIM, 0.0f); prompt_ = mem_.put<float>(r); }
        const size_t S = ROOM, D = DIM; y_ = mem_.dev<half>(S * FF); bytes_ = mem_.dev<int8_t>(S * FF); scale_ = mem_.dev<float>(S); qs_ = mem_.dev<half>(S * D); ks_ = mem_.dev<half>(S * D); vs_ = mem_.dev<bf16>(S * D); a_ = mem_.dev<half>(S * D); latent_ = mem_.dev<float>(S * 64);
        tx_ = mem_.dev<float>(PAD * D); ty_ = mem_.dev<half>(size_t(PAD) * FF); sum_ = mem_.dev<float>(PAD * D); ta_ = mem_.dev<half>(PAD * D); q_.wait_and_throw();
    }
    size_t vram() const { return mem_.used; }
    static constexpr size_t MOST = 87040;  // tokens, of 16 x 16 pixels each: more than 4096 x 4096 pixels, and still one block of video memory
    // low, noise: [16][h][w], both even. Returns the picture in the same form; empty if step(done, of) says no.
    std::vector<float> run(const float* low, const float* noise, int h, int w, const std::function<bool(int, int)>& step = {}) {
        const int R = h / 2, C = w / 2, P = R * C, S = (P + PAD - 1) / PAD * PAD; if (h < 2 || w < 2 || h % 2 || w % 2 || size_t(P) > MOST) throw std::runtime_error("the picture is too large to be enlarged in one piece");
        Memory m(q_); float* x = m.dev<float>(size_t(S) * DIM); const Plan plans[2] = {plan(m, R, C, false), plan(m, R, C, true)}; q_.fill(x, 0.0f, size_t(S) * DIM); q_.memcpy(tx_, prompt_, size_t(PAD) * DIM * 4);
        const size_t area = size_t(h) * w; std::vector<sycl::half> in(size_t(ROOM) * INPUT_ROW);
        for (int t0 = 0; t0 < S; t0 += ROOM) { const int T = std::min(ROOM, S - t0); std::fill(in.begin(), in.end(), sycl::half(0.0f));
            for (int t = t0; t < std::min(t0 + T, P); t++) for (int k = 0; k < 4; k++) { const size_t at = size_t(t / C * 2 + k / 2) * w + t % C * 2 + k % 2; sycl::half* o = &in[size_t(t - t0) * INPUT_ROW + k * 33]; for (int c = 0; c < 16; c++) { o[c] = noise[c * area + at]; o[16 + c] = low[c * area + at]; } o[32] = 1.0f; }
            q_.memcpy(a_, in.data(), size_t(T) * INPUT_ROW * 2).wait_and_throw(); dense<Out::Float>(q_, in_, in_bias_, a_, INPUT_ROW, DIM, T, x + size_t(t0) * DIM); }
        for (int i = 0; i < LAYERS; i++) { if (step && !step(i, LAYERS)) { q_.wait_and_throw(); return {}; } layer(layers_[i], plans[i % 2], x, S); q_.wait_and_throw(); }
        std::vector<float> out(area * 16), v(size_t(ROOM) * 64);
        for (int t0 = 0; t0 < S; t0 += ROOM) { const int T = std::min(ROOM, S - t0); to_half<false>(q_, x + size_t(t0) * DIM, nullptr, nullptr, DIM, T, a_); dense<Out::Float>(q_, out_, out_bias_, a_, DIM, 64, T, latent_); q_.memcpy(v.data(), latent_, size_t(T) * 64 * 4).wait_and_throw();
            for (int t = t0; t < std::min(t0 + T, P); t++) for (int k = 0; k < 4; k++) { const size_t at = size_t(t / C * 2 + k / 2) * w + t % C * 2 + k % 2; for (int c = 0; c < 16; c++) { const float r = v[size_t(t - t0) * 64 + k * 16 + c]; if (!std::isfinite(r)) throw std::runtime_error("the upscaler left the range of numbers"); out[c * area + at] = noise[c * area + at] - r; } } }
        q_.throw_asynchronous(); return out;
    }
private:
    void layer(const Layer& l, const Plan& p, float* x, int S) {
        const size_t D = DIM; const Stream &v = l.s[0], &t = l.s[1];
        quantize<DIM, true, float, true>(q_, tx_, t.turn, t.turn + D, PAD, bytes_, scale_); matrix<DIM, Tail::Store>(q_, t.qkv.w, t.qkv.s, 3 * DIM, bytes_, scale_, PAD, ty_); q_.fill(sum_, 0.0f, PAD * D);
        for (auto& b : p.batches) { const int T = (b.tokens + PAD - 1) / PAD * PAD;
            quantize<DIM, true, float, true>(q_, x, v.turn, v.turn + D, T, bytes_, scale_, p.rows + b.token); matrix<DIM, Tail::Store>(q_, v.qkv.w, v.qkv.s, 3 * DIM, bytes_, scale_, T, y_);
            window_heads(q_, y_, ty_, l.norms, p.rope + b.slot * HD, p.where + b.slot, p.size, b.wins, qs_, ks_, vs_); const int* n = p.counts + b.slot / p.size;
            if (l.bound) attention<true, true>(q_, qs_, ks_, vs_, 0, p.size, a_, nullptr, b.wins, n); else attention<false, true>(q_, qs_, ks_, vs_, 0, p.size, a_, nullptr, b.wins, n);
            add_windows(q_, a_, p.size, b.wins, words_, 1.0f / p.windows, sum_);
            quantize<DIM, false, half, true>(q_, a_, nullptr, nullptr, T, bytes_, scale_, p.slots + b.token); matrix<DIM, Tail::Join>(q_, v.o.w, v.o.s, DIM, bytes_, scale_, T, x, v.turn + 2 * D, nullptr, nullptr, 0, p.rows + b.token); }
        to_half<false>(q_, sum_, nullptr, nullptr, DIM, PAD, ta_); quantize<DIM, false, half, true>(q_, ta_, nullptr, nullptr, PAD, bytes_, scale_); matrix<DIM, Tail::Join>(q_, t.o.w, t.o.s, DIM, bytes_, scale_, PAD, tx_, t.turn + 2 * D);
        feed(t, tx_, PAD); for (int t0 = 0; t0 < S; t0 += ROOM) feed(v, x + size_t(t0) * D, std::min(ROOM, S - t0));
    }
    void feed(const Stream& s, float* x, int T) { const float* c = s.turn + 4 * DIM;
        quantize<DIM, true, float, true>(q_, x, c, c + DIM, T, bytes_, scale_); matrix<DIM, Tail::Gelu>(q_, s.up.w, s.up.s, FF, bytes_, scale_, T, y_, s.up_bias);
        quantize<FF, false, half, true>(q_, y_, nullptr, nullptr, T, bytes_, scale_); matrix<FF, Tail::Join>(q_, s.down.w, s.down.s, DIM, bytes_, scale_, T, x, c + 2 * DIM); }
    // The file turns channels 2 j and 2 j + 1 of a head together, the kernels j and 64 + j. Scores do not mind the order, so the weights' rows are put in ours.
    static int place(int c) { return c < 60 ? c / 2 + c % 2 * 64 : c < 94 ? c - 30 : c; }
    struct Loaded { Packed qkv, o, up, down; std::vector<float> up_bias, turn; };
    Loaded load(const std::string& b, const std::string& k, const std::vector<float>& e) const {
        const size_t D = DIM; Loaded s; const std::string q = b + "attn.proj_qkv." + k, o = b + "attn.proj_out." + k, m = b + "mlp." + k + ".proj_";
        { auto& t = f_.at(q + ".weight"); if (t.type != "I8" || t.dims != std::vector<uint64_t>{3 * D, D}) throw std::runtime_error(q + " has an unexpected size"); const auto w = f_.bytes(q + ".weight"); const auto c = vec(q + ".weight_scale", 3 * D); std::vector<int8_t> x(w.size()); std::vector<float> f(c.size());
          for (size_t r = 0; r < 3 * D; r++) { const size_t to = r < 2 * D ? r / HD * HD + place(int(r % HD)) : r; std::memcpy(&x[to * D], &w[r * D], D); f[to] = c[r]; } s.qkv = pack(x.data(), f.data(), 3 * D, D, false); }
        s.o = load_matrix(f_, o, D, D); s.up = load_matrix(f_, m + "in", FF, D); s.down = load_matrix(f_, m + "out", D, FF); s.up_bias = vec(m + "in.bias", FF);
        // For the attention and the feed-forward each: scale, shift, gate, gate * the last matrix's bias. The time's part, e, is shared by all blocks: [DIM][2][shift, scale, gate].
        std::vector<float> t(8 * D); int at = 0; for (const char* n : {"attn", "mlp"}) { const std::string a = b + "ada." + k + "." + n + "_"; const auto shift = vec(a + "shift", D), scale = vec(a + "scale", D), gate = vec(a + "gate", D), bias = vec((at ? m + "out" : o) + ".bias", D);
            for (size_t d = 0; d < D; d++) { const float *g = &e[d * 6 + at * 3]; float* c = &t[at * 4 * D + d]; c[0] = scale[d] + g[1]; c[D] = shift[d] + g[0]; c[2 * D] = gate[d] + g[2]; c[3 * D] = c[2 * D] * bias[d]; } at++; }
        s.turn = std::move(t); return s;
    }
    Stream put(const Loaded& l) { return {put(l.qkv), put(l.o), put(l.up), put(l.down), mem_.put<float>(l.up_bias), mem_.put<float>(l.turn)}; }
    Int8 put(const Packed& p) { return {mem_.put<int8_t>(p.w), mem_.put<float>(p.scale)}; }
    std::vector<float> vec(const std::string& n, size_t size) const { auto v = f_.floats(n); if (v.size() != size) throw std::runtime_error(n + " has an unexpected size"); return v; }
    // The few matrices that run once per model are done here, on the processor. x: [rows][K]
    std::vector<float> linear(const std::string& n, const std::vector<float>& x, size_t K, size_t N) const {
        const auto w = vec(n + ".weight", N * K), b = vec(n + ".bias", N); const size_t T = x.size() / K; std::vector<float> y(T * N);
        spread(N, [&](size_t r) { for (size_t t = 0; t < T; t++) { float s = b[r]; const float *a = &w[r * K], *c = &x[t * K]; for (size_t k = 0; k < K; k++) s += a[k] * c[k]; y[t * N + r] = s; } }); return y;
    }
    // What time 1000 (all noise), the only one, adds to every block's shifts, scales and gates.
    std::vector<float> embedding() const {
        std::vector<float> x(256); for (int j = 0; j < 128; j++) { const double a = 1000.0 * std::pow(10000.0, -j / 128.0); x[j] = float(std::sin(a)); x[128 + j] = float(std::cos(a)); }
        auto silu = [](std::vector<float> v) { for (auto& f : v) f /= 1.0f + std::exp(-f); return v; };
        return linear("emb_in.proj_out", silu(linear("emb_in.proj_hid", silu(linear("emb_in.proj_in", x, 256, DIM)), DIM, DIM)), DIM, 6 * DIM);
    }
    static std::vector<std::pair<int, int>> cuts(int n, int size, bool shifted) {
        const double d = shifted && size < n ? 0.5 : 0.0; const int k = int(std::ceil((n - d) / size)) + (d > 0); std::vector<std::pair<int, int>> c;
        for (int i = 0; i < k; i++) { const int a = std::max(int((i - d) * size), 0), b = std::min(int((i - d + 1) * size), n); if (b > a) c.push_back({a, b}); } return c;
    }
    Plan plan(Memory& m, int R, int C, bool shifted) const {
        const double s = std::sqrt(45.0 * 80.0 / (double(R) * C)); const auto part = [&](int n) { return std::max(1, int(std::ceil(std::nearbyint(n * s) / 3))); }; const auto cy = cuts(R, part(R), shifted), cx = cuts(C, part(C), shifted);
        int most = 0; for (auto& y : cy) for (auto& x : cx) most = std::max(most, (y.second - y.first) * (x.second - x.first)); Plan p; p.size = (most + words_ + PAD - 1) / PAD * PAD; p.windows = int(cy.size() * cx.size()); if (p.size > ROOM) throw std::runtime_error("a window of this picture is too large");
        std::vector<int> rows, slots, where, counts; std::vector<float> rope; int wins = 0, tokens = 0; const auto close = [&] { if (!wins) return; while (rows.size() % PAD) { rows.push_back(-1); slots.push_back(-1); } p.batches.push_back({wins, tokens, where.size() - size_t(wins) * p.size, rows.size() - size_t(tokens + PAD - 1) / PAD * PAD}); wins = tokens = 0; };
        for (auto& x : cx) for (auto& y : cy) { if ((wins + 1) * p.size > ROOM) close(); const int H = y.second - y.first, W = x.second - x.first; const size_t w0 = where.size(), r0 = rope.size(); where.resize(w0 + p.size, -1); rope.resize(r0 + size_t(p.size) * HD, 0.0f); for (int i = 0; i < p.size; i++) std::fill_n(&rope[r0 + size_t(i) * HD], 64, 1.0f);
            for (int i = 0; i < words_; i++) where[w0 + i] = -2 - i;
            for (int t = 0; t < H * W; t++) { const int slot = wins * p.size + words_ + t; where[w0 + words_ + t] = tokens++; rows.push_back((y.first + t / W) * C + x.first + t % W); slots.push_back(slot);
                const double at[3] = {-1.0, H > 1 ? -1.0 + 2.0 * (t / W) / (H - 1) : -1.0, W > 1 ? -1.0 + 2.0 * (t % W) / (W - 1) : -1.0}; float* o = &rope[r0 + size_t(words_ + t) * HD]; for (int j = 0; j < 30; j++) { const double a = at[j / 10] * freq_[j % 10]; o[j] = float(std::cos(a)); o[64 + j] = float(std::sin(a)); } }
            counts.push_back(words_ + H * W); wins++; }
        close(); p.rows = m.put<int>(rows); p.slots = m.put<int>(slots); p.where = m.put<int>(where); p.counts = m.put<int>(counts); p.rope = m.put<float>(rope); return p;
    }
    sycl::queue q_; Memory mem_; SafeTensors f_; std::vector<Layer> layers_; std::vector<float> freq_; int words_ = 0; half *in_, *out_, *y_, *qs_, *ks_, *a_, *ty_, *ta_; float *in_bias_, *out_bias_, *prompt_, *scale_, *latent_, *tx_, *sum_; bf16* vs_; int8_t* bytes_;
};
} // namespace b4a::moss
