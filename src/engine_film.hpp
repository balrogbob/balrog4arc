// The frames between two frames of a video: FILM, a pyramid of convolutions that finds out where everything moves, bends both frames towards the moment in between and paints one from the two. 34 million parameters in fp16.
// Follows google-research/frame-interpolation (Apache-2.0), and for the names in the file the PyTorch version dajes/frame-interpolation-pytorch (Apache-2.0); the code is our own.
//
// Everything is a table of rows, [y * w + x][channel], in fp16, as in engine_cutout.hpp. Three colours and two flows take 16 channels each, the rest stays empty. Flows themselves are floats: half a pixel counts.
#pragma once
#include "engine_cutout.hpp"

namespace b4a::film {
using namespace b4a::moss; using cutout::Field; using pixal::store16;
struct Flow { float* p = nullptr; int h = 0, w = 0; size_t rows() const { return size_t(h) * w; } };  // [pixel][to the right, down], in pixels of its own size

// Pixels of four bytes, [h][w], to three channels from 0 to 1; what is missing to the right and below repeats the edge.
inline sycl::event open(sycl::queue& q, const uint32_t* in, int h, int w, Field b) {
    return launch<1, 0>(q, b.rows(), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const int t = int(it.get_global_linear_id()), y = t / b.w, x = t % b.w; es::simd<uint32_t, 1> v = es::block_load<uint32_t, 1>(in + size_t(y < h ? y : h - 1) * w + (x < w ? x : w - 1), es::properties{es::alignment<4>});
        es::simd<float, 16> z = 0.0f; es::simd<uint8_t, 4> c = v.template bit_cast_view<uint8_t>(); es::simd<float, 4> f = es::convert<float>(c); z.template select<3, 1>(0) = f.template select<3, 1>(0) * (1.0f / 255.0f); store16(b.p + size_t(t) * 16, es::convert<half>(z)); });
}
inline sycl::event close(sycl::queue& q, Field a, int h, int w, uint32_t* out) {
    return launch<1, 0>(q, size_t(h) * w, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const int t = int(it.get_global_linear_id()); es::simd<float, 16> f = es::convert<float>(loadh<16>(a.p + (size_t(t / w) * a.w + t % w) * a.c)); f = es::max(es::min(f, es::simd<float, 16>(1.0f)), es::simd<float, 16>(0.0f)) * 255.0f + 0.5f;
        es::simd<uint32_t, 16> n = es::convert<uint32_t>(f); es::simd<uint32_t, 1> v = n.template select<1, 1>(0) | (n.template select<1, 1>(1) << 8) | (n.template select<1, 1>(2) << 16); es::block_store<uint32_t, 1>(out + t, v, es::properties{es::alignment<4>}); });
}
// Each pixel the mean of four.
inline sycl::event pool(sycl::queue& q, Field a, Field b) {
    return launch<1, 0>(q, b.rows(), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const int t = int(it.get_global_linear_id()); const half *p = a.p + (size_t(t / b.w * 2) * a.w + t % b.w * 2) * a.c, *n = p + size_t(a.w) * a.c; for (int c = 0; c < a.c; c += 16) { es::simd<float, 16> s = es::convert<float>(loadh<16>(p + c)); s += es::convert<float>(loadh<16>(p + a.c + c)); s += es::convert<float>(loadh<16>(n + c)); s += es::convert<float>(loadh<16>(n + a.c + c)); store16(b.p + size_t(t) * b.c + c, es::convert<half>(es::simd<float, 16>(s * 0.25f))); } });
}
inline sycl::event leaky(sycl::queue& q, half* a, size_t n) { return launch<1, 0>(q, n / 64, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { half* p = a + it.get_global_linear_id() * 64; es::simd<float, 64> v = es::convert<float>(loadh<64>(p)); es::simd<float, 64> low = v * 0.2f; storeh64(p, es::convert<half>(es::simd<float, 64>(es::max(v, low)))); }); }
// a's channels into b's from `first` on.
inline sycl::event lay(sycl::queue& q, Field a, Field b, int first) { return launch<1, 0>(q, a.rows(), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const size_t t = it.get_global_linear_id(); int c = 0; for (; c + 64 <= a.c; c += 64) storeh64(b.p + t * b.c + first + c, loadh<64>(a.p + t * a.c + c)); for (; c < a.c; c += 16) store16(b.p + t * b.c + first + c, loadh<16>(a.p + t * a.c + c)); }); }
// Rows t0 to t0 + T of what a convolution of K x K sees, zeros outside. K = 3 looks to all sides; K = 2 to the right and down, at `a` made twice as large, each pixel four times.
template <int K> sycl::event gather(sycl::queue& q, Field a, size_t t0, int T, half* out) {
    return launch<1, 0>(q, size_t(T), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { constexpr int UP = K == 2 ? 2 : 1, BACK = K == 3 ? 1 : 0; const int H = a.h * UP, W = a.w * UP, C = a.c; const size_t i = it.get_global_linear_id(), t = t0 + i; const int y = int(t / W), x = int(t % W);
        for (int k = 0; k < K * K; k++) { half* to = out + (i * K * K + k) * C; const int v = y + k / K - BACK, u = x + k % K - BACK; const bool in = v >= 0 && v < H && u >= 0 && u < W; const half* p = a.p + (in ? (size_t(v / UP) * a.w + u / UP) * C : 0); int c = 0;
            for (; c + 64 <= C; c += 64) { es::simd<half, 64> z = 0; if (in) z = loadh<64>(p + c); storeh64(to + c, z); } for (; c < C; c += 16) { es::simd<half, 16> z = 0; if (in) z = loadh<16>(p + c); store16(to + c, z); } } });
}
// b: a flow made twice as large, and its pixels are twice as many, too.
inline sycl::event grow(sycl::queue& q, Flow a, Flow b) {
    return launch<1, 0>(q, b.rows(), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const int t = int(it.get_global_linear_id()), y = t / b.w, x = t % b.w; const int y0 = y & 1 ? y / 2 : y / 2 - 1, x0 = x & 1 ? x / 2 : x / 2 - 1; const float fy = y & 1 ? 0.25f : 0.75f, fx = x & 1 ? 0.25f : 0.75f;
        const int ya = y0 < 0 ? 0 : y0, yb = y0 + 1 < a.h ? y0 + 1 : a.h - 1, xa = x0 < 0 ? 0 : x0, xb = x0 + 1 < a.w ? x0 + 1 : a.w - 1; const auto at = [&](int i, int j) SYCL_ESIMD_FUNCTION { return loadf<2>(a.p + (size_t(i) * a.w + j) * 2); };
        es::simd<float, 2> s = (at(ya, xa) * (1 - fx) + at(ya, xb) * fx) * (1 - fy) + (at(yb, xa) * (1 - fx) + at(yb, xb) * fx) * fy; es::block_store<float, 2>(b.p + size_t(t) * 2, es::simd<float, 2>(s * 2.0f), es::properties{es::alignment<4>}); });
}
// The flow plus the first two channels of what was found to be missing.
inline sycl::event mend(sycl::queue& q, Field a, Flow b, bool fresh) { return launch<1, 0>(q, b.rows(), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const size_t t = it.get_global_linear_id(); es::simd<float, 16> v = es::convert<float>(loadh<16>(a.p + t * a.c)); es::simd<float, 2> s = v.template select<2, 1>(0); if (!fresh) s += loadf<2>(b.p + t * 2); es::block_store<float, 2>(b.p + t * 2, s, es::properties{es::alignment<4>}); }); }
inline sycl::event note(sycl::queue& q, Flow a, float ka, Flow b, float kb, Field to, int first) { return launch<1, 0>(q, a.rows(), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const size_t t = it.get_global_linear_id(); es::simd<float, 16> v = 0.0f; v.template select<2, 1>(0) = loadf<2>(a.p + t * 2) * ka; v.template select<2, 1>(2) = loadf<2>(b.p + t * 2) * kb; store16(to.p + t * to.c + first, es::convert<half>(v)); }); }
// b's channels from `first` on: what stands in `a` where the flow, times k, points to; beyond the edge, the edge.
inline sycl::event bend(sycl::queue& q, Field a, Flow f, float k, Field b, int first) {
    return launch<1, 0>(q, a.rows(), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const int t = int(it.get_global_linear_id()); es::simd<float, 2> v = loadf<2>(f.p + size_t(t) * 2) * k; v[0] += float(t % a.w); v[1] += float(t / a.w); es::simd<float, 2> top; top[0] = float(a.w - 1); top[1] = float(a.h - 1); v = es::max(es::min(v, top), es::simd<float, 2>(0.0f));
        es::simd<float, 2> low = es::rndd<float, 2>(v), part = v - low; es::simd<int, 2> n = es::convert<int>(low); const int x0 = n[0], y0 = n[1], x1 = x0 + 1 < a.w ? x0 + 1 : x0, y1 = y0 + 1 < a.h ? y0 + 1 : y0; const float fx = part[0], fy = part[1], A = (1 - fx) * (1 - fy), B = fx * (1 - fy), C = (1 - fx) * fy, D = fx * fy;
        const half *pa = a.p + (size_t(y0) * a.w + x0) * a.c, *pb = a.p + (size_t(y0) * a.w + x1) * a.c, *pc = a.p + (size_t(y1) * a.w + x0) * a.c, *pd = a.p + (size_t(y1) * a.w + x1) * a.c; half* to = b.p + size_t(t) * b.c + first; int c = 0;
        for (; c + 64 <= a.c; c += 64) { es::simd<float, 64> s = es::convert<float>(loadh<64>(pa + c)) * A; s += es::convert<float>(loadh<64>(pb + c)) * B; s += es::convert<float>(loadh<64>(pc + c)) * C; s += es::convert<float>(loadh<64>(pd + c)) * D; storeh64(to + c, es::convert<half>(s)); }
        for (; c < a.c; c += 16) { es::simd<float, 16> s = es::convert<float>(loadh<16>(pa + c)) * A; s += es::convert<float>(loadh<16>(pb + c)) * B; s += es::convert<float>(loadh<16>(pc + c)) * C; s += es::convert<float>(loadh<16>(pd + c)) * D; store16(to + c, es::convert<half>(s)); } });
}

class Film {
    static constexpr int LEVELS = 7, FUSED = 5, SUBS = 4, UNIT = 64, CHUNK = 16384; static constexpr size_t ROOM = size_t(48) << 20;
    struct Conv { half* w = nullptr; float* b = nullptr; int K = 0, N = 0, side = 1; };
    struct Look { Field picture[LEVELS], seen[LEVELS]; };
public:
    Film(sycl::queue q, const std::string& path) : q_(std::move(q)), mem_(q_), f_(path) {
        if (!f_.find("extract.extract_sublevels.convs.3.1.conv.weight") || !f_.find("predict_flow._predictors.2._convs.4.conv.weight") || !f_.find("fuse.output_conv.weight")) throw std::runtime_error(path + " is not FILM (film_net_fp16)");
        for (int i = 0; i < SUBS; i++) for (int k = 0; k < 2; k++) see_[i][k] = conv("extract.extract_sublevels.convs." + std::to_string(i) + "." + std::to_string(k) + ".conv", {k ? 64 << i : i ? 32 << i : 3}, 3);
        for (int i = 0; i < SUBS; i++) for (int k = 0; k < 5; k++) { const int wide = 32 << i; flow_[i][k] = conv((i == 3 ? std::string("predict_flow._predictor") : "predict_flow._predictors." + std::to_string(2 - i)) + "._convs." + std::to_string(k) + ".conv", {k == 0 ? 2 * channels(i) : k < 4 ? wide : wide / 2}, k < 3 ? 3 : 1); }
        for (int i = 0; i < FUSED - 1; i++) { const std::string n = "fuse.convs." + std::to_string(FUSED - 2 - i) + "."; const int wide = net(i); fuse_[i][0] = conv(n + "0.conv", i == FUSED - 2 ? std::vector<int>{3, channels(4), 3, channels(4), 4} : std::vector<int>{net(i + 1)}, 2); fuse_[i][1] = conv(n + "1.conv", {3, channels(i), 3, channels(i), 4, wide}, 3); fuse_[i][2] = conv(n + "2.conv", {wide}, 3); }
        last_ = conv("fuse.output_conv", {64}, 1); room_ = mem_.dev<half>(ROOM);
    }
    size_t vram() const { return mem_.used + (at_ ? at_->used : 0); }
    static size_t need(int h, int w) { return size_t(up64(h)) * up64(w) * 1800 + (size_t(200) << 20); }  // bytes of video memory for frames of this size, roughly
    // The next frame of the video, [h][w][3]. The one before it becomes the left one.
    void next(const uint8_t* rgb, int h, int w) {
        if (h < 16 || w < 16 || h > 4096 || w > 4096) throw std::runtime_error("frames of this size cannot be filled in"); if (!at_ || h != h_ || w != w_) settle(h, w); std::swap(look_[0], look_[1]); moved_ = false; if (had_ < 2) had_++;
        std::vector<uint32_t> in(size_t(h) * w); spread(h, [&](size_t y) { for (size_t i = y * w; i < (y + 1) * w; i++) in[i] = uint32_t(rgb[i * 3]) | uint32_t(rgb[i * 3 + 1]) << 8 | uint32_t(rgb[i * 3 + 2]) << 16; }); q_.memcpy(bytes_, in.data(), in.size() * 4).wait_and_throw(); read(look_[1]); q_.wait_and_throw();
    }
    void forget() { had_ = 0; }                   // the next frame has none before it
    void release() { at_.reset(); had_ = 0; }     // gives back the memory for the frames
    // The picture at t, 0 to 1, between the last two frames.
    std::vector<uint8_t> between(float t) {
        if (had_ < 2) throw std::runtime_error("two frames are needed"); if (!moved_) { move(look_[0], look_[1], there_); move(look_[1], look_[0], back_); moved_ = true; }
        Field top; for (int i = FUSED - 1; i >= 0; i--) { Field all = all_[i]; const Look &a = look_[0], &b = look_[1]; const int c = channels(i); bend(q_, a.picture[i], back_[i], t, all, 0); bend(q_, a.seen[i], back_[i], t, all, 16); bend(q_, b.picture[i], there_[i], 1 - t, all, 16 + c); bend(q_, b.seen[i], there_[i], 1 - t, all, 32 + c); note(q_, back_[i], t, there_[i], 1 - t, all, 32 + 2 * c);
            if (i < FUSED - 1) { const Field n = net_[i][0], m = net_[i][1]; convolve(fuse_[i][0], top, n); lay(q_, n, all, 48 + 2 * c); convolve(fuse_[i][1], all, n, true); convolve(fuse_[i][2], n, m, true); top = m; } else top = all; }
        convolve(last_, top, end_); close(q_, end_, h_, w_, bytes_); std::vector<uint32_t> o(size_t(h_) * w_); q_.memcpy(o.data(), bytes_, o.size() * 4).wait_and_throw(); std::vector<uint8_t> rgb(o.size() * 3); spread(h_, [&](size_t y) { for (size_t i = y * w_; i < (y + 1) * w_; i++) for (int c = 0; c < 3; c++) rgb[i * 3 + c] = uint8_t(o[i] >> (8 * c)); }); return rgb;
    }
    std::vector<float> flow(bool back) { std::vector<float> v(there_[0].rows() * 2); q_.memcpy(v.data(), (back ? back_ : there_)[0].p, v.size() * 4).wait_and_throw(); return v; }  // for tests
private:
    static int up16(int n) { return (n + 15) / 16 * 16; } static int up64(int n) { return (n + UNIT - 1) / UNIT * UNIT; }
    static int channels(int level) { int c = 0; for (int i = 0; i <= std::min(level, SUBS - 1); i++) c += 64 << i; return c; }
    static int net(int level) { return 64 << std::min(level, 3); }
    Field make(int h, int w, int c) { Field f{nullptr, h, w, c}; f.p = at_->dev<half>((f.rows() + 15) / 16 * 16 * c); return f; }
    void settle(int h, int w) {
        at_.reset(); at_ = std::make_unique<Memory>(q_); h_ = h; w_ = w; had_ = 0; bytes_ = at_->dev<uint32_t>(size_t(h) * w); const int H = up64(h), W = up64(w);
        for (int i = 0; i < LEVELS; i++) { const int y = H >> i, x = W >> i; for (Look& l : look_) { l.picture[i] = make(y, x, 16); l.seen[i] = make(y, x, channels(i)); } for (auto* f : {there_, back_}) f[i] = Flow{at_->dev<float>(size_t(y) * x * 2), y, x}; }
        for (int i = 0; i < FUSED; i++) { const int y = H >> i, x = W >> i; all_[i] = make(y, x, 48 + 2 * channels(i) + (i < FUSED - 1 ? net(i) : 0)); if (i < FUSED - 1) for (Field& f : net_[i]) f = make(y, x, net(i)); } end_ = make(H, W, 16);
        most_ = 0; for (int i = 0; i < LEVELS; i++) most_ = std::max(most_, (size_t(H >> i) * (W >> i) + 15) / 16 * 16 * 2 * channels(i)); pair_ = at_->dev<half>(most_); for (half*& p : work_) p = at_->dev<half>((size_t(H) * W + 15) / 16 * 16 * 64);
    }
    Field on(half* p, int h, int w, int c) { return Field{p, h, w, c}; }
    void read(Look& l) {
        open(q_, bytes_, h_, w_, l.picture[0]); for (int i = 1; i < LEVELS; i++) pool(q_, l.picture[i - 1], l.picture[i]);
        for (int i = 0; i < LEVELS; i++) { Field x = l.picture[i]; for (int j = 0, first = 0; j < SUBS && i + j < LEVELS; first += 64 << j, j++) { if (j) { Field p = on(work_[1], x.h / 2, x.w / 2, x.c); pool(q_, x, p); x = p; } Field a = on(work_[0], x.h, x.w, 64 << j), b = on(work_[1], x.h, x.w, 64 << j); convolve(see_[j][0], x, a, true); convolve(see_[j][1], a, b, true); lay(q_, b, l.seen[i + j], first); x = b; std::swap(work_[0], work_[1]); } }
    }
    void move(const Look& a, const Look& b, Flow* f) {
        for (int i = LEVELS - 1; i >= 0; i--) { const int c = channels(i), k = std::min(i, 3), h = f[i].h, w = f[i].w; Field two = on(pair_, h, w, 2 * c); lay(q_, a.seen[i], two, 0); if (i == LEVELS - 1) lay(q_, b.seen[i], two, c); else { grow(q_, f[i + 1], f[i]); bend(q_, b.seen[i], f[i], 1.0f, two, c); }
            Field x = two; for (int n = 0; n < 5; n++) { Field y = on(work_[n & 1], h, w, flow_[k][n].N); convolve(flow_[k][n], x, y, n < 4); x = y; } mend(q_, x, f[i], i == LEVELS - 1); }
    }
    // in: the input's channels in groups, each of which takes a multiple of 16 in our rows.
    Conv conv(const std::string& n, const std::vector<int>& in, int side) {
        const auto d = f_.at(n + ".weight").dims; const auto w = f_.floats(n + ".weight"); auto b = f_.floats(n + ".bias"); std::vector<int> at; int wide = 0; for (int g : in) { for (int i = 0; i < g; i++) at.push_back(wide + i); wide += up16(g); } const size_t N = d.at(0), C = at.size(), P = size_t(side) * side, rows = up16(int(N)); if (d.at(1) != C || d.at(2) != size_t(side) || d.at(3) != size_t(side) || b.size() != N) throw std::runtime_error(n + " has an unexpected size");
        std::vector<float> z(rows * P * wide, 0.0f); for (size_t i = 0; i < N; i++) for (size_t c = 0; c < C; c++) for (size_t s = 0; s < P; s++) z[(i * P + s) * wide + at[c]] = w[(i * C + c) * P + s]; b.resize((rows + 31) / 32 * 32, 0.0f); return {mem_.put<half>(pack_half(z.data(), rows, P * wide, false)), mem_.put<float>(b), int(P * wide), int(rows), side};
    }
    void convolve(const Conv& c, Field a, Field b, bool bent = false) {
        const int up = c.side == 2 ? 2 : 1; if (a.c * c.side * c.side != c.K || b.c != c.N || a.h * up != b.h || a.w * up != b.w) throw std::runtime_error("a convolution of FILM does not fit"); const size_t all = (b.rows() + 15) / 16 * 16, step = c.side == 1 ? CHUNK : std::min<size_t>(CHUNK, ROOM / c.K / 16 * 16);
        for (size_t t = 0; t < all; t += step) { const int T = int(std::min(step, all - t)); const half* x = a.p + t * a.c; if (c.side == 3) { gather<3>(q_, a, t, T, room_); x = room_; } else if (c.side == 2) { gather<2>(q_, a, t, T, room_); x = room_; } dense<Out::Half>(q_, c.w, c.b, x, c.K, c.N, T, b.p + t * c.N); }
        if (bent) leaky(q_, b.p, all * b.c);
    }
    sycl::queue q_; Memory mem_; SafeTensors f_; Conv see_[SUBS][2], flow_[SUBS][5], fuse_[FUSED - 1][3], last_; half* room_ = nullptr; std::unique_ptr<Memory> at_; int h_ = 0, w_ = 0, had_ = 0; bool moved_ = false; size_t most_ = 0; uint32_t* bytes_ = nullptr; Look look_[2]; Flow there_[LEVELS], back_[LEVELS]; Field all_[FUSED], net_[FUSED - 1][2], end_; half *pair_ = nullptr, *work_[2]{};
};
} // namespace b4a::film
