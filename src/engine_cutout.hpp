// Cuts the object of a picture out of its background: BiRefNet, a Swin-L that reads the picture at two sizes and a decoder with deformable convolutions, 220 million parameters in all.
// Follows ZhengPeng7/BiRefNet (MIT) and, for the names in the file, ComfyUI's version of it; the backbone is microsoft/Swin-Transformer's (MIT). The code is our own.
//
// Everything is a table of rows, [y * w + x][channel], in fp16. A convolution first collects the places around each pixel into one long row, moved by the offsets if it is a deformable one, and
// is then a matrix product like any other. Batch norms are part of the matrices before them.
#pragma once
#include "engine_pixal.hpp"

namespace b4a::cutout {
using namespace b4a::moss; using pixal::store16; using pixal::gelu; using pixal::loadi;
constexpr int SIDE = 1024, WIN = 12, KEYS = WIN * WIN, HEAD = 32, CHUNK = 16384;  // the pictures' size, the attention's windows, channels of a head, rows of one launch
struct Field { half* p = nullptr; int h = 0, w = 0, c = 0; size_t rows() const { return size_t(h) * w; } };

// Layer norm of the running sum, as fp16. C is a multiple of 64.
inline sycl::event norm(sycl::queue& q, const float* x, const float* mul, const float* add, int C, size_t T, half* out) {
    return launch<1, 0>(q, T, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const size_t t = it.get_global_linear_id(); const float* X = x + t * C; es::simd<float, 64> s = 0.0f, d = 0.0f; for (int c = 0; c < C; c += 64) s += loadf<64>(X + c); const float mean = es::reduce<float>(s, std::plus<>()) / C;
        for (int c = 0; c < C; c += 64) { es::simd<float, 64> v = loadf<64>(X + c) - mean; d += v * v; } es::simd<float, 1> m = es::reduce<float>(d, std::plus<>()) / C + 1e-5f; m = es::rsqrt(m); const float r = m[0];
        for (int c = 0; c < C; c += 64) { es::simd<float, 64> v = (loadf<64>(X + c) - mean) * r * loadf<64>(mul + c) + loadf<64>(add + c); storeh64(out + t * C + c, es::convert<half>(v)); } });
}
// Attention within windows of 12 x 12. y: [row][q, k, v]; who: [window][144] its rows, `rows` and beyond being places outside the picture, which take part but get no answer;
// part: [window][144], rows of different parts of a shifted window do not see each other; bias: [head][18][key][8 queries].
inline sycl::event windows(sycl::queue& q, const half* y, const int* who, const int* part, const float* bias, int wins, int H, int rows, half* out) {
    const int C = H * HEAD; const float scale = 1.0f / std::sqrt(float(HEAD));
    return launch<1, 0>(q, size_t(wins) * H * (KEYS / 8), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const int id = int(it.get_global_linear_id()), g = id % (KEYS / 8), h = id / (KEYS / 8) % H, w = id / (KEYS / 8) / H; const int *W = who + size_t(w) * KEYS, *P = part + size_t(w) * KEYS; const float* B = bias + (size_t(h) * (KEYS / 8) + g) * KEYS * 8;
        es::simd<int, 8> mine = es::block_load<int, 8>(W + g * 8, es::properties{es::alignment<4>}), side = es::block_load<int, 8>(P + g * 8, es::properties{es::alignment<4>}); es::simd<float, HEAD * 8> Q;  // [channel][query]
#pragma unroll
        for (int r = 0; r < 8; r++) { const int at = mine[r]; Q.template select<HEAD, 8>(r) = es::convert<float>(loadh<HEAD>(y + size_t(at) * 3 * C + h * HEAD)) * scale; }
        const auto score = [&](int k, int at) SYCL_ESIMD_FUNCTION { es::simd<float, HEAD> K = es::convert<float>(loadh<HEAD>(y + size_t(at) * 3 * C + C + h * HEAD)); es::simd<float, 8> s = loadf<8>(B + k * 8); const int other = es::block_load<int, 1>(P + k, es::properties{es::alignment<4>})[0]; s.merge(es::simd<float, 8>(s - 100.0f), side != other);
#pragma unroll
            for (int c = 0; c < HEAD; c++) { const float f = K[c]; s += Q.template select<8, 1>(c * 8) * f; } return s; };
        es::simd<float, 8> top = -1e30f; for (int k = 0; k < KEYS; k++) top = es::max(top, es::simd<float, 8>(score(k, es::block_load<int, 1>(W + k, es::properties{es::alignment<4>})[0])));
        es::simd<float, 8> all = 0.0f; es::simd<float, HEAD * 8> sum = 0.0f;
        for (int k = 0; k < KEYS; k++) { const int at = es::block_load<int, 1>(W + k, es::properties{es::alignment<4>})[0]; es::simd<float, 8> e = es::exp(es::max(es::simd<float, 8>(score(k, at) - top), es::simd<float, 8>(-80.0f))); all += e; es::simd<float, HEAD> V = es::convert<float>(loadh<HEAD>(y + size_t(at) * 3 * C + 2 * C + h * HEAD));
#pragma unroll
            for (int c = 0; c < HEAD; c++) { const float f = V[c]; sum.template select<8, 1>(c * 8) += e * f; } }
        all = es::inv(all);
#pragma unroll
        for (int r = 0; r < 8; r++) { const int at = mine[r]; const float f = all[r]; if (at < rows) { es::simd<half, HEAD> o = es::convert<half>(es::simd<float, HEAD>(sum.template select<HEAD, 8>(r) * f)); store16(out + size_t(at) * C + h * HEAD, o.template select<16, 1>(0)); store16(out + size_t(at) * C + h * HEAD + 16, o.template select<16, 1>(16)); } } });
}
// Four neighbours become one row of four times the channels: (0, 0), (1, 0), (0, 1), (1, 1) as (row, column).
inline sycl::event merge(sycl::queue& q, const float* x, int h, int w, int C, float* out) {
    return launch<1, 0>(q, size_t(h / 2) * (w / 2), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const int t = int(it.get_global_linear_id()), y = t / (w / 2) * 2, a = t % (w / 2) * 2;
        for (int k = 0; k < 4; k++) { const float* from = x + (size_t(y + (k & 1)) * w + a + (k >> 1)) * C; for (int c = 0; c < C; c += 64) es::block_store<float, 64>(out + (size_t(t) * 4 + k) * C + c, loadf<64>(from + c), es::properties{es::alignment<4>}); } });
}
// Rows t0 to t0 + T of what a convolution of K x K sees: [row][place][channel], zeros outside. move: [row][S], for each place how far down and to the right it looks, then for each place how much it counts, before the sigmoid.
template <bool MOVED> sycl::event collect(sycl::queue& q, Field a, int K, size_t t0, int T, const half* move, int S, half* out) {
    const half* p = a.p; const int H = a.h, W = a.w, C = a.c;
    return launch<1, 0>(q, size_t(T), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const size_t i = it.get_global_linear_id(), t = t0 + i; const int y = int(t / W), x = int(t % W);
        for (int k = 0; k < K * K; k++) { half* to = out + (i * K * K + k) * C; const int v = y + k / K - K / 2, u = x + k % K - K / 2;
            if constexpr (!MOVED) { const bool in = v >= 0 && v < H && u >= 0 && u < W; for (int c = 0; c < C; c += 16) { es::simd<half, 16> z = 0; if (in) z = loadh<16>(p + (size_t(v) * W + u) * C + c); store16(to + c, z); } }
            else { const auto one = [&](int n) SYCL_ESIMD_FUNCTION { es::simd<uint32_t, 1> r = es::block_load<uint32_t, 1>(reinterpret_cast<const uint32_t*>(move + t * S + (n & ~1)), es::properties{es::alignment<4>}); es::simd<half, 2> b = r.template bit_cast_view<half>(); es::simd<float, 2> f = es::convert<float>(b); const float o = f[n & 1]; return o; };
                float dy = one(2 * k), dx = one(2 * k + 1); es::simd<float, 1> m = es::max(es::min(es::simd<float, 1>(-one(2 * K * K + k)), es::simd<float, 1>(80.0f)), es::simd<float, 1>(-80.0f)); m = es::exp(m) + 1.0f; m = es::inv(m) * 2.0f; const float share = m[0];
                es::simd<float, 2> f; f[0] = v + dy; f[1] = u + dx; f = es::max(es::min(f, es::simd<float, 2>(4096.0f)), es::simd<float, 2>(-4096.0f)); es::simd<float, 2> low = es::rndd<float, 2>(f), part = f - low; es::simd<int, 2> b = es::convert<int>(low); const int y0 = b[0], x0 = b[1]; const float fy = part[0], fx = part[1];
                es::simd<float, 64> sum = 0.0f;  // C is 64 here
#pragma unroll
                for (int n = 0; n < 4; n++) { const int v2 = y0 + (n >> 1), u2 = x0 + (n & 1); if (v2 >= 0 && v2 < H && u2 >= 0 && u2 < W) { const float g = ((n >> 1) ? fy : 1.0f - fy) * ((n & 1) ? fx : 1.0f - fx) * share; sum += es::convert<float>(loadh<64>(p + (size_t(v2) * W + u2) * 64)) * g; } }
                storeh64(to, es::convert<half>(sum)); } } });
}
// b = a at b's size, its corners on b's corners; written to b's channels from `first` on, or added to them.
template <bool ADD> sycl::event resize(sycl::queue& q, Field a, Field b, int first = 0) {
    return launch<1, 0>(q, b.rows(), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const int t = int(it.get_global_linear_id()), y = t / b.w, x = t % b.w; half* to = b.p + size_t(t) * b.c + first; const bool same = a.h == b.h && a.w == b.w;
        const float v = same ? float(y) : float(y) * (a.h - 1) / (b.h - 1), u = same ? float(x) : float(x) * (a.w - 1) / (b.w - 1); int y0 = int(v), x0 = int(u); const float fy = v - y0, fx = u - x0; const int y1 = y0 + 1 < a.h ? y0 + 1 : y0, x1 = x0 + 1 < a.w ? x0 + 1 : x0;
        for (int c = 0; c < a.c; c += 16) { const auto at = [&](int i, int j) SYCL_ESIMD_FUNCTION { return es::simd<float, 16>(es::convert<float>(loadh<16>(a.p + (size_t(i) * a.w + j) * a.c + c))); }; es::simd<float, 16> s = at(y0, x0);
            if (!same) { es::simd<float, 16> n = at(y0, x1), l = at(y1, x0), r = at(y1, x1); s += (n - s) * fx; l += (r - l) * fx; s += (l - s) * fy; } if constexpr (ADD) s += es::convert<float>(loadh<16>(to + c)); store16(to + c, es::convert<half>(s)); } });
}
inline sycl::event relu(sycl::queue& q, half* a, size_t n) { return launch<1, 0>(q, n / 64, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { half* p = a + it.get_global_linear_id() * 64; es::simd<float, 64> v = es::convert<float>(loadh<64>(p)); storeh64(p, es::convert<half>(es::simd<float, 64>(es::max(v, es::simd<float, 64>(0.0f))))); }); }
inline sycl::event gate(sycl::queue& q, Field a, const half* by) {  // each row times the sigmoid of the first channel of its row in `by`, [row][16]
    return launch<1, 0>(q, a.rows(), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const size_t t = it.get_global_linear_id(); es::simd<float, 16> g = es::convert<float>(loadh<16>(by + t * 16)); es::simd<float, 1> m = es::max(es::min(es::simd<float, 1>(-g.template select<1, 1>(0)), es::simd<float, 1>(80.0f)), es::simd<float, 1>(-80.0f)); m = es::exp(m) + 1.0f; m = es::inv(m); const float f = m[0]; for (int c = 0; c < a.c; c += 16) { half* p = a.p + t * a.c + c; store16(p, es::convert<half>(es::simd<float, 16>(es::convert<float>(loadh<16>(p)) * f))); } });
}

class Cutter {
    struct Mat { half* w = nullptr; float* b = nullptr; int K = 0, N = 0; };  // both with what fills them up to 16s
    struct Conv { Mat m; int side = 1, in = 0, out = 0; };
    struct Block { float *n1, *n2, *bias; Mat qkv, o, up, down; }; struct Stage { std::vector<Block> blocks; float *out, *n = nullptr; Mat merge; int C; };
    struct Deform { Conv move; Mat w, to; }; struct Dec { Conv in, out; Deform d[4]; std::vector<float> pw, pb, tw; };
    struct Grid { int *who[2], *part[2]; int wins; };
public:
    Cutter(sycl::queue q, const std::string& path) : q_(std::move(q)), mem_(q_), f_(path) {
        if (!f_.find("bb.layers.2.blocks.17.attn.qkv.weight") || !f_.find("squeeze_module.0.conv_in.weight") || f_.at("bb.patch_embed.proj.weight").dims.at(0) != 192) throw std::runtime_error(path + " is not BiRefNet with a Swin-L");
        { const auto w = f_.floats("bb.patch_embed.proj.weight"); patch_ = mat(w, f_.floats("bb.patch_embed.proj.bias"), 192, 48); first_ = pair("bb.patch_embed.norm"); }
        for (int s = 0; s < 4; s++) { Stage g; g.C = 192 << s; const size_t C = g.C; const int H = g.C / HEAD; const std::string l = "bb.layers." + std::to_string(s) + ".";
            for (int i = 0; i < (s == 2 ? 18 : 2); i++) { const std::string p = l + "blocks." + std::to_string(i) + "."; Block b; b.n1 = pair(p + "norm1"); b.n2 = pair(p + "norm2"); const auto line = [&](const std::string& n, size_t N, size_t K) { return mat(f_.floats(p + n + ".weight"), f_.floats(p + n + ".bias"), N, K); };
                b.qkv = line("attn.qkv", 3 * C, C); b.o = line("attn.proj", C, C); b.up = line("mlp.fc1", 4 * C, C); b.down = line("mlp.fc2", C, 4 * C); const auto t = f_.floats(p + "attn.relative_position_bias_table"); if (t.size() != size_t(529) * H) throw std::runtime_error(p + "attn has windows of an unexpected size"); std::vector<float> z(size_t(H) * KEYS * KEYS);
                for (int h = 0; h < H; h++) for (int a = 0; a < KEYS; a++) for (int k = 0; k < KEYS; k++) z[((size_t(h) * (KEYS / 8) + a / 8) * KEYS + k) * 8 + a % 8] = t[size_t((a / WIN - k / WIN + WIN - 1) * (2 * WIN - 1) + a % WIN - k % WIN + WIN - 1) * H + h]; b.bias = mem_.put<float>(z); g.blocks.push_back(b); }
            g.out = pair("bb.norm" + std::to_string(s)); if (s < 3) { g.n = pair(l + "downsample.norm"); g.merge = mat(f_.floats(l + "downsample.reduction.weight"), {}, 2 * C, 4 * C); } stages_.push_back(g); }
        squeeze_ = dec("squeeze_module.0."); for (int l = 1; l < 5; l++) { const std::string n = std::to_string(l); dec_[l] = dec("decoder.decoder_block" + n + "."); if (l > 1) { side_[l] = conv("decoder.lateral_block" + n + ".conv"); gdt_[l] = conv("decoder.gdt_convs_" + n + ".0", "decoder.gdt_convs_" + n + ".1"); att_[l] = conv("decoder.gdt_convs_attn_" + n + ".0"); } }
        for (int l = 1; l < 6; l++) for (int k = 0; k < 2; k++) see_[l][k] = conv("decoder.ipt_blk" + std::to_string(l) + (k ? ".conv_out" : ".conv1"));
        { const auto w = f_.floats("decoder.conv_out1.0.weight"), b = f_.floats("decoder.conv_out1.0.bias"); if (w.size() != 240) throw std::runtime_error(path + " ends in a layer of an unexpected size"); last_[0] = mat({w.begin(), w.begin() + 192}, b, 1, 192); last_[1] = mat({w.begin() + 192, w.end()}, {}, 1, 48); }
        const size_t room = size_t(96) << 20; room_ = mem_.dev<half>(room); ROOM = room;
    }
    size_t vram() const { return mem_.used + most_; }
    // rgb: [1024][1024][3], 0 to 255. How much of each pixel belongs to the object, 0 to 255.
    std::vector<uint8_t> cut(const uint8_t* rgb) {
        std::vector<float> x(size_t(SIDE) * SIDE * 3); spread(SIDE, [&](size_t y) { for (size_t i = y * SIDE * 3; i < (y + 1) * SIDE * 3; i++) x[i] = (rgb[i] / 255.0f - MEAN[i % 3]) / DEV[i % 3]; });
        Memory m(q_); Field e[5]; for (int s = 0; s < 4; s++) e[s + 1] = make(m, SIDE >> (s + 2), 384 << s); see(x, SIDE, e, 0); { const int h = SIDE / 2; std::vector<float> small(size_t(h) * h * 3); spread(h, [&](size_t y) { const double v = double(y) * (SIDE - 1) / (h - 1); const size_t y0 = size_t(v), y1 = std::min<size_t>(y0 + 1, SIDE - 1); const float fy = float(v - y0);
                for (int u = 0; u < h; u++) { const double g = double(u) * (SIDE - 1) / (h - 1); const size_t x0 = size_t(g), x1 = std::min<size_t>(x0 + 1, SIDE - 1); const float fx = float(g - x0); for (int c = 0; c < 3; c++) { const auto at = [&](size_t i, size_t j) { return x[(i * SIDE + j) * 3 + c]; }; small[(y * h + u) * 3 + c] = (at(y0, x0) * (1 - fx) + at(y0, x1) * fx) * (1 - fy) + (at(y1, x0) * (1 - fx) + at(y1, x1) * fx) * fy; } } }); see(small, h, e, 1); }
        Field all = make(m, 32, 5760); int first = 0; for (int l = 1; l < 5; l++) { resize<false>(q_, e[l], all, first); first += e[l].c; } Field p = make(m, 32, 3072); block(squeeze_, all, p);
        for (int l = 4; l > 0; l--) { const Field look = pieces(m, x, l + 1, p.h); Field wide = make(m, p.h, p.c + look.c); resize<false>(q_, p, wide); resize<false>(q_, look, wide, p.c); Field o = make(m, p.h, dec_[l].out.m.N); block(dec_[l], wide, o); if (l == 1) { p = o; break; }
            Memory t(q_); Field g = make(t, o.h, 16), a = make(t, o.h, 16); convolve(gdt_[l], o, g); relu(q_, g.p, g.rows() * 16); convolve(att_[l], g, a); gate(q_, o, a.p); p = make(m, e[l - 1].h, o.c); line(side_[l].m, e[l - 1].p, p.rows(), p.p); resize<true>(q_, o, p); q_.wait_and_throw(); note(m, t); }
        Memory t(q_); Field low = make(t, p.h, 16), high = make(t, SIDE, 16), look = pieces(t, x, 1, SIDE), more = make(t, SIDE, 16); line(last_[0], p.p, p.rows(), low.p); resize<false>(q_, low, high); line(last_[1], look.p, look.rows(), more.p); resize<true>(q_, more, high); std::vector<sycl::half> o(high.rows() * 16); q_.memcpy(o.data(), high.p, o.size() * 2).wait_and_throw(); note(m, t);
        std::vector<uint8_t> out(high.rows()); logits.resize(out.size()); spread(SIDE, [&](size_t y) { for (size_t i = y * SIDE; i < (y + 1) * SIDE; i++) { logits[i] = o[i * 16]; out[i] = uint8_t(255.0f / (1.0f + std::exp(-logits[i])) + 0.5f); } }); return out;
    }
    std::vector<float> logits;  // of the last picture
    static constexpr float MEAN[3] = {0.485f, 0.456f, 0.406f}, DEV[3] = {0.229f, 0.224f, 0.225f};  // as its authors do it; ComfyUI leaves the colours as they are, which works nearly as well
private:
    Field make(Memory& m, int h, int c) { Field f{nullptr, h, h, c}; f.p = m.dev<half>(f.rows() * c); return f; }
    void note(const Memory& a, const Memory& b) { most_ = std::max(most_, a.used + b.used); }
    Mat mat(const std::vector<float>& w, std::vector<float> b, size_t N, size_t K) { if (w.size() != N * K || (!b.empty() && b.size() != N)) throw std::runtime_error("a matrix has an unexpected size"); const size_t R = (N + 15) / 16 * 16, L = (K + 15) / 16 * 16; std::vector<float> z(R * L, 0.0f); for (size_t n = 0; n < N; n++) std::copy(w.begin() + n * K, w.begin() + (n + 1) * K, z.begin() + n * L); if (!b.empty()) b.resize((R + 31) / 32 * 32, 0.0f); return {mem_.put<half>(pack_half(z.data(), R, L, false)), b.empty() ? nullptr : mem_.put<float>(b), int(L), int(R)}; }
    float* pair(const std::string& n) { auto a = f_.floats(n + ".weight"); const auto b = f_.floats(n + ".bias"); a.insert(a.end(), b.begin(), b.end()); return mem_.put<float>(a); }
    // A batch norm's factors and shifts.
    void batch(const std::string& n, std::vector<float>& mul, std::vector<float>& add) const { mul = f_.floats(n + ".weight"); add = f_.floats(n + ".bias"); const auto m = f_.floats(n + ".running_mean"), v = f_.floats(n + ".running_var"); for (size_t i = 0; i < mul.size(); i++) { mul[i] /= std::sqrt(v.at(i) + 1e-5f); add.at(i) -= m.at(i) * mul[i]; } }
    // The weights of a convolution as rows [out][place][channel], with the batch norm after it.
    Conv conv(const std::string& n, const std::string& after = "", const std::string& also = "") {
        const auto d = f_.at(n + ".weight").dims; auto w = f_.floats(n + ".weight"); std::vector<float> b; if (f_.find(n + ".bias")) b = f_.floats(n + ".bias"); size_t N = d.at(0); const size_t C = d.at(1), P = d.at(2) * d.at(3); if (!also.empty()) { const auto x = f_.floats(also + ".weight"), y = f_.floats(also + ".bias"); w.insert(w.end(), x.begin(), x.end()); b.insert(b.end(), y.begin(), y.end()); N += y.size(); }
        if (!after.empty()) { std::vector<float> mul, add; batch(after, mul, add); if (b.empty()) b.assign(N, 0.0f); for (size_t i = 0; i < N; i++) { for (size_t k = 0; k < C * P; k++) w[i * C * P + k] *= mul.at(i); b[i] = b[i] * mul[i] + add[i]; } }
        const size_t CP = (C + 15) / 16 * 16; std::vector<float> z(N * P * CP, 0.0f); for (size_t i = 0; i < N; i++) for (size_t c = 0; c < C; c++) for (size_t s = 0; s < P; s++) z[(i * P + s) * CP + c] = w[(i * C + c) * P + s]; return {mat(z, b, N, P * CP), int(d[2]), int(CP), int(N)};
    }
    Dec dec(const std::string& p) {
        Dec o; o.in = conv(p + "conv_in", p + "bn_in"); o.out = conv(p + "conv_out", p + "bn_out"); std::vector<float> mul, add; batch(p + "dec_att.bn1", mul, add); auto w = f_.floats(p + "dec_att.conv1.weight"); if (w.size() != 64 * 1280) throw std::runtime_error(p + "dec_att has an unexpected size"); for (int n = 0; n < 64; n++) for (int k = 0; k < 1280; k++) w[n * 1280 + k] *= mul[n];
        for (int i = 0; i < 5; i++) { std::vector<float> part(64 * 256); for (int n = 0; n < 64; n++) std::copy_n(w.begin() + n * 1280 + i * 256, 256, part.begin() + n * 256); if (i == 4) { o.tw = part; break; } const std::string a = p + (i ? "dec_att.aspp_deforms." + std::to_string(i - 1) : "dec_att.aspp1"), c = a + ".atrous_conv."; o.d[i].move = conv(c + "offset_conv", "", c + "modulator_conv"); o.d[i].w = conv(c + "regular_conv", a + ".bn").m; o.d[i].to = mat(part, i ? std::vector<float>() : add, 64, 256); }
        std::vector<float> m2, a2; batch(p + "dec_att.global_avg_pool.2", m2, a2); o.pw = f_.floats(p + "dec_att.global_avg_pool.1.weight"); for (int n = 0; n < 256; n++) for (int k = 0; k < 64; k++) o.pw[n * 64 + k] *= m2[n]; o.pb = a2; return o;
    }
    template <Out F = Out::Half> void line(const Mat& m, const half* x, size_t T, void* out) { for (size_t t = 0; t < T; t += CHUNK) dense<F>(q_, m.w, m.b, x + t * m.K, m.K, m.N, int(std::min<size_t>(CHUNK, T - t)), static_cast<char*>(out) + t * m.N * (F == Out::Half ? 2 : 4)); }
    void convolve(const Conv& c, Field a, Field b, const half* move = nullptr, int S = 0, int K = 0, const Mat* w = nullptr) {
        const int side = w ? K : c.side; const Mat& m = w ? *w : c.m; if (a.c * side * side != m.K || b.c != m.N) throw std::runtime_error("a convolution does not fit its picture"); if (side == 1 && !move) { line(m, a.p, a.rows(), b.p); return; }
        const size_t step = std::min<size_t>(CHUNK, ROOM / m.K / 16 * 16); for (size_t t = 0; t < a.rows(); t += step) { const int T = int(std::min(step, a.rows() - t)); if (move) collect<true>(q_, a, side, t, T, move, S, room_); else collect<false>(q_, a, side, t, T, nullptr, 0, room_); dense<Out::Half>(q_, m.w, m.b, room_, m.K, m.N, T, b.p + t * m.N); }
    }
    void block(const Dec& d, Field a, Field b) {
        Memory m(q_); Field x = make(m, a.h, 64), y = make(m, a.h, 256); const size_t T = a.rows(); convolve(d.in, a, x); relu(q_, x.p, T * 64); float* sum = m.dev<float>(T * 64);
        std::vector<sycl::half> h(T * 64); q_.memcpy(h.data(), x.p, h.size() * 2).wait_and_throw(); std::vector<double> mean(64, 0.0); for (size_t t = 0; t < T; t++) for (int c = 0; c < 64; c++) mean[c] += h[t * 64 + c]; std::vector<float> all(256), from(64);
        for (int n = 0; n < 256; n++) { double v = d.pb[n]; for (int c = 0; c < 64; c++) v += d.pw[n * 64 + c] * mean[c] / double(T); all[n] = float(std::max(v, 0.0)); } for (int n = 0; n < 64; n++) { double v = 0; for (int k = 0; k < 256; k++) v += d.tw[n * 256 + k] * all[k]; from[n] = float(v); }
        const float* f = m.put<float>(from); launch<1, 0>(q_, T, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { es::block_store<float, 64>(sum + it.get_global_linear_id() * 64, loadf<64>(f), es::properties{es::alignment<4>}); });
        for (int i = 0; i < 4; i++) { const int K = i < 2 ? 1 : i == 2 ? 3 : 7; Field g = make(m, a.h, d.d[i].move.m.N); convolve(d.d[i].move, x, g); convolve({}, x, y, g.p, g.c, K, &d.d[i].w); relu(q_, y.p, T * 256); line<Out::Add>(d.d[i].to, y.p, T, sum); }
        to_half<0>(q_, sum, nullptr, nullptr, 64, int(T), x.p); relu(q_, x.p, T * 64); convolve(d.out, x, b); q_.wait_and_throw(); most_ = std::max(most_, m.used);
    }
    // The picture cut into pieces of h x h, laid upon each other: every pixel gets the pixels at its place in all pieces. Then two convolutions.
    Field pieces(Memory& m, const std::vector<float>& x, int l, int h) {
        const int n = SIDE / h, C = see_[l][0].in; std::vector<sycl::half> z(size_t(h) * h * C, sycl::half(0.0f)); spread(h, [&](size_t y) { for (int u = 0; u < h; u++) { sycl::half* o = &z[(y * h + u) * C]; for (int a = 0; a < n; a++) for (int b = 0; b < n; b++) for (int c = 0; c < 3; c++) o[(a * n + b) * 3 + c] = x[((b * h + y) * SIDE + a * h + u) * 3 + c]; } });
        Memory t(q_); Field a = make(t, h, C), b = make(t, h, 64), o = make(m, h, see_[l][1].m.N); q_.memcpy(a.p, z.data(), z.size() * 2); convolve(see_[l][0], a, b); convolve(see_[l][1], b, o); q_.wait_and_throw(); note(m, t); return o;
    }
    Grid grid(Memory& m, int h) {
        const int n = (h + WIN - 1) / WIN, P = n * WIN; Grid g; g.wins = n * n; for (int s = 0; s < 2; s++) { std::vector<int> who(size_t(g.wins) * KEYS), part(who.size(), 0); const int move = s ? WIN / 2 : 0; const auto zone = [&](int v) { return v < P - WIN ? 0 : v < P - WIN / 2 ? 1 : 2; };
            for (int w = 0; w < g.wins; w++) for (int k = 0; k < KEYS; k++) { const int y = w / n * WIN + k / WIN, x = w % n * WIN + k % WIN, v = (y + move) % P, u = (x + move) % P; who[w * KEYS + k] = v < h && u < h ? v * h + u : h * h; if (s) part[w * KEYS + k] = zone(y) * 3 + zone(x); } g.who[s] = m.put<int>(who); g.part[s] = m.put<int>(part); }
        return g;
    }
    // The backbone's four maps; those of the picture at half the size go beside the ones of the whole.
    void see(const std::vector<float>& rgb, int size, Field* e, int half_size) {
        int h = size / 4; Memory all(q_); const size_t L0 = size_t(h) * h; float* x = all.dev<float>(L0 * 192); half *a = all.dev<half>((L0 + 16) * 768), *y = all.dev<half>((L0 + 16) * 768), *o = all.dev<half>(L0 * 192);
        std::vector<sycl::half> in(L0 * 48); spread(L0, [&](size_t t) { for (int c = 0; c < 3; c++) for (int i = 0; i < 16; i++) in[t * 48 + c * 16 + i] = rgb[((t / h * 4 + i / 4) * size + t % h * 4 + i % 4) * 3 + c]; }); q_.memcpy(a, in.data(), in.size() * 2); line<Out::Float>(patch_, a, L0, x); norm(q_, x, first_, first_ + 192, 192, L0, a); q_.wait_and_throw(); widen(a, L0 * 192, x);
        for (int s = 0; s < 4; s++) { const Stage& g = stages_[s]; const int C = g.C; const size_t L = size_t(h) * h; Memory m(q_); const Grid w = grid(m, h);
            for (size_t i = 0; i < g.blocks.size(); i++) { const Block& b = g.blocks[i]; norm(q_, x, b.n1, b.n1 + C, C, L, a); q_.fill(a + L * C, half(0.0f), size_t(16) * C); line(b.qkv, a, L + 16, y); windows(q_, y, w.who[i % 2], w.part[i % 2], b.bias, w.wins, C / HEAD, int(L), o); line<Out::Add>(b.o, o, L, x); norm(q_, x, b.n2, b.n2 + C, C, L, a); line(b.up, a, L, y); gelu(q_, y, L * 4 * C); line<Out::Add>(b.down, y, L, x); }
            Field f = make(m, h, C); norm(q_, x, g.out, g.out + C, C, L, f.p); resize<false>(q_, f, e[s + 1], half_size ? C : 0);
            if (s < 3) { float* big = m.dev<float>(L * C); merge(q_, x, h, h, C, big); norm(q_, big, g.n, g.n + 4 * C, 4 * C, L / 4, a); line<Out::Float>(g.merge, a, L / 4, x); h /= 2; } q_.wait_and_throw(); note(all, m); }
    }
    void widen(const half* a, size_t n, float* x) { launch<1, 0>(q_, n / 64, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const size_t i = it.get_global_linear_id() * 64; es::block_store<float, 64>(x + i, es::convert<float>(loadh<64>(a + i)), es::properties{es::alignment<4>}); }); }
    sycl::queue q_; Memory mem_; SafeTensors f_; Mat patch_, last_[2]; float* first_; std::vector<Stage> stages_; Dec squeeze_, dec_[5]; Conv side_[5], gdt_[5], att_[5], see_[6][2]; half* room_; size_t ROOM = 0, most_ = 0;
};
} // namespace b4a::cutout
