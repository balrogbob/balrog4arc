// The decoder that turns MOSS-Image's latent picture into pixels, and the encoder for the way back: FLUX.2's, in fp16 on the XMX units. Architecture as in OpenMOSS/MOSS-Image's loader and the
// file's own tensors: convolutions of 3 x 3 with group norms, one attention layer in the middle, three doublings of the size.
//
// Pictures: [channel / 16][y][x][16], with one row and column of zeros around each plane, so that no convolution has to treat the edges apart.
#pragma once
#include <array>
#include "engine_moss.hpp"
#include "vae_names.hpp"

namespace b4a::moss {
struct Picture { half* p = nullptr; int c = 0, h = 0, w = 0; size_t row() const { return size_t(w + 2) * 16; } size_t plane() const { return row() * (h + 2); } size_t size() const { return plane() * (c / 16); } };
MOSS_FN void storeh64(half* p, es::simd<half, 64> v) { es::block_store<uint32_t, 32>(reinterpret_cast<uint32_t*>(p), es::simd<uint32_t, 32>(v.template bit_cast_view<uint32_t>()), es::properties{es::alignment<4>}); }

inline sycl::event clear_border(sycl::queue& q, Picture a) {
    const size_t R = a.row(), P = a.plane(); half* p = a.p; const int H = a.h + 2;
    return launch<1, 0>(q, size_t(a.c / 16) * H, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const int id = int(it.get_global_linear_id()), y = id % H; half* r = p + size_t(id / H) * P + size_t(y) * R; es::simd<uint32_t, 8> z = 0;
        if (y == 0 || y == H - 1) for (size_t x = 0; x < R; x += 16) es::block_store<uint32_t, 8>(reinterpret_cast<uint32_t*>(r + x), z, es::properties{es::alignment<4>});
        else { es::block_store<uint32_t, 8>(reinterpret_cast<uint32_t*>(r), z, es::properties{es::alignment<4>}); es::block_store<uint32_t, 8>(reinterpret_cast<uint32_t*>(r + R - 16), z, es::properties{es::alignment<4>}); } });
}
// A convolution of 3 x 3 or 1 x 1. w: [n / 8][place][k / 16][pair][n % 8][2]; one thread makes 16 channels of 8 x 4 pixels. N counts 16s, w and h 8s and 4s.
template <int SIDE, bool ADD> sycl::event convolve(sycl::queue& q, const half* w, const float* bias, Picture a, Picture b) {
    static_assert(SIDE == 1 || SIDE == 3); if (b.w % 8 || b.h % 4 || a.w != b.w || a.h != b.h) throw std::runtime_error("a picture of this size has no kernel");
    const int KB = a.c / 16, BW = b.w / 8, BH = b.h / 4; const size_t ra = a.row(), pa = a.plane(), rb = b.row(), pb = b.plane(); const half* A = a.p; half* B = b.p;
    return launch<1, 0>(q, size_t(b.c / 16) * BH * BW, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const int id = int(it.get_global_linear_id()), n = id / (BH * BW), r = id % (BH * BW), y0 = r / BW * 4, x0 = r % BW * 8; es::simd<float, 512> acc = 0.0f;  // [8 channels][y][x][channel]
        const half* W = w + size_t(n) * 2 * SIDE * SIDE * KB * 128;
        for (int k = 0; k < KB; k++) { const half* in = A + size_t(k) * pa + size_t(y0 + 1 - SIDE / 2) * ra + (x0 + 1 - SIDE / 2) * 16;
#pragma nounroll
            for (int s = 0; s < SIDE * SIDE; s++) {  // unrolled, this loop needs more registers than there are
#pragma unroll
                for (int m = 0; m < 2; m++) { es::simd<half, 128> ww = loadh<128>(W + (size_t(s + m * SIDE * SIDE) * KB + k) * 128);
#pragma unroll
                    for (int y = 0; y < 4; y++) acc.template select<64, 1>(m * 256 + y * 64) = macs<float>(es::simd<float, 64>(acc.template select<64, 1>(m * 256 + y * 64)), ww, loadh<128>(in + size_t(y + s / SIDE) * ra + s % SIDE * 16)); } } }
        es::simd<float, 16> bi = loadf<16>(bias + n * 16);
#pragma unroll
        for (int y = 0; y < 4; y++) { half* to = B + size_t(n) * pb + size_t(y0 + y + 1) * rb + (x0 + 1) * 16;
#pragma unroll
            for (int x = 0; x < 8; x++) { es::simd<float, 16> v; v.template select<8, 1>(0) = acc.template select<8, 1>(y * 64 + x * 8); v.template select<8, 1>(8) = acc.template select<8, 1>(256 + y * 64 + x * 8); v += bi; if constexpr (ADD) v += es::convert<float>(loadh<16>(to + x * 16));
                es::simd<half, 16> o = es::convert<half>(v); es::block_store<uint32_t, 8>(reinterpret_cast<uint32_t*>(to + x * 16), es::simd<uint32_t, 8>(o.template bit_cast_view<uint32_t>()), es::properties{es::alignment<4>}); } }
    });
}
// Sums and sums of squares of each channel, one pair per row of the picture: out [channel / 16][y][2][16]. The largest value goes to top, [channel / 16][y].
inline sycl::event sums(sycl::queue& q, Picture a, float* out, float* top) {
    const int H = a.h, W = a.w; const size_t R = a.row(), P = a.plane(); const half* p = a.p;
    return launch<1, 0>(q, size_t(a.c / 16) * H, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const int id = int(it.get_global_linear_id()); const half* r = p + size_t(id / H) * P + size_t(id % H + 1) * R + 16; es::simd<float, 16> s = 0.0f, s2 = 0.0f, m = 0.0f;
        for (int x = 0; x < W; x += 4) { es::simd<float, 64> v = es::convert<float>(loadh<64>(r + x * 16));
#pragma unroll
            for (int i = 0; i < 4; i++) { es::simd<float, 16> u = v.template select<16, 1>(i * 16); s += u; s2 += u * u; m = es::max(m, es::abs(u)); } }
        es::block_store<float, 16>(out + size_t(id) * 32, s, es::properties{es::alignment<4>}); es::block_store<float, 16>(out + size_t(id) * 32 + 16, s2, es::properties{es::alignment<4>}); es::simd<float, 1> t = es::hmax<float>(m); es::block_store<float, 1>(top + id, t, es::properties{es::alignment<4>}); });
}
// b = curve(a * mul + add), with one factor and shift per channel; CURVE: x / (1 + exp(-x)).
template <bool CURVE> sycl::event scale(sycl::queue& q, Picture a, const float* mul, const float* add, Picture b) {
    const int H = a.h, W = a.w; const size_t R = a.row(), P = a.plane(); const half* p = a.p; half* o = b.p;
    return launch<1, 0>(q, size_t(a.c / 16) * H, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const int id = int(it.get_global_linear_id()), c = id / H; const size_t at = size_t(c) * P + size_t(id % H + 1) * R + 16; es::simd<float, 16> m = loadf<16>(mul + c * 16), s = loadf<16>(add + c * 16); es::simd<float, 64> M, S;
#pragma unroll
        for (int i = 0; i < 4; i++) { M.template select<16, 1>(i * 16) = m; S.template select<16, 1>(i * 16) = s; }
        for (int x = 0; x < W; x += 4) { es::simd<float, 64> v = es::convert<float>(loadh<64>(p + at + x * 16)) * M + S; if constexpr (CURVE) { es::simd<float, 64> e = es::exp(es::max(es::min(es::simd<float, 64>(-v), es::simd<float, 64>(80.0f)), es::simd<float, 64>(-80.0f))); v *= es::inv(es::simd<float, 64>(e + 1.0f)); }
            storeh64(o + at + x * 16, es::convert<half>(v)); } });
}
inline sycl::event enlarge(sycl::queue& q, Picture a, Picture b) {  // twice as wide and high, every pixel four times
    const int H = b.h, W = a.w; const size_t ra = a.row(), pa = a.plane(), rb = b.row(), pb = b.plane(); const half* A = a.p; half* B = b.p;
    return launch<1, 0>(q, size_t(a.c / 16) * H, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const int id = int(it.get_global_linear_id()), c = id / H, y = id % H; const half* r = A + size_t(c) * pa + size_t(y / 2 + 1) * ra + 16; half* o = B + size_t(c) * pb + size_t(y + 1) * rb + 16;
        for (int x = 0; x < W; x += 2) { es::simd<half, 32> v = loadh<32>(r + x * 16); es::simd<half, 64> u; u.template select<16, 1>(0) = v.template select<16, 1>(0); u.template select<16, 1>(16) = v.template select<16, 1>(0); u.template select<16, 1>(32) = v.template select<16, 1>(16); u.template select<16, 1>(48) = v.template select<16, 1>(16); storeh64(o + x * 32, u); } });
}
inline sycl::event halve(sycl::queue& q, Picture a, Picture b) {  // every second pixel, from the second on: after a convolution of 3 x 3, what one with steps of 2 and zeros on the right and below gives
    const int H = b.h, W = b.w; const size_t ra = a.row(), pa = a.plane(), rb = b.row(), pb = b.plane(); const half* A = a.p; half* B = b.p;
    return launch<1, 0>(q, size_t(a.c / 16) * H, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const int id = int(it.get_global_linear_id()), c = id / H, y = id % H; const half* r = A + size_t(c) * pa + size_t(y * 2 + 2) * ra + 16; half* o = B + size_t(c) * pb + size_t(y + 1) * rb + 16;
        for (int x = 0; x < W; x += 2) { es::simd<half, 64> v = loadh<64>(r + x * 32); es::simd<half, 32> u; u.template select<16, 1>(0) = v.template select<16, 1>(16); u.template select<16, 1>(16) = v.template select<16, 1>(48); es::block_store<uint32_t, 16>(reinterpret_cast<uint32_t*>(o + x * 16), es::simd<uint32_t, 16>(u.template bit_cast_view<uint32_t>()), es::properties{es::alignment<4>}); } });
}
// Between the picture's layout and [pixel][channel]. BACK adds the rows to the picture.
template <bool BACK> sycl::event rows(sycl::queue& q, Picture a, half* t) {
    const int H = a.h, W = a.w, C = a.c; const size_t R = a.row(), P = a.plane(); half* p = a.p;
    return launch<1, 0>(q, size_t(C / 16) * H, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const int id = int(it.get_global_linear_id()), c = id / H, y = id % H; half *r = p + size_t(c) * P + size_t(y + 1) * R + 16, *o = t + size_t(y) * W * C + c * 16;
        for (int x = 0; x < W; x++) { es::simd<half, 16> v = loadh<16>(BACK ? o + size_t(x) * C : r + x * 16); if constexpr (BACK) v = es::convert<half>(es::simd<float, 16>(es::convert<float>(v) + es::convert<float>(loadh<16>(r + x * 16)))); es::block_store<uint32_t, 8>(reinterpret_cast<uint32_t*>(BACK ? r + x * 16 : o + size_t(x) * C), es::simd<uint32_t, 8>(v.template bit_cast_view<uint32_t>()), es::properties{es::alignment<4>}); } });
}
// The middle's attention: one head of 512 channels over all pixels. qr, kr, vr: [pixel][512]. A group takes 32 queries over 256 keys at a time: its 64 threads first
// score 16 queries against 8 keys each, then sum 8 channels each. The largest score so far is kept, as in attention<false>. T is a multiple of 256.
constexpr int kMidSlm = 32768 + 16384 + 4096;
inline sycl::event pack_mid(sycl::queue& q, const half* kr, const half* vr, int T, half* ks, bf16* vs) {  // ks [k / 8][d / 16][pair][k % 8][2], vs [k / 16][c / 8][pair of keys][c % 8][2]
    return launch<1, 0>(q, size_t(T / 16), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const int t0 = int(it.get_global_linear_id()) * 16; es::simd<uint32_t, 64> i(0u, 1u), in = i & 7u, step = (i >> 3) * 256u;
        for (int t = t0; t < t0 + 16; t++) for (int d = 0; d < 512; d += 128) { es::simd<half, 128> v = loadh<128>(kr + size_t(t) * 512 + d); scatter64(reinterpret_cast<uint32_t*>(ks + size_t(t / 8) * 4096 + d * 8), es::simd<uint32_t, 64>(step + in * 32u + uint32_t(t & 7) * 4u), es::simd<uint32_t, 64>(v.template bit_cast_view<uint32_t>())); }
        for (int t = t0; t < t0 + 16; t += 2) for (int d = 0; d < 512; d += 64) { es::simd<bf16, 128> z;
#pragma unroll
            for (int k = 0; k < 2; k++) { es::simd<float, 64> v = es::convert<float>(loadh<64>(vr + size_t(t + k) * 512 + d)); z.template select<64, 2>(k) = es::convert<bf16>(v); }
            scatter64(reinterpret_cast<uint32_t*>(vs + size_t(t0) * 512 + d * 16), es::simd<uint32_t, 64>(step + uint32_t((t & 15) / 2 * 32) + in * 4u), es::simd<uint32_t, 64>(z.template bit_cast_view<uint32_t>())); } });
}
inline sycl::event attend_mid(sycl::queue& q, const half* qr, const half* ks, const bf16* vs, int n, int T, half* out) {  // of the T keys, n count
    return launch<64, kMidSlm>(q, size_t(T / 32), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        es::slm_init<kMidSlm>(); const int q0 = int(it.get_group_linear_id()) * 32, me = int(it.get_local_linear_id()), part = me >> 5, mine = me & 31;
        { const half* Q = qr + size_t(q0 + me / 2) * 512 + (me & 1) * 256;  // local memory: [q / 8][d / 16][q % 8][16]
#pragma unroll
          for (int c = 0; c < 16; c++) { es::simd<half, 16> v = loadh<16>(Q + c * 16); es::slm_block_store<uint32_t, 8>(((me / 16) * 32 + (me & 1) * 16 + c) * 256 + (me / 2 % 8) * 32, es::simd<uint32_t, 8>(v.template bit_cast_view<uint32_t>())); } }
        es::barrier();
        es::simd<float, 256> acc = 0.0f; es::simd<float, 32> S = 0.0f, best = -1e30f; es::simd<uint32_t, 32> i(0u, 1u), put = (i >> 2) * 32u + (i & 3u) * 4u;
        for (int st = 0; st < T / 256; st++) {
            { es::simd<float, 128> s = 0.0f; const half* K = ks + (size_t(st) * 32 + mine) * 4096;
            for (int d = 0; d < 32; d += 4) {
#pragma unroll
                for (int e = 0; e < 4; e++) { es::simd<half, 128> kk = loadh<128>(K + (d + e) * 128);
#pragma unroll
                    for (int b = 0; b < 2; b++) { es::simd<uint32_t, 64> qv = es::slm_block_load<uint32_t, 64>(((part * 2 + b) * 32 + d + e) * 256); s.template select<64, 1>(b * 64) = macs<float>(es::simd<float, 64>(s.template select<64, 1>(b * 64)), kk, es::simd<half, 128>(qv.template bit_cast_view<half>())); } } }
            s *= 0.044194173824159216f; es::simd<float, 16> top; const int k0 = st * 256 + mine * 8;
            if (k0 + 8 > n) { es::simd<int, 8> at(k0, 1); es::simd_mask<8> past = at >= n;
#pragma unroll
                for (int r = 0; r < 16; r++) s.template select<8, 1>(r * 8).merge(-1e30f, past); }
#pragma unroll
            for (int r = 0; r < 16; r++) top[r] = es::hmax<float>(es::simd<float, 8>(s.template select<8, 1>(r * 8)));
            es::slm_block_store<float, 16>(49152 + me * 64, top); es::barrier(); es::simd<float, 32> all = best;
            for (int k = 0; k < 32; k++) { all.template select<16, 1>(0) = es::max(es::simd<float, 16>(all.template select<16, 1>(0)), es::slm_block_load<float, 16>(49152 + k * 64)); all.template select<16, 1>(16) = es::max(es::simd<float, 16>(all.template select<16, 1>(16)), es::slm_block_load<float, 16>(49152 + (32 + k) * 64)); }
            es::simd<float, 32> less = es::exp(es::max(es::simd<float, 32>(best - all), es::simd<float, 32>(-86.0f))); S *= less; best = all;
#pragma unroll
            for (int r = 0; r < 32; r++) { const float f = less[r]; acc.template select<8, 1>(r * 8) *= f; }
#pragma unroll
            for (int r = 0; r < 16; r++) { const float o = all[part * 16 + r]; s.template select<8, 1>(r * 8) -= o; }
#pragma unroll
            for (int b = 0; b < 2; b++) { es::simd<float, 64> e = s.template select<64, 1>(b * 64); es::simd_mask<64> low = e < -86.0f; e = es::exp(es::max(e, es::simd<float, 64>(-86.0f))); e.merge(0.0f, low);
#pragma unroll
                for (int r = 0; r < 8; r++) S[part * 16 + b * 8 + r] += es::reduce<float>(es::simd<float, 8>(e.template select<8, 1>(r * 8)), std::plus<>());
                es::simd<bf16, 64> z = es::convert<bf16>(e); es::slm_scatter<uint32_t, 32>(es::simd<uint32_t, 32>(put + uint32_t(32768 + ((part * 2 + b) * 16 + (mine >> 1)) * 256 + (mine & 1) * 16)), es::simd<uint32_t, 32>(z.template bit_cast_view<uint32_t>())); } }
            es::barrier(); const bf16* V = vs + size_t(st) * 256 * 512 + me * 128;
            for (int k = 0; k < 16; k += 4) {
#pragma unroll
                for (int e = 0; e < 4; e++) { es::simd<uint32_t, 64> raw = es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(V + size_t(k + e) * 8192)); es::simd<bf16, 128> vv = raw.template bit_cast_view<bf16>();
#pragma unroll
                    for (int b = 0; b < 4; b++) { es::simd<uint32_t, 64> wr = es::slm_block_load<uint32_t, 64>(32768 + (b * 16 + k + e) * 256); acc.template select<64, 1>(b * 64) = macs<float>(es::simd<float, 64>(acc.template select<64, 1>(b * 64)), vv, es::simd<bf16, 128>(wr.template bit_cast_view<bf16>())); } } }
            es::barrier();
        }
        es::slm_block_store<float, 32>(me * 128, S); es::barrier(); S = 0.0f; for (int k = 0; k < 64; k++) S += es::slm_block_load<float, 32>(k * 128);
        es::simd<float, 32> one = es::inv(S); half* to = out + size_t(q0) * 512 + me * 8;
#pragma unroll
        for (int r = 0; r < 32; r++) { const float f = one[r]; es::simd<float, 8> v = acc.template select<8, 1>(r * 8) * f; es::simd<half, 8> o = es::convert<half>(v); es::block_store<uint32_t, 4>(reinterpret_cast<uint32_t*>(to + size_t(r) * 512), es::simd<uint32_t, 4>(o.template bit_cast_view<uint32_t>()), es::properties{es::alignment<4>}); }
    });
}

// What the encoder and the decoder share: the weights' layout, norms, blocks, and the attention layer in the middle.
class Coder {
public:
    float top = 0;  // the largest value any norm met, to see how far fp16's limit of 65504 is
    size_t vram() const { return mem_.used; }
protected:
    struct Conv { half* w = nullptr; float* b = nullptr; int in = 0, out = 0, side = 0; }; struct Norm { std::vector<float> w, b; float *mul = nullptr, *add = nullptr; }; struct Res { Norm n1, n2; Conv c1, c2, skip; };
    Coder(sycl::queue q, const std::string& path, const std::string& side, bool flux = true) : q_(std::move(q)), mem_(q_), f_(path) {
        flux_names(f_); if (!f_.find(side + ".conv_in.weight")) throw std::runtime_error(path + " has no image " + side);
        if (flux) { mean_ = f_.floats("bn.running_mean"); auto var = f_.floats("bn.running_var"); if (mean_.size() != 128 || var.size() != 128) throw std::runtime_error(path + " is not FLUX.2's VAE"); for (float v : var) dev_.push_back(std::sqrt(v + 1e-4f)); }
        in_ = conv(side + ".conv_in"); mid_[0] = res(side + ".mid.block_1"); mid_[1] = res(side + ".mid.block_2"); an_ = norm(side + ".mid.attn_1.norm"); const char* names[] = {"q", "k", "v", "proj_out"};
        for (int i = 0; i < 4; i++) { const std::string n = side + ".mid.attn_1." + names[i]; auto w = f_.floats(n + ".weight"); if (w.size() != 512 * 512) throw std::runtime_error(n + " has an unexpected size"); aw_[i] = mem_.put<half>(pack_half(w.data(), 512, 512, false)); ab_[i] = mem_.put<float>(f_.floats(n + ".bias")); }
        on_ = norm(side + ".norm_out"); out_ = conv(side + ".conv_out");
    }
    // Three pictures of this many numbers, and room for the norms' sums.
    void room(Memory& m, size_t most, int H, half* (&p)[3]) { for (auto& x : p) x = m.dev<half>(most); stats_ = m.dev<float>(size_t(32) * 32 * H); tops_ = m.dev<float>(size_t(32) * H); tmp_ = p[1]; other_ = p[2]; top = 0; }
    std::vector<sycl::half> fetch(const Picture& o) { std::vector<sycl::half> v(o.size()); q_.memcpy(v.data(), o.p, v.size() * 2).wait_and_throw(); q_.throw_asynchronous(); return v; }
    // Convolutions over time, too, are added up over it: that is what they do to a single picture. rows: only these outputs of the convolution.
    Conv conv(const std::string& n, const std::vector<int>& rows = {}) { auto d = f_.at(n + ".weight").dims; auto w = f_.floats(n + ".weight"), b = f_.floats(n + ".bias");
        if (d.size() == 5) { const size_t T = d[2], S = d[3] * d[4]; std::vector<float> sum(d[0] * d[1] * S, 0.0f); for (size_t i = 0; i < d[0] * d[1]; i++) for (size_t t = 0; t < T; t++) for (size_t s = 0; s < S; s++) sum[i * S + s] += w[(i * T + t) * S + s]; w = std::move(sum); d.erase(d.begin() + 2); }
        if (!rows.empty()) { const size_t L = w.size() / d[0]; std::vector<float> v, c; for (int r : rows) { if (size_t(r) >= d[0]) throw std::runtime_error(n + " has an unexpected size"); v.insert(v.end(), w.begin() + r * L, w.begin() + (r + 1) * L); c.push_back(b[r]); } w = std::move(v); b = std::move(c); d[0] = rows.size(); }
        if (d.size() != 4 || d[2] != d[3] || (d[2] != 1 && d[2] != 3) || b.size() != d[0]) throw std::runtime_error(n + " has an unexpected size");
        Conv c; c.in = int(d[1] + 15) / 16 * 16; c.side = int(d[2]); c.out = int(d[0] + 15) / 16 * 16; const size_t S = size_t(c.side) * c.side, K = size_t(c.in), N = size_t(c.out); b.resize(N, 0.0f); std::vector<uint16_t> o(N * K * S, 0);
        for (size_t r = 0; r < d[0]; r++) for (size_t k = 0; k < d[1]; k++) for (size_t s = 0; s < S; s++) { const sycl::half h = w[(r * d[1] + k) * S + s]; std::memcpy(&o[((r / 8 * S + s) * (K / 16) + k / 16) * 128 + k % 16 / 2 * 16 + r % 8 * 2 + k % 2], &h, 2); }
        c.w = mem_.put<half>(o); c.b = mem_.put<float>(b); return c; }
    Norm norm(const std::string& n) { Norm o; o.w = f_.floats(n + ".weight"); o.b = f_.floats(n + ".bias"); if (o.w.size() != o.b.size() || o.w.size() % 32) throw std::runtime_error(n + " has an unexpected size"); o.mul = mem_.dev<float>(o.w.size()); o.add = mem_.dev<float>(o.w.size()); return o; }
    Res res(const std::string& p) { Res r; r.n1 = norm(p + ".norm1"); r.n2 = norm(p + ".norm2"); r.c1 = conv(p + ".conv1"); r.c2 = conv(p + ".conv2"); if (f_.find(p + ".nin_shortcut.weight")) r.skip = conv(p + ".nin_shortcut"); return r; }
    // 32 groups of channels, each brought to mean 0 and variance 1.
    void measure(const Norm& n, const Picture& x) {
        const size_t H = size_t(x.h), C = size_t(x.c), G = C / 32; sums(q_, x, stats_, tops_); std::vector<float> s(C / 16 * H * 32), t(C / 16 * H); q_.memcpy(s.data(), stats_, s.size() * 4); q_.memcpy(t.data(), tops_, t.size() * 4).wait_and_throw(); for (float v : t) top = std::max(top, v);
        std::vector<double> a(32, 0.0), b(32, 0.0); for (size_t c = 0; c < C; c++) for (size_t y = 0; y < H; y++) { const float* p = &s[(c / 16 * H + y) * 32 + c % 16]; a[c / G] += p[0]; b[c / G] += p[16]; }
        std::vector<float> mul(C), add(C); const double count = double(G) * x.h * x.w; for (size_t c = 0; c < C; c++) { const double m = a[c / G] / count, v = b[c / G] / count - m * m, r = 1 / std::sqrt(std::max(v, 0.0) + 1e-6); mul[c] = float(r * n.w[c]); add[c] = float(n.b[c] - m * r * n.w[c]); }
        q_.memcpy(n.mul, mul.data(), C * 4).wait(); q_.memcpy(n.add, add.data(), C * 4).wait_and_throw();
    }
    Picture curve(const Norm& n, const Picture& x) { measure(n, x); Picture t{tmp_, x.c, x.h, x.w}; scale<true>(q_, x, n.mul, n.add, t); clear_border(q_, t); return t; }
    Picture block(const Res& r, Picture x) {
        Picture h{other_, r.c1.out, x.h, x.w}; convolve<3, false>(q_, r.c1.w, r.c1.b, curve(r.n1, x), h);
        if (!r.skip.w) { convolve<3, true>(q_, r.c2.w, r.c2.b, curve(r.n2, h), x); return x; }
        // The inner result moves to the scratch picture, which frees its place for the sum: skip(x) goes there first.
        Picture t = curve(r.n2, h), y{other_, r.c2.out, x.h, x.w}; convolve<1, false>(q_, r.skip.w, r.skip.b, x, y); convolve<3, true>(q_, r.c2.w, r.c2.b, t, y); other_ = x.p; return y;
    }
    void middle(Picture& x) {
        const int P = x.h * x.w, T = (P + 255) / 256 * 256; const size_t S = size_t(T) * 512; Memory m(q_); half *r = m.dev<half>(S), *k = m.dev<half>(S), *v = m.dev<half>(S), *ks = m.dev<half>(S), *a = m.dev<half>(S); half* qr = m.dev<half>(S); bf16* vs = m.dev<bf16>(S);
        measure(an_, x); Picture t{tmp_, x.c, x.h, x.w}; scale<false>(q_, x, an_.mul, an_.add, t); q_.fill(r, half(0.0f), S); rows<false>(q_, t, r); half* to[] = {qr, k, v}; for (int i = 0; i < 3; i++) dense<Out::Half>(q_, aw_[i], ab_[i], r, 512, 512, T, to[i]);
        pack_mid(q_, k, v, T, ks, vs); attend_mid(q_, qr, ks, vs, P, T, a); dense<Out::Half>(q_, aw_[3], ab_[3], a, 512, 512, T, r); rows<true>(q_, x, r); q_.wait_and_throw();
    }
    sycl::queue q_; Memory mem_; SafeTensors f_; std::vector<float> mean_, dev_; Conv in_, out_; Res mid_[2]; Norm an_, on_; half* aw_[4]; float* ab_[4]; half *tmp_ = nullptr, *other_ = nullptr; float *stats_ = nullptr, *tops_ = nullptr;
};

class Decoder : public Coder {
public:
    Decoder(sycl::queue q, const std::string& path) : Coder(std::move(q), path, "decoder") {
        pw_ = f_.floats("decoder.post_quant_conv.weight"); pb_ = f_.floats("decoder.post_quant_conv.bias"); if (pw_.size() != 1024 || pb_.size() != 32) throw std::runtime_error(path + " is not FLUX.2's image decoder");
        for (int l = 0; l < 4; l++) { const std::string p = "decoder.up." + std::to_string(l) + "."; for (int i = 0; i < 3; i++) up_[l][i] = res(p + "block." + std::to_string(i)); if (l) grow_[l] = conv(p + "upsample.conv"); }
    }
    // latent: [128][h][w] as the transformer leaves it. Returns [16 h][16 w][3], 0 .. 255. h and w are multiples of 4.
    std::vector<uint8_t> decode(const float* latent, int h, int w) {
        if (h < 4 || w < 4 || h % 4 || w % 4) throw std::runtime_error("the picture's sides must be multiples of 64 pixels");
        const int H = h * 2, W = w * 2; Memory m(q_); const size_t most = std::max(size_t(256) * (H * 8 + 2) * (W * 8 + 2), size_t(512) * (H * 4 + 2) * (W * 4 + 2)); half* p[3]; room(m, most, H * 8, p);
        Picture x{p[0], 512, H, W};
        { Picture z{p[1], 32, H, W}; std::vector<sycl::half> v(z.size(), sycl::half(0.0f)); std::vector<float> u(32);
          for (int y = 0; y < H; y++) for (int k = 0; k < W; k++) { for (int c = 0; c < 32; c++) { const int j = c * 4 + y % 2 * 2 + k % 2; u[c] = latent[(size_t(j) * h + y / 2) * w + k / 2] * dev_[j] + mean_[j]; }
              for (int n = 0; n < 32; n++) { float s = pb_[n]; for (int c = 0; c < 32; c++) s += pw_[n * 32 + c] * u[c]; v[size_t(n / 16) * z.plane() + size_t(y + 1) * z.row() + (k + 1) * 16 + n % 16] = s; } }
          q_.memcpy(z.p, v.data(), v.size() * 2).wait_and_throw(); convolve<3, false>(q_, in_.w, in_.b, z, x); }
        x = block(mid_[0], x); middle(x); x = block(mid_[1], x);
        for (int l = 3; l >= 0; l--) { for (auto& r : up_[l]) x = block(r, x);
            if (l) { Picture big{tmp_, x.c, x.h * 2, x.w * 2}, y{other_, x.c, x.h * 2, x.w * 2}; enlarge(q_, x, big); clear_border(q_, big); convolve<3, false>(q_, grow_[l].w, grow_[l].b, big, y); std::swap(x.p, other_); x.h *= 2; x.w *= 2; x.p = y.p; } }
        Picture t = curve(on_, x); Picture o{other_, 16, x.h, x.w}; convolve<3, false>(q_, out_.w, out_.b, t, o); const auto v = fetch(o);
        std::vector<uint8_t> rgb(size_t(x.h) * x.w * 3); for (int y = 0; y < x.h; y++) for (int k = 0; k < x.w; k++) for (int c = 0; c < 3; c++) { const float p = (float(v[size_t(y + 1) * o.row() + (k + 1) * 16 + c]) * 0.5f + 0.5f) * 255.0f; if (!std::isfinite(p)) throw std::runtime_error("the image decoder met a value beyond fp16's range"); rgb[(size_t(y) * x.w + k) * 3 + c] = uint8_t(std::lround(std::clamp(p, 0.0f, 255.0f))); }
        return rgb;
    }
private:
    std::vector<float> pw_, pb_; Conv grow_[4]; Res up_[4][3];
};

class Encoder : public Coder {
public:
    Encoder(sycl::queue q, const std::string& path) : Coder(std::move(q), path, "encoder") {
        qw_ = f_.floats("encoder.quant_conv.weight"); qb_ = f_.floats("encoder.quant_conv.bias"); if (qw_.size() != 4096 || qb_.size() != 64) throw std::runtime_error(path + " is not FLUX.2's image encoder");
        for (int l = 0; l < 4; l++) { const std::string p = "encoder.down." + std::to_string(l) + "."; for (int i = 0; i < 2; i++) down_[l][i] = res(p + "block." + std::to_string(i)); if (l < 3) shrink_[l] = conv(p + "downsample.conv"); }
    }
    // rgb: [16 h][16 w][3], 0 .. 255. Returns [128][h][w], as the transformer works on it: the middle of what the encoder thinks possible. h is even, w a multiple of 4.
    std::vector<float> encode(const uint8_t* rgb, int h, int w) {
        if (h < 2 || w < 4 || h % 2 || w % 4) throw std::runtime_error("the image encoder has no kernel for a picture of this size");
        const int H = h * 16, W = w * 16; Memory m(q_); half* p[3]; room(m, std::max(size_t(128) * (H + 2) * (W + 2), size_t(256) * (H / 2 + 2) * (W / 2 + 2)), H, p); Picture x{p[0], 128, H, W};
        { Picture z{p[1], 16, H, W}; std::vector<sycl::half> v(z.size(), sycl::half(0.0f)); for (int y = 0; y < H; y++) for (int k = 0; k < W; k++) for (int c = 0; c < 3; c++) v[size_t(y + 1) * z.row() + (k + 1) * 16 + c] = rgb[(size_t(y) * W + k) * 3 + c] / 127.5f - 1.0f; q_.memcpy(z.p, v.data(), v.size() * 2).wait_and_throw(); convolve<3, false>(q_, in_.w, in_.b, z, x); }
        for (int l = 0; l < 4; l++) { for (auto& r : down_[l]) x = block(r, x);
            if (l < 3) { clear_border(q_, x); Picture y{other_, x.c, x.h, x.w}; convolve<3, false>(q_, shrink_[l].w, shrink_[l].b, x, y); x.h /= 2; x.w /= 2; halve(q_, y, x); } }
        x = block(mid_[0], x); middle(x); x = block(mid_[1], x); Picture t = curve(on_, x); Picture o{other_, 64, x.h, x.w}; convolve<3, false>(q_, out_.w, out_.b, t, o); const auto v = fetch(o); std::vector<float> latent(size_t(128) * h * w);
        for (int y = 0; y < x.h; y++) for (int k = 0; k < x.w; k++) for (int c = 0; c < 32; c++) { float s = qb_[c]; for (int n = 0; n < 64; n++) s += qw_[c * 64 + n] * float(v[size_t(n / 16) * o.plane() + size_t(y + 1) * o.row() + (k + 1) * 16 + n % 16]); const int j = c * 4 + y % 2 * 2 + k % 2; s = (s - mean_[j]) / dev_[j]; if (!std::isfinite(s)) throw std::runtime_error("the image encoder met a value beyond fp16's range"); latent[(size_t(j) * h + y / 2) * w + k / 2] = s; }
        return latent;
    }
private:
    std::vector<float> qw_, qb_; Conv shrink_[3]; Res down_[4][2];
};
} // namespace b4a::moss
