// LTX-2.5's video decoder on the card: from latents to frames. Four stages of blocks make the picture finer step by step, a fifth turns noise into pixels in a single step, guided by
// them. Each value looks only at its neighbours in time and picture (up to 11 x 11 x 11 of them), so a block rolls over the video a few frames at a time, in place, and a clip of five
// seconds fits on the card whole, without the seams and the double work of tiles. The network follows Hugging Face diffusers' ltx2_diffusion_decoder.py (Apache-2.0); the code is our own.
#pragma once
#include "carry_ace.hpp"
#include "kernels_video.hpp"
#include "moss_weights.hpp"

namespace b4a::video {
using ace::Carrier; using ace::carry;
constexpr int NH = 64, SLAB = 6, RING = 3;  // channels per head; frames per piece of memory; pieces whose queries, keys and values are at hand
struct Grid { int t = 0, h = 0, w = 0, c = 0; int wide() const { return (w + 15) / 16 * 16; } int row() const { return h * wide(); } };  // rows of values are filled up to a multiple of 16

// Queries, keys and values of the frames of one slab, from y: fp16 [token][3 C]. first: token of the slab that y starts with. turns: float [axis][place][cos 16 | sin 16].
// Eight neighbours in a line belong together. q: [head][run][d / 16][8][16], k: [head][run][d / 16][pair][8][2], both fp16; v: bf16 [head][run][c / 8][4 pairs][8][2]. S: tokens in a slab
inline sycl::event near_rows(sycl::queue& q, const half* y, const float* qn, const float* kn, const float* turns, int most, Grid g, int frame, int first, int T, int S, half* qs, half* ks, bf16* vs) {
    const int C = g.c, H = C / NH, W = g.wide(), R = g.row();
    return launch<1, 0>(q, size_t(T) / 8 * H, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const int id = int(it.get_global_linear_id()), n = id / H, h = id % H, tok = first + n * 8, t = frame + tok / R, rest = tok % R, line = rest / W, x0 = rest % W; const size_t at = (size_t(h) * (S / 8) + tok / 8) * 512;
        es::simd<float, 64> qt = 0.0f, kt = 0.0f; es::simd<uint32_t, 32> i(0u, 1u); const es::simd<uint32_t, 32> kp = (i >> 3) * 256u + (i & 7u) * 32u; const float *A = turns + size_t(t) * 32, *B = turns + (size_t(most) + line) * 32; es::simd<float, 32> a = loadf<32>(A), b = loadf<32>(B);
        for (int j = 0; j < 8; j++) { const half* Y = y + (size_t(n) * 8 + j) * 3 * C + h * NH; es::simd<float, 32> c = loadf<32>(turns + (size_t(most) * 2 + x0 + j) * 32), co = 0.0f, si = 0.0f;
            co.template select<8, 1>(0) = a.template select<8, 1>(0); co.template select<12, 1>(8) = b.template select<12, 1>(0); co.template select<12, 1>(20) = c.template select<12, 1>(0); si.template select<8, 1>(0) = a.template select<8, 1>(16); si.template select<12, 1>(8) = b.template select<12, 1>(16); si.template select<12, 1>(20) = c.template select<12, 1>(16);
            auto part = [&](int p, const float* w, es::simd<float, 64>& o) SYCL_ESIMD_FUNCTION { es::simd<float, 64> v = es::convert<float>(loadh<64>(Y + p * C)); es::simd<float, 1> m = es::reduce<float>(es::simd<float, 64>(v * v), std::plus<>()) * (1.0f / NH) + 1e-6f; m = es::rsqrt(m); const float r = m[0]; v *= r; v *= loadf<64>(w);
                es::simd<float, 32> e = v.template select<32, 2>(0), d = v.template select<32, 2>(1); o.template select<32, 2>(0) = e * co - d * si; o.template select<32, 2>(1) = e * si + d * co; };
            part(0, qn, qt); part(1, kn, kt); es::simd<half, 64> z = es::convert<half>(qt);
#pragma unroll
            for (int d = 0; d < 4; d++) es::block_store<uint32_t, 8>(reinterpret_cast<uint32_t*>(qs + at + d * 128 + j * 16), es::simd<uint32_t, 8>(z.template bit_cast_view<uint32_t>().template select<8, 1>(d * 8)), es::properties{es::alignment<4>});
            z = es::convert<half>(kt); es::scatter<uint32_t, 32>(reinterpret_cast<uint32_t*>(ks + at), es::simd<uint32_t, 32>(kp + uint32_t(j * 4)), es::simd<uint32_t, 32>(z.template bit_cast_view<uint32_t>())); }
        for (int p = 0; p < 4; p++) { es::simd<bf16, 128> z;
#pragma unroll
            for (int j = 0; j < 2; j++) { es::simd<float, 64> v = es::convert<float>(loadh<64>(y + (size_t(n) * 8 + p * 2 + j) * 3 * C + 2 * C + h * NH)); z.template select<64, 2>(j) = es::convert<bf16>(v); }
            auto d = z.template bit_cast_view<uint32_t>();
#pragma unroll
            for (int c = 0; c < 8; c++) es::block_store<uint32_t, 8>(reinterpret_cast<uint32_t*>(vs + at + c * 64 + p * 16), es::simd<uint32_t, 8>(d.template select<8, 1>(c * 8)), es::properties{es::alignment<4>}); } });
}
struct Ring { half *q[RING], *k[RING]; bf16* v[RING]; };
// One thread: eight queries in a line, one head, over all lines of their windows, 24 keys of each. A window that would pass the border is moved inward, as the model has learned it.
// frame: the slab's first; F: its frames. out: fp16 [token][C]
inline sycl::event near_attend(sycl::queue& q, const Ring& r, Grid g, int KT, int KH, int KW, int frame, int F, half* out) {
    const int C = g.c, H = C / NH, W = g.wide(), R = g.row(), S = R * SLAB, T = g.t, GH = g.h, GW = g.w; const Ring ring = r;
    return launch<1, 0>(q, size_t(F) * R / 8 * H, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const int id = int(it.get_global_linear_id()), h = id % H, run = id / H, t = frame + run * 8 / R, rest = run * 8 % R, y = rest / W, x = rest % W; auto clamp = [](int v, int most) SYCL_ESIMD_FUNCTION { return v < 0 ? 0 : v > most ? most : v; };
        const int t0 = clamp(t - KT / 2, T - KT), y0 = clamp(y - KH / 2, GH - KH), base = x < 8 ? 0 : x - 8; const half* Q = ring.q[frame / SLAB % RING] + (size_t(h) * (S / 8) + run) * 512;
        es::simd<int16_t, 8> from(int16_t(x), int16_t(1)); from = from - int16_t(KW / 2); from = es::max(es::min(from, es::simd<int16_t, 8>(int16_t(GW - KW))), es::simd<int16_t, 8>(int16_t(0))) - int16_t(base); es::simd<float, 512> acc = 0.0f; es::simd<float, 8> sum = 0.0f, top = -1e30f;  // top: what is taken off a query's scores, which can go beyond 100, so that their exponentials fit
        for (int a = t0; a < t0 + KT; a++) { const int piece = a / SLAB % RING; const size_t line = (size_t(h) * (S / 8) + (size_t(a % SLAB) * R + size_t(y0) * W + base) / 8) * 512; const half* K = ring.k[piece] + line; const bf16* V = ring.v[piece] + line;
            for (int l = 0; l < KH; l++, K += size_t(W) * 64, V += size_t(W) * 64) { es::simd<bf16, 256> z;  // [8 queries][32 keys], the last 8 of them always zero
                { es::simd<float, 192> s = 0.0f;
#pragma unroll
                for (int d = 0; d < 4; d++) { es::simd<uint32_t, 64> qr = es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(Q + d * 128 + (l >> 20)));  // l >> 20 is 0: it keeps the compiler from holding all queries in registers through the loop
                    es::simd<half, 128> qq = qr.template bit_cast_view<half>();
#pragma unroll
                    for (int e = 0; e < 3; e++) { es::simd<uint32_t, 64> kr = es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(K + e * 512 + d * 128)); s.template select<64, 1>(e * 64) = macs<float>(es::simd<float, 64>(s.template select<64, 1>(e * 64)), es::simd<half, 128>(kr.template bit_cast_view<half>()), qq); } }
#pragma unroll
                for (int e = 0; e < 3; e++) { es::simd<int16_t, 64> i(int16_t(0), int16_t(1)), place = (i & int16_t(7)) + int16_t(e * 8 + (l >> 20)) - from.template replicate_vs_w_hs<8, 1, 8, 0>(0); es::simd_mask<64> outside = (place < int16_t(0)) | (place >= int16_t(KW)); s.template select<64, 1>(e * 64).merge(es::simd<float, 64>(-1e30f), outside); }
                { es::simd<float, 64> m = es::max(es::max(es::simd<float, 64>(s.template select<64, 1>(0)), es::simd<float, 64>(s.template select<64, 1>(64))), es::simd<float, 64>(s.template select<64, 1>(128))); es::simd<float, 8> row = 0.0f;
#pragma unroll
                    for (int j = 0; j < 8; j++) row[j] = es::hmax<float>(es::simd<float, 8>(m.template select<8, 1>(j * 8)));
                    es::simd_mask<8> more = row > top + 40.0f; es::simd<float, 8> next = es::merge(row, top, more), f = es::exp(es::max(es::simd<float, 8>(top - next), es::simd<float, 8>(-80.0f))); top = next; sum *= f; m = f.template replicate_vs_w_hs<8, 1, 8, 0>(0);  // without a branch, so that acc needs no second copy
#pragma unroll
                    for (int c = 0; c < 8; c++) acc.template select<64, 1>(c * 64) *= m; }
#pragma unroll
                for (int e = 0; e < 3; e++) {
#pragma unroll
                    for (int j = 0; j < 8; j++) { const float o = top[j]; s.template select<8, 1>(e * 64 + j * 8) -= o; }
                    { es::simd<float, 64> p = s.template select<64, 1>(e * 64); es::simd_mask<64> low = p < -80.0f; p = es::exp(es::max(p, es::simd<float, 64>(-80.0f))); p.merge(0.0f, low); s.template select<64, 1>(e * 64) = p; }
#pragma unroll
                    for (int j = 0; j < 8; j++) sum[j] += es::reduce<float>(es::simd<float, 8>(s.template select<8, 1>(e * 64 + j * 8)), std::plus<>()); }
                z = 0;  // only from here on, so that the scores and these are not both held for long
#pragma unroll
                for (int e = 0; e < 3; e++) { es::simd<bf16, 64> b = es::convert<bf16>(es::simd<float, 64>(s.template select<64, 1>(e * 64))); const int to = e < 2 ? e * 8 : 128;
#pragma unroll
                    for (int j = 0; j < 8; j++) z.template select<8, 1>(to + j * 16) = b.template select<8, 1>(j * 8); } }
#pragma unroll
                for (int c = 0; c < 8; c++) { es::simd<uint32_t, 64> v; v.template select<32, 1>(0) = es::block_load<uint32_t, 32>(reinterpret_cast<const uint32_t*>(V + c * 64)); v.template select<32, 1>(32) = es::block_load<uint32_t, 32>(reinterpret_cast<const uint32_t*>(V + 512 + c * 64));
                    es::simd<float, 64> o = macs<float>(es::simd<float, 64>(acc.template select<64, 1>(c * 64)), es::simd<bf16, 128>(v.template bit_cast_view<bf16>()), es::simd<bf16, 128>(z.template select<128, 1>(0))); v.template select<32, 1>(0) = es::block_load<uint32_t, 32>(reinterpret_cast<const uint32_t*>(V + 1024 + c * 64)); v.template select<32, 1>(32) = 0u;
                    acc.template select<64, 1>(c * 64) = macs<float>(o, es::simd<bf16, 128>(v.template bit_cast_view<bf16>()), es::simd<bf16, 128>(z.template select<128, 1>(128))); } } }
        sum = es::inv(sum); half* O = out + size_t(run) * 8 * C + h * NH;
#pragma unroll
        for (int j = 0; j < 8; j++) { es::simd<float, 64> v; 
#pragma unroll
            for (int c = 0; c < 8; c++) v.template select<8, 1>(c * 8) = acc.template select<8, 1>(c * 64 + j * 8);
            const float f = sum[j]; v *= f; es::simd<half, 64> o = es::convert<half>(v); es::block_store<uint32_t, 32>(reinterpret_cast<uint32_t*>(O + size_t(j) * C), es::simd<uint32_t, 32>(o.template bit_cast_view<uint32_t>()), es::properties{es::alignment<4>}); } });
}
inline sycl::event gated(sycl::queue& q, half* up, const half* gate, size_t n) {  // up *= x / (1 + exp(-x)) of the gate; n: a multiple of 1024
    return launch<1, 0>(q, n / 1024, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const size_t at = it.get_global_linear_id() * 1024; for (int i = 0; i < 1024; i += 64) { es::simd<float, 64> g = es::convert<float>(loadh<64>(gate + at + i)), e = es::exp(es::max(es::min(es::simd<float, 64>(-g), es::simd<float, 64>(80.0f)), es::simd<float, 64>(-80.0f))) + 1.0f; g *= es::inv(e); g *= es::convert<float>(loadh<64>(up + at + i));
        es::simd<half, 64> o = es::convert<half>(g); es::block_store<uint32_t, 32>(reinterpret_cast<uint32_t*>(up + at + i), es::simd<uint32_t, 32>(o.template bit_cast_view<uint32_t>()), es::properties{es::alignment<4>}); } });
}
// One frame of S times as many channels becomes a larger one: channel c S + ((dt sh) + dy) sw + dx goes to channel c of its part. Out: float, or fp16
template <class Out_> sycl::event spread_out(sycl::queue& q, const half* y, Grid g, Grid o, int st, int sh, int sw, int dt, Out_* out) {
    const int W = g.wide(), OW = o.wide(), C = o.c, S = st * sh * sw;
    return launch<1, 0>(q, size_t(o.h) * o.w, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const int id = int(it.get_global_linear_id()), oy = id / o.w, ox = id % o.w, part = (dt * sh + oy % sh) * sw + ox % sw; const half* Y = y + (size_t(oy / sh) * W + ox / sw) * C * S; Out_* O = out + (size_t(oy) * OW + ox) * C;
        auto put = [&](int c, es::simd<half, 16> v) SYCL_ESIMD_FUNCTION { if constexpr (std::is_same_v<Out_, float>) es::block_store<float, 16>(O + c, es::convert<float>(v), es::properties{es::alignment<4>}); else es::block_store<uint32_t, 8>(reinterpret_cast<uint32_t*>(O + c), es::simd<uint32_t, 8>(v.template bit_cast_view<uint32_t>()), es::properties{es::alignment<4>}); };
        for (int c = 0; c < C; c += 16) { if (S == 8) { es::simd<half, 128> v = loadh<128>(Y + c * 8); put(c, es::simd<half, 16>(v.template select<16, 8>(part))); } else if (S == 4) { es::simd<half, 64> v = loadh<64>(Y + c * 4); put(c, es::simd<half, 16>(v.template select<16, 4>(part))); } else { es::simd<half, 32> v = loadh<32>(Y + c * 2); put(c, es::simd<half, 16>(v.template select<16, 2>(part))); } } });
}

class Frames {
    struct Mat { half* w = nullptr; float* b = nullptr; int n = 0, k = 0; }; struct Block { Mat qkv, proj, up, gate, down, context; float *n1, *n2, *a1, *a2, *qn, *kn; int kt, kh, kw; };
    struct Values { Grid g; std::vector<float*> at; float* frame(int t) const { return at[size_t(t / SLAB)] + size_t(t % SLAB) * g.row() * g.c; } };
public:
    Frames(sycl::queue q, const std::string& path) : q_(std::move(q)), way_(q_), mem_(q_), f_(path) {
        if (!f_.find("decoder.diff_blocks.7.context_proj.weight") || !f_.find("decoder.det_stages.0.0.attn.qkv.weight")) throw std::runtime_error(path + " is not LTX-2.5's video VAE"); in_ = mat("conv_in", true); noise_ = mat("conv_in_x_t", true); out_ = mat("conv_out", true); mean_ = f_.floats("per_channel_statistics.mean-of-means"); deviation_ = f_.floats("per_channel_statistics.std-of-means");
        const int kernels[4][3] = {{3, 7, 7}, {3, 7, 7}, {3, 5, 5}, {3, 5, 5}}; for (int s = 0; s < 4; s++) { for (int i = 0; f_.find("decoder.det_stages." + std::to_string(s) + "." + std::to_string(i) + ".norm1.weight"); i++) stages_[s].push_back(block("det_stages." + std::to_string(s) + "." + std::to_string(i) + ".", kernels[s], nullptr)); grow_[s] = mat("upsamples." + std::to_string(s) + ".proj", true); if (stages_[s].empty() || stages_[s][0].qkv.k != WIDE[s] || grow_[s].n != WIDE[s + 1] * STEP[s][0] * STEP[s][1] * STEP[s][2]) throw std::runtime_error("this video VAE has unexpected sizes"); }
        std::vector<float> t(256); for (int j = 0; j < 128; j++) { const double a = 1000 * std::pow(10000.0, -j / 128.0); t[size_t(j)] = float(std::cos(a)); t[size_t(128 + j)] = float(std::sin(a)); } auto curve = [](std::vector<float>& x) { for (auto& v : x) v /= 1.0f + std::exp(-v); }; t = host("t_embedder.mlp.0", t); curve(t); t = host("t_embedder.mlp.2", t); curve(t); const auto shared = host("shared_adaln.proj", t); if (shared.size() != 1792) throw std::runtime_error("this video VAE has unexpected sizes");
        const int all[3] = {11, 11, 11}; for (int i = 0; i < 8; i++) last_.push_back(block("diff_blocks." + std::to_string(i) + ".", all, &shared)); auto n = vec("norm_out.weight"); norm_ = way_.put(mem_, n);
    }
    size_t vram() const { return mem_.used; }
    // latents: [t][h][w][128] as the video model gives them. noise(frame, to): fills [h 8][w 8][48] for one frame. put(frame, of, pixels): each frame once, in order, [32 h][32 w][3], 0 .. 255; false stops.
    void decode(const float* z, int t, int h, int w, const std::function<void(int, float*)>& noise, const std::function<bool(int, int, const uint8_t*)>& put, const std::function<bool(int, int)>& step = {}, std::vector<float>* raw = nullptr) {
        if (t < 3 || h < 7 || w < 7) throw std::runtime_error("a video needs at least 17 frames of 224 x 224 pixels"); int done = 0; auto on = [&] { q_.wait_and_throw(); if (step && !step(done, 24)) throw std::runtime_error("stopped"); done++; }; const int frames = (t - 1) * 8 + 1;
        auto room = std::make_unique<Memory>(q_); Values x = values(*room, {t + 2, h, w, 2048});
        { const size_t W = size_t(x.g.wide()); std::vector<sycl::half> a(size_t(x.g.row()) * 128, sycl::half(0.0f)); Memory m(q_); half* A = m.dev<half>(a.size()); for (int f = 0; f < t + 2; f++) { const float* Z = z + size_t(std::min(f, t - 1)) * h * w * 128; for (int y = 0; y < h; y++) for (int k = 0; k < w; k++) for (int c = 0; c < 128; c++) a[(size_t(y) * W + k) * 128 + c] = Z[(size_t(y) * w + k) * 128 + c] * deviation_[size_t(c)] + mean_[size_t(c)]; way_.up(a.data(), A, a.size() * 2); dense<Out::Float>(q_, in_.w, in_.b, A, 128, 2048, x.g.row(), x.frame(f)).wait_and_throw(); } }
        std::vector<half*> context; auto keep = std::make_unique<Memory>(q_); const Grid last{frames, h * 8, w * 8, 256};
        for (int s = 0; s < 4; s++) { roll(x, stages_[s], nullptr, on); const auto* k = STEP[s]; Grid o{k[0] == 2 ? x.g.t * 2 - 1 : x.g.t, x.g.h * k[1], x.g.w * k[2], WIDE[s + 1]}; Memory m(q_); half *a = m.dev<half>(size_t(x.g.row()) * x.g.c), *y = m.dev<half>(size_t(x.g.row()) * grow_[s].n); Values n;
            if (s < 3) { auto next = std::make_unique<Memory>(q_); n = values(*next, o); grow(x, s, a, y, [&](int f, int dt, int to) { spread_out<float>(q_, y, x.g, o, k[0], k[1], k[2], dt, n.frame(to)); (void)f; }); q_.wait_and_throw(); room = std::move(next); x = n; }
            else { for (int f = 0; f < frames; f += SLAB) context.push_back(keep->dev<half>(size_t(SLAB) * last.row() * 256)); for (auto* c : context) q_.fill(c, half(0), size_t(SLAB) * last.row() * 256); grow(x, s, a, y, [&](int, int dt, int to) { if (to < frames) spread_out<half>(q_, y, x.g, last, k[0], k[1], k[2], dt, context[size_t(to / SLAB)] + size_t(to % SLAB) * last.row() * 256); }); q_.wait_and_throw(); room.reset(); } }
        room = std::make_unique<Memory>(q_); x = values(*room, last); { const size_t R = size_t(last.row()), W = size_t(last.wide()); Memory m(q_); half* A = m.dev<half>(R * 48); std::vector<float> v(size_t(last.h) * last.w * 48); std::vector<sycl::half> a(R * 48, sycl::half(0.0f)); for (int f = 0; f < frames; f++) { noise(f, v.data()); spread(size_t(last.h), [&](size_t y) { for (size_t i = 0; i < size_t(last.w) * 48; i++) a[y * W * 48 + i] = v[y * size_t(last.w) * 48 + i]; }); way_.up(a.data(), A, a.size() * 2); dense<Out::Float>(q_, noise_.w, noise_.b, A, 48, 256, int(R), x.frame(f)).wait_and_throw(); } }
        roll(x, last_, &context, on); keep.reset();
        const size_t R = size_t(last.row()), W = size_t(last.wide()); Memory m(q_); half* a = m.dev<half>(R * 256); float* y = m.dev<float>(R * 48); std::vector<float> p(R * 48); std::vector<uint8_t> line(size_t(last.h) * last.w * 48); if (raw) raw->clear();
        for (int f = 0; f < frames; f++) { to_half<1>(q_, x.frame(f), norm_, nullptr, 256, int(R), a); dense<Out::Float>(q_, out_.w, out_.b, a, 256, 48, int(R), y); way_.down(y, p.data(), p.size() * 4); std::atomic<bool> bad{false}; const size_t PW = size_t(last.w) * 4; const size_t from = raw ? raw->size() : 0; if (raw) raw->resize(from + line.size());
            spread(size_t(last.h), [&](size_t v) { for (size_t u = 0; u < size_t(last.w); u++) for (size_t c = 0; c < 3; c++) for (size_t dx = 0; dx < 4; dx++) for (size_t dy = 0; dy < 4; dy++) { const float g = p[(v * W + u) * 48 + c * 16 + dx * 4 + dy]; if (!std::isfinite(g)) bad = true; const size_t to = ((v * 4 + dy) * PW + u * 4 + dx) * 3 + c; line[to] = uint8_t(std::clamp(g * 127.5f + 127.5f, 0.0f, 255.0f) + 0.5f); if (raw) (*raw)[from + to] = g; } }); if (bad) throw std::runtime_error("the video decoder gave a value that is not a number"); if (!put(f, frames, line.data())) return; }
    }
private:
    static constexpr int WIDE[5] = {2048, 1024, 512, 512, 256}, STEP[4][3] = {{1, 2, 2}, {2, 1, 1}, {2, 2, 2}, {2, 2, 2}}, SOME = 32768;  // SOME: tokens at a time in the wide layers
    std::vector<float> vec(const std::string& n) const { return f_.floats("decoder." + n); }
    std::vector<float> host(const std::string& n, const std::vector<float>& x) const { const auto w = vec(n + ".weight"); auto y = vec(n + ".bias"); if (w.size() != y.size() * x.size()) throw std::runtime_error(n + " has an unexpected size"); for (size_t r = 0; r < y.size(); r++) for (size_t k = 0; k < x.size(); k++) y[r] += w[r * x.size() + k] * x[k]; return y; }
    Mat mat(const std::string& n, bool bias) { const auto& d = f_.at("decoder." + n + ".weight").dims; if (d.size() != 2) throw std::runtime_error(n + " is not a matrix"); Mat m; m.n = int(d[0]); m.k = int(d[1]); const auto w = vec(n + ".weight"); const auto h = pack_half(w.data(), d[0], d[1], false); m.w = mem_.dev<half>(h.size()); way_.up(h.data(), m.w, h.size() * 2); if (bias) m.b = way_.put(mem_, vec(n + ".bias")); return m; }
    Block block(const std::string& n, const int (&k)[3], const std::vector<float>* shared) {
        Block b{}; b.qkv = mat(n + "attn.qkv", true); b.proj = mat(n + "attn.proj", true); b.up = mat(n + "mlp.w_up", false); b.gate = mat(n + "mlp.w_gate", false); b.down = mat(n + "mlp.w_down", false); auto n1 = vec(n + "norm1.weight"), n2 = vec(n + "norm2.weight"), qn = vec(n + "attn.q_norm.weight"); for (auto& v : qn) v *= 0.125f; b.qn = way_.put(mem_, qn); b.kn = way_.put(mem_, vec(n + "attn.k_norm.weight")); b.kt = k[0]; b.kh = k[1]; b.kw = k[2];
        if (shared) { b.context = mat(n + "context_proj", true); const auto t = vec(n + "scale_shift_table"); std::vector<float> a1(256), a2(256); for (size_t i = 0; i < 256; i++) { n1[i] *= 1 + (*shared)[i] + t[i]; a1[i] = (*shared)[256 + i] + t[256 + i]; n2[i] *= 1 + (*shared)[768 + i] + t[768 + i]; a2[i] = (*shared)[1024 + i] + t[1024 + i]; } b.a1 = way_.put(mem_, a1); b.a2 = way_.put(mem_, a2); }
        b.n1 = way_.put(mem_, n1); b.n2 = way_.put(mem_, n2); return b; }
    Values values(Memory& m, Grid g) { Values v{g, {}}; for (int t = 0; t < g.t; t += SLAB) { v.at.push_back(m.dev<float>(size_t(SLAB) * g.row() * g.c)); q_.fill(v.at.back(), 0.0f, size_t(SLAB) * g.row() * g.c); } q_.wait_and_throw(); return v; }
    // Every frame of x becomes one, or two, of the next stage; of the first frame's two only the second counts. out(frame, which of the two, place in time)
    template <class Fn> void grow(const Values& x, int s, half* a, half* y, Fn&& out) { const int R = x.g.row(); for (int f = 0; f < x.g.t; f++) { to_half<0>(q_, x.frame(f), nullptr, nullptr, x.g.c, R, a); dense<Out::Half>(q_, grow_[s].w, grow_[s].b, a, x.g.c, grow_[s].n, R, y); if (STEP[s][0] == 1) out(f, 0, f); else for (int d = f ? 0 : 1; d < 2; d++) out(f, d, f * 2 + d - 1); q_.wait_and_throw(); } }
    template <class Fn> void roll(Values& x, const std::vector<Block>& blocks, const std::vector<half*>* context, Fn&& on) {
        const Grid g = x.g; const int C = g.c, R = g.row(), S = R * SLAB, n = int(x.at.size()), some = std::min(S, SOME), most = std::max({g.t, g.h, g.wide()}); Memory m(q_); Ring r; for (int i = 0; i < RING; i++) { r.q[i] = m.dev<half>(size_t(S) * C + 2048); r.k[i] = m.dev<half>(size_t(S) * C + 2048); r.v[i] = m.dev<bf16>(size_t(S) * C + 2048); q_.fill(r.k[i], half(0), size_t(S) * C + 2048); q_.fill(r.v[i], bf16(0.0f), size_t(S) * C + 2048); } q_.wait_and_throw();
        half *a = m.dev<half>(size_t(some) * C), *y = m.dev<half>(size_t(some) * C * 4), *z = m.dev<half>(size_t(some) * C * 4), *o = m.dev<half>(size_t(S) * C); std::vector<float> t(size_t(most) * 3 * 32, 0.0f); for (int axis = 0; axis < 3; axis++) { const int d = axis ? 12 : 8; for (int p = 0; p < most; p++) for (int i = 0; i < d; i++) { const double v = p * double(float(std::pow(10000.0, -double(i) / d))); t[(size_t(axis) * most + p) * 32 + i] = float(std::cos(v)); t[(size_t(axis) * most + p) * 32 + 16 + i] = float(std::sin(v)); } } const float* turns = way_.put(m, t);
        auto tokens = [&](int s) { return std::min(SLAB, g.t - s * SLAB) * R; };
        for (auto& b : blocks) { on(); int ready = 0;
            auto make = [&](int s) { const int T = tokens(s); for (int i = 0; i < T; i += some) { const int k = std::min(some, T - i); float* X = x.at[size_t(s)] + size_t(i) * C; if (context) dense<Out::Add>(q_, b.context.w, b.context.b, (*context)[size_t(s)] + size_t(i) * C, C, C, k, X); to_half<1>(q_, X, b.n1, b.a1, C, k, a); dense<Out::Half>(q_, b.qkv.w, b.qkv.b, a, C, 3 * C, k, y); near_rows(q_, y, b.qn, b.kn, turns, most, g, s * SLAB, i, k, S, r.q[s % RING], r.k[s % RING], r.v[s % RING]); } };
            for (int s = 0; s < n; s++) { const int T = tokens(s), end = std::min(g.t, std::max(b.kt, (s + 1) * SLAB + b.kt / 2)); while (ready < n && ready * SLAB < end) make(ready++);
                near_attend(q_, r, g, b.kt, b.kh, b.kw, s * SLAB, T / R, o); for (int i = 0; i < T; i += some) { const int k = std::min(some, T - i); float* X = x.at[size_t(s)] + size_t(i) * C; dense<Out::Add>(q_, b.proj.w, b.proj.b, o + size_t(i) * C, C, C, k, X);
                    to_half<1>(q_, X, b.n2, b.a2, C, k, a); dense<Out::Half>(q_, b.up.w, nullptr, a, C, 4 * C, k, y); dense<Out::Half>(q_, b.gate.w, nullptr, a, C, 4 * C, k, z); gated(q_, y, z, size_t(k) * 4 * C); dense<Out::Add>(q_, b.down.w, nullptr, y, 4 * C, C, k, X); } q_.wait_and_throw(); } }
    }
    sycl::queue q_; Carrier way_; Memory mem_; SafeTensors f_; Mat in_, noise_, out_, grow_[4]; std::vector<Block> stages_[4], last_; float* norm_ = nullptr; std::vector<float> mean_, deviation_;
};
} // namespace b4a::video
