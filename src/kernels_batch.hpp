// Prompt reading: the same model as kernels_hybrid.hpp, for hundreds of tokens per pass. The matrix work runs on the XMX units.
// One XMX instruction multiplies 8 weight rows by 8 tokens over 32 values, all as signed bytes. n is always a multiple of 32.
#pragma once
#include "kernels_hybrid.hpp"
#include <sycl/ext/intel/esimd.hpp>

namespace b4a {
namespace es = sycl::ext::intel::esimd;
#define B4A_ESIMD inline __attribute__((always_inline)) SYCL_ESIMD_FUNCTION
// Do not ask for 256 registers per thread here (grf_size<256>, -ze-opt-large-register-file): a test build that forced it hung the
// A770M and locked up the whole computer.
// The driver does not reject a launch the card cannot run, it hangs. So kernels with local memory start only through here, with the
// limits checked when compiling; check_device() compares them with the card, and tools/check_registers.py checks the built program.
constexpr int kMaxGroup = 64, kMaxSlm = 65536;
template <int WG, int SLM, class Fn> void launch_esimd(sycl::queue& q, size_t groups, Fn&& f) {
    static_assert(WG >= 1 && WG <= kMaxGroup && (WG & (WG - 1)) == 0, "work-group too large for this card"); static_assert(SLM > 0 && SLM <= kMaxSlm, "too much local memory for this card");
    if (groups == 0 || groups > (size_t(1) << 31) / WG) throw std::runtime_error("bad kernel launch: " + std::to_string(groups) + " groups of " + std::to_string(WG)); q.parallel_for(sycl::nd_range<1>(groups * WG, WG), std::forward<Fn>(f));
}
inline void check_device(const sycl::device& d) {
    const size_t g = d.get_info<sycl::info::device::max_work_group_size>(), m = d.get_info<sycl::info::device::local_mem_size>();
    if (g < size_t(kMaxGroup) || m < size_t(kMaxSlm)) throw std::runtime_error("this GPU allows groups of " + std::to_string(g) + " and " + std::to_string(m) + " bytes of local memory, too little for the prompt kernels; use --batch 0");
}

// int8 activations for XMX, 8 tokens together. Sub-block p of 32 values takes 256 bytes: [word][token], as the instruction wants it.
// Beside it are 16 floats: each token's scale, then each token's scale * sum of bytes. p = i * 16 + lane, the order of the packed weights.
struct ActB { uint8_t* q; float* s; ActB at(int token, int K) const { return {q + size_t(token / 8) * K * 8 + token % 8 * 4, s + size_t(token / 8) * (K / 2) + token % 8}; } };
template <int K> inline void store_block(const sycl::sub_group& sg, int ln, int sb, float a, float b, const ActB& o, float gain = 1.0f) {
    constexpr int I = sub_per_lane(K); const int p = sb % I * 16 + sb / I;
    const float mx = sycl::reduce_over_group(sg, sycl::fmax(sycl::fabs(a), sycl::fabs(b)), sycl::maximum<float>()), inv = mx > 0 ? 127.0f / mx : 0.0f;
    const int qa = int(sycl::rint(a * inv)), qb = int(sycl::rint(b * inv)), sum = sum_sg(sg, qa + qb); uint8_t* to = o.q + p * 256 + (ln >> 2) * 32 + (ln & 3);
    to[0] = uint8_t(qa); to[128] = uint8_t(qb); if (ln == 0) { const float d = gain * mx * (1.0f / 127.0f); o.s[p * 16] = d; o.s[p * 16 + 8] = d * float(sum); }
}

// ---- Unpacking weights.
template <int N> B4A_ESIMD es::simd<uint32_t, N> ld(const void* p) {  // N words from any word-aligned address
    const auto* w = static_cast<const uint32_t*>(p); constexpr int M = N >= 64 ? 64 : N >= 32 ? 32 : N >= 16 ? 16 : N >= 8 ? 8 : N >= 4 ? 4 : N >= 2 ? 2 : 1; es::properties al{es::alignment<4>};
    if constexpr (N == M) return es::block_load<uint32_t, N>(w, al);
    else { es::simd<uint32_t, N> r; r.template select<M, 1>(0) = es::block_load<uint32_t, M>(w, al); r.template select<N - M, 1>(M) = ld<N - M>(w + M); return r; }
}
using U8 = es::simd<uint32_t, 8>; using F8 = es::simd<float, 8>;
// One byte for each of 8 lanes: stored four sub-blocks to a word, or as plain bytes when each lane has only one.
template <int I> B4A_ESIMD U8 lane_bytes(const uint8_t* p, int i, int h) {
    if constexpr (I == 1) { es::simd<uint32_t, 2> w = ld<2>(p + h * 8); es::simd<uint8_t, 8> b = w.template bit_cast_view<uint8_t>(); return es::convert<uint32_t>(b); }
    else { U8 w = ld<8>(p + (i / 4 * 16 + h * 8) * 4); return (w >> (8 * (i & 3))) & 255; }
}
B4A_ESIMD U8 with_sign(U8 v, U8 nib) { U8 m = (nib * 0x00204081u) & 0x01010101u; return (v ^ ((m << 8) - m)) + m; }
// Two scales per 32 values become one: the bytes are rescaled to use the full int8 range. MAX bounds their size.
template <int MAX> B4A_ESIMD F8 one_scale(es::simd<uint32_t, 64>& v, F8 s0, F8 s1) {
    F8 big = es::max(es::abs(s0), es::abs(s1)), safe = big; safe.merge(1.0f, big == 0.0f); F8 k = es::inv(safe) * (256.0f * 127.0f / MAX);
    es::simd<int16_t, 8> f0 = es::convert<int16_t>(es::rnde<float, 8>(F8(s0 * k))), f1 = es::convert<int16_t>(es::rnde<float, 8>(F8(s1 * k)));
    es::simd<int16_t, 32> r0 = f0.template replicate_vs_w_hs<8, 1, 4, 0>(0), r1 = f1.template replicate_vs_w_hs<8, 1, 4, 0>(0);
#pragma unroll
    for (int j = 0; j < 8; j++) { auto b = v.template select<8, 1>(j * 8).template bit_cast_view<int8_t>(); es::simd<int16_t, 32> x = b; es::simd<int32_t, 32> y = j < 4 ? x * r0 : x * r1; y = (y + 128) >> 8; es::simd<int8_t, 32> z = es::convert<int8_t>(y); b = z; }
    return big * (MAX / 127.0f);
}

// Lanes 8 * h .. 8 * h + 7 of sub-block i of one row: 8 words of bytes per lane in v [word][lane], with value = ws * byte - wm.
template <auto F, int K> B4A_ESIMD void unpack(const uint8_t* row, int i, int h, const void* tab, es::simd<uint32_t, 64>& v, F8& ws, F8& wm) {
    constexpr int I = sub_per_lane(K); es::simd<uint32_t, 8> lane(uint32_t(h * 8), 1u); es::simd<uint16_t, 8> blk = es::convert<uint16_t>((lane * I + i) >> 3); wm = 0.0f;
    if constexpr (std::is_same_v<decltype(F), DFmt>) {
        constexpr int W = DTr<F>::words; auto w = ld<W * 16>(row + i * W * 64); auto word = [&](int k) SYCL_ESIMD_FUNCTION -> U8 { return w.template select<8, 1>(k * 16 + h * 8); };
        if constexpr (F == DFmt::Q8_0) {
#pragma unroll
            for (int k = 0; k < 8; k++) v.template select<8, 1>(k * 8) = word(k);
            es::simd<uint32_t, 4> s = ld<4>(row + off_scale<F>(K) + (i * 16 + h * 8) * 2); es::simd<half, 8> sh = s.template bit_cast_view<half>(); ws = es::convert<float>(sh);
        } else {
            constexpr int ND = K / 256 * (DTr<F>::mn ? 2 : 1); es::simd<uint32_t, ND / 2> dw = ld<ND / 2>(row + off_dd<F>(K)); es::simd<half, ND> dh = dw.template bit_cast_view<half>(); es::simd<float, ND> dd = es::convert<float>(dh);
            U8 sc = lane_bytes<I>(row + off_scale<F>(K), i, h);
            if constexpr (F == DFmt::IQ4_XS) {
                const auto* t = static_cast<const uint16_t*>(tab);
#pragma unroll
                for (int k = 0; k < 8; k++) { U8 b = word(k >> 1) >> (16 * (k & 1)), lo = (b & 255) * 2, hi = ((b >> 8) & 255) * 2; es::simd<uint16_t, 8> x = es::gather<uint16_t, 8>(t, lo), y = es::gather<uint16_t, 8>(t, hi); v.template select<8, 1>(k * 8) = es::convert<uint32_t>(x) | (es::convert<uint32_t>(y) << 16); }
                es::simd<int32_t, 8> s = sc; s = (s ^ 128) - 128; ws = es::convert<float>(s) * F8(dd.iselect(blk)); return;
            } else {
                constexpr int L = F == DFmt::Q3_K ? 2 : 4;
#pragma unroll
                for (int k = 0; k < 4; k++) { U8 a, b;
                    if constexpr (L == 2) { U8 x = word(2); a = ((word(0) >> (2 * k)) & 0x03030303u) | (((x >> k) & 0x01010101u) << 2); b = ((word(1) >> (2 * k)) & 0x03030303u) | (((x >> (k + 4)) & 0x01010101u) << 2); }
                    else { a = word(k) & 0x0F0F0F0Fu; b = (word(k) >> 4) & 0x0F0F0F0Fu; }
                    if constexpr (F == DFmt::Q5_K) { U8 x = word(4); a |= ((x >> k) & 0x01010101u) << 4; b |= ((x >> (k + 4)) & 0x01010101u) << 4; }
                    if constexpr (F == DFmt::Q6_K) { a |= ((word(4) >> (2 * k)) & 0x03030303u) << 4; b |= ((word(5) >> (2 * k)) & 0x03030303u) << 4; }
                    if constexpr (!DTr<F>::mn) { constexpr uint32_t bias = F == DFmt::Q6_K ? 0x20202020u : 0x04040404u; a = ((a | 0x80808080u) - bias) ^ 0x80808080u; b = ((b | 0x80808080u) - bias) ^ 0x80808080u; }
                    v.template select<8, 1>(k * 8) = a; v.template select<8, 1>(k * 8 + 32) = b; }
                if constexpr (DTr<F>::mn) { es::simd<uint16_t, 8> i0 = blk * 2, i1 = i0 + 1; ws = es::convert<float>(sc) * F8(dd.iselect(i0)); wm = es::convert<float>(lane_bytes<I>(row + off_min<F>(K), i, h)) * F8(dd.iselect(i1)); }
                else { es::simd<int32_t, 8> s0 = sc, s1 = lane_bytes<I>(row + off_scale<F>(K) + I * 16, i, h); s0 = (s0 ^ 128) - 128; s1 = (s1 ^ 128) - 128; F8 d = dd.iselect(blk); ws = one_scale<F == DFmt::Q6_K ? 32 : 4>(v, es::convert<float>(s0) * d, es::convert<float>(s1) * d); }
            }
        }
    } else {
        constexpr int W = Tr<F>::idx_words + sign_words<F>; auto w = ld<W * 16>(row + i * W * 64); U8 s = w.template select<8, 1>((W - 1) * 16 + h * 8), spare = 0, hi = 0, sc = 0; const auto* t = static_cast<const uint32_t*>(tab);
        constexpr int ND = F == Fmt::PTQ1_S ? K / 128 : K / 256; if constexpr (F == Fmt::PTQ1_S) blk = es::convert<uint16_t>((lane * I + i) >> 2); es::simd<uint32_t, ND / 2> dw = ld<ND / 2>(row + off_d<F>(K)); es::simd<half, ND> dh = dw.template bit_cast_view<half>(); es::simd<float, ND> dd = es::convert<float>(dh); F8 d = dd.iselect(blk);
        if constexpr (Tr<F>::hi_bytes) hi = lane_bytes<I>(row + off_hi<F>(K), i, h);
        if constexpr (Tr<F>::sc_bits == 8) sc = lane_bytes<I>(row + off_sc<F>(K), i, h);
        if constexpr (Tr<F>::sc_bits == 4) { if constexpr (I == 1) { es::simd<uint32_t, 1> x = ld<1>(row + off_sc<F>(K) + h * 4); U8 sh(0u, 4u); sc = (U8(uint32_t(x[0])) >> sh) & 15; } else { es::simd<uint32_t, 4> x = ld<4>(row + off_sc<F>(K) + h * 16); es::simd<uint16_t, 8> y = x.template bit_cast_view<uint16_t>(); sc = (es::convert<uint32_t>(y) >> (4 * i)) & 15; } }
        if constexpr (Tr<F>::ksign) { spare = (s >> 7) & 0x01010101u; s &= 0x7F7F7F7Fu; U8 p = s ^ (s >> 4); p ^= p >> 2; p ^= p >> 1; s |= (p & 0x01010101u) << 7; }
        if constexpr (!Tr<F>::wide) {
#pragma unroll
            for (int k = 0; k < 8; k++) { U8 q = w.template select<8, 1>((k >> 2) * 16 + h * 8), ix = (q >> (8 * (k & 3))) & 255; if constexpr (F == Fmt::IQ3_S || F == Fmt::PTQ1_S) ix |= ((hi >> k) & 1) << 8; U8 off = ix * 4; if constexpr (F == Fmt::PTQ1_S) { v.template select<8, 1>(k * 8) = es::gather<uint32_t, 8>(t, off); continue; } v.template select<8, 1>(k * 8) = with_sign(es::gather<uint32_t, 8>(t, off), (s >> (4 * k)) & 15); }
        } else {
            U8 q = w.template select<8, 1>(h * 8);
#pragma unroll
            for (int l = 0; l < 4; l++) { U8 ix = (q >> (8 * l)) & 255; if constexpr (F == Fmt::IQ2_S) ix |= ((hi >> (2 * l)) & 3) << 8; if constexpr (F == Fmt::IQ2_XS) ix |= ((spare >> (8 * l)) & 1) << 8; if constexpr (F == Fmt::IQ1_M) ix |= ((s >> (4 * l)) & 7) << 8; U8 off = ix * 8;
                es::simd<uint32_t, 16> g = es::gather<uint32_t, 16, 2>(t, off);
                if constexpr (F == Fmt::IQ1_M) { U8 down = ((s >> (4 * l + 3)) & 1) * 0x02020202u; for (int k = 0; k < 2; k++) { U8 x = g.template select<8, 1>(k * 8); x = (((x ^ 0x80808080u) + 0x01010101u) - down) ^ 0x80808080u; v.template select<8, 1>(l * 16 + k * 8) = x; } continue; }
                v.template select<8, 1>(l * 16) = with_sign(g.template select<8, 1>(0), (s >> (8 * l)) & 15); v.template select<8, 1>(l * 16 + 8) = with_sign(g.template select<8, 1>(8), (s >> (8 * l + 4)) & 15); }
        }
        if constexpr (F == Fmt::PTQ1_S) ws = d * (1.0f / kPtqUnit);
        else if constexpr (F == Fmt::IQ3_S) ws = d * es::convert<float>(sc * 2 + 1);
        else if constexpr (F == Fmt::IQ1_M) ws = one_scale<9>(v, d * 0.125f * es::convert<float>(U8(((s >> 16) & 7) * 2 + 1)), d * 0.125f * es::convert<float>(U8(((s >> 19) & 7) * 2 + 1)));
        else if constexpr (Tr<F>::sc_bits == 8) ws = one_scale<43>(v, d * 0.25f * (es::convert<float>(sc & 15) + 0.5f), d * 0.25f * (es::convert<float>(sc >> 4) + 0.5f));
        else ws = d * (es::convert<float>(((spare * 0x01020408u) >> 24) & 15) + 0.5f) * (Tr<F>::wide ? 0.25f : 0.5f);
    }
}
template <auto F> constexpr bool has_min() { if constexpr (std::is_same_v<decltype(F), DFmt>) return DTr<F>::mn != 0; else return false; }
template <auto F, int K> constexpr size_t row_stride() { if constexpr (std::is_same_v<decltype(F), DFmt>) return unit_bytes<F>(K); else return size_t(row_bytes<F>(K)); }

// One work-group multiplies 64 weight rows, as 8 tiles of 8, by up to 8 * T tokens. For every 512 values of the width its T threads
// first unpack the rows into local memory, then each thread multiplies 8 tokens by its share of the tiles. So weights are unpacked once
// per group, and each read of the activations serves up to 64 rows.
struct Share { int group, a, b; };  // a thread's group of 8 tokens and its tiles a .. b - 1
constexpr int kTileSlm = 8 * 4096 + 8 * 1024;
template <int T, int MIN> B4A_ESIMD Share share_of(int me, int groups) { int split = 1; while (split * 2 * groups <= T && split * 2 * MIN <= 8) split *= 2; const int g = me / split, per = 8 / split, a = me % split * per; return g < groups ? Share{g, a, a + per} : Share{-1, 0, 0}; }
// Tiles a .. a + N - 1 times 8 tokens over half h of one stage. x, xs: the tokens' blocks and scales.
template <int N, bool MN> B4A_ESIMD void multiply(int a, int h, const uint32_t* x, const float* xs, es::simd<float, 512>& acc) {
    for (int l = 0; l < 8; l++) {
        es::simd<uint32_t, 64> w = es::block_load<uint32_t, 64>(x + l * 64); es::simd<int8_t, 256> B = w.template bit_cast_view<int8_t>(); es::simd<float, 16> sx = es::block_load<float, 16>(xs + l * 16); F8 d = sx.template select<8, 1>(0), m = sx.template select<8, 1>(8);
#pragma unroll
        for (int t = 0; t < N; t++) {
            es::simd<int8_t, 256> A = es::slm_block_load<int8_t, 256>((a + t) * 4096 + h * 2048 + l * 256); es::simd<float, 16> sw = es::slm_block_load<float, 16>(8 * 4096 + (a + t) * 1024 + h * 512 + l * 64);
            es::simd<float, 64> f = es::convert<float>(es::simd<int32_t, 64>(es::xmx::dpas<8, 8, int32_t>(B, A)));
#pragma unroll
            for (int r = 0; r < 8; r++) { auto to = acc.template select<8, 1>(t * 64 + r * 8); F8 c = d * sw.template replicate_w<8, 1>(r); to += f.template select<8, 1>(r * 8) * c; if constexpr (MN) to -= m * sw.template replicate_w<8, 1>(8 + r); }
        }
    }
}
// row(t): where tile t begins, or null when there is none. q, s: my 8 tokens. acc: [tile - my.a][row][token].
template <auto F, int K, int T, class Row> B4A_ESIMD void product(sycl::nd_item<1>& it, Row row, const void* tab, const uint8_t* q, const float* s, const Share& my, es::simd<float, 512>& acc) {
    constexpr int I = sub_per_lane(K); constexpr size_t rb = row_stride<F, K>(); constexpr bool mn = has_min<F>(); const int me = int(it.get_local_linear_id()); acc = 0.0f;
    for (int i = 0; i < I; i++) {
        for (int u = me; u < 32; u += T) { const int t = u >> 2, r0 = (u >> 1 & 1) * 4, h = u & 1; const uint8_t* rows = row(t); if (!rows) continue;
#pragma unroll
            for (int c = 0; c < 4; c++) { const int r = r0 + c; es::simd<uint32_t, 64> v; F8 s, m; unpack<F, K>(rows + r * rb, i, h, tab, v, s, m); U8 lane(0u, 1u); es::slm_scatter<uint32_t, 64, 8>(U8(lane * 256 + uint32_t(t * 4096 + h * 2048 + r * 32)), v);
                U8 at = lane * 64 + uint32_t(8 * 4096 + t * 1024 + h * 512 + r * 4); es::slm_scatter<float, 8>(at, s); if constexpr (mn) es::slm_scatter<float, 8>(U8(at + 32), m); } }
        es::barrier();
        if (my.group >= 0) for (int h = 0; h < 2; h++) { const int p = i * 16 + h * 8; const auto* x = reinterpret_cast<const uint32_t*>(q) + p * 64; const float* xs = s + p * 16;
            switch (my.b - my.a) { case 8: multiply<8, mn>(my.a, h, x, xs, acc); break; case 4: multiply<4, mn>(my.a, h, x, xs, acc); break; case 2: multiply<2, mn>(my.a, h, x, xs, acc); break; default: multiply<1, mn>(my.a, h, x, xs, acc); } }
        if (i + 1 < I) es::barrier();
    }
}

// y[token][N] = W x for n tokens.
template <DFmt F, int K> void dense_batch(sycl::queue& q, const uint8_t* w, int N, ActB x, int n, float* y, const uint16_t* tab) {
    constexpr int T = 32; const int R = (N + 63) / 64, B = (n + T * 8 - 1) / (T * 8);
    launch_esimd<T, kTileSlm>(q, size_t(R) * B, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        es::slm_init<kTileSlm>(); const int g = int(it.get_group_linear_id()), r0 = g / B * 64, t0 = g % B * T * 8, tiles = std::min(8, (N - r0) / 8); const Share my = share_of<T, 1>(int(it.get_local_linear_id()), std::min(T, (n - t0) / 8));
        const int tok = t0 + std::max(0, my.group) * 8; const ActB mine{x.q + size_t(tok) * K, x.s + size_t(tok) * (K / 16)}; U8 t(uint32_t(tok), 1u); es::simd<float, 512> acc; const uint8_t* base = w + size_t(r0) * unit_bytes<F>(K);
        product<F, K, T>(it, [=](int k) SYCL_ESIMD_FUNCTION -> const uint8_t* { return k < tiles ? base + size_t(k) * 8 * unit_bytes<F>(K) : nullptr; }, tab, mine.q, mine.s, my, acc);
        for (int k = my.a; k < std::min(my.b, tiles); k++) es::scatter<float, 64, 8>(y, U8((t * N + uint32_t(r0 + k * 8)) * 4), es::simd<float, 64>(acc.template select<64, 1>((k - my.a) * 64)));
    });
}

// ---- Experts. A job is one expert and up to 128 of the (token, slot) pairs that chose it: entries first .. first + count - 1.
// An entry is token * U + slot, U being the experts per token. Each expert has a multiple of 8 entries, the last one repeated as needed, so that groups of 8 are whole.
// The experts' inputs and the values between the two kernels are kept in entry order.
struct Job { const uint8_t* at; int first, count; };
constexpr int kJob = 128;
B4A_ESIMD Job load_job(const Job* j) { auto w = ld<4>(j); return {reinterpret_cast<const uint8_t*>(uint64_t(uint32_t(w[0])) | uint64_t(uint32_t(w[1])) << 32), int(w[2]), int(w[3])}; }
// Writes 8 rows of 8 tokens as fp16, at the byte address given for each token.
B4A_ESIMD void store_rows(half* to, U8 at, es::simd<float, 64> acc) {
    es::simd<half, 64> o, a = es::convert<half>(acc);
#pragma unroll
    for (int r = 0; r < 8; r++) o.template select<8, 2>(r / 2 * 16 + r % 2) = a.template select<8, 1>(r * 8);
    es::scatter<uint32_t, 32, 4>(reinterpret_cast<uint32_t*>(to), at, es::simd<uint32_t, 32>(o.template bit_cast_view<uint32_t>()));
}
// Copies each entry's token from x to entry order.
template <int U> void collect(sycl::queue& q, const uint32_t* ent, int total, ActB x, ActB o) {  // U: experts per token
    q.parallel_for(sycl::range<1>(size_t(total / 8) * 4), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
        const size_t g = id[0] >> 2; U8 tok = ld<8>(ent + g * 8) / uint32_t(U), from = (tok >> 3) * 16384 + (tok & 7) * 4, sc = (tok >> 3) * 4096 + (tok & 7) * 4;
        for (int p = int(id[0] & 3) * 16, c = 0; c < 16; p++, c++) { es::simd<uint32_t, 64> v; es::simd<float, 16> s;
#pragma unroll
            for (int k = 0; k < 8; k++) v.template select<8, 1>(k * 8) = es::gather<uint32_t, 8>(reinterpret_cast<const uint32_t*>(x.q), U8(from + uint32_t(p * 256 + k * 32)));
            s.template select<8, 1>(0) = es::gather<float, 8>(x.s, U8(sc + uint32_t(p * 64))); s.template select<8, 1>(8) = es::gather<float, 8>(x.s, U8(sc + uint32_t(p * 64 + 32)));
            es::block_store<uint32_t, 64>(reinterpret_cast<uint32_t*>(o.q) + (g * 64 + p) * 64, v); es::block_store<float, 16>(o.s + (g * 64 + p) * 16, s); }
    });
}
template <auto F> void gate_up_batch(sycl::queue& q, const Job* jobs, int nj, ActB x, half* out, const void* tab) {
    constexpr int T = kJob / 8;
    launch_esimd<T, kTileSlm>(q, size_t(nj) * 16, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {  // even tiles: gate, odd tiles: up
        es::slm_init<kTileSlm>(); const int g = int(it.get_group_linear_id()), r0 = g % 16 * 32; const Job j = load_job(jobs + g / 16); const Share my = share_of<T, 2>(int(it.get_local_linear_id()), j.count / 8); const int e0 = j.first + std::max(0, my.group) * 8; constexpr size_t rb = row_stride<F, 2048>();
        U8 e(uint32_t(e0), 1u); es::simd<float, 512> acc; const uint8_t* base = j.at;
        product<F, 2048, T>(it, [=](int k) SYCL_ESIMD_FUNCTION -> const uint8_t* { return base + size_t((k & 1) * 512 + r0 + k / 2 * 8) * rb; }, tab, x.q + size_t(e0) * 2048, x.s + size_t(e0) * 128, my, acc);
        for (int k = my.a; k < my.b; k += 2) { es::simd<float, 64> a = acc.template select<64, 1>((k - my.a) * 64), u = acc.template select<64, 1>((k - my.a) * 64 + 64); u *= a * es::inv(es::simd<float, 64>(es::exp(es::simd<float, 64>(-a)) + 1.0f)); store_rows(out, U8(e * 1024 + uint32_t((r0 + k * 4) * 2)), u); }
    });
}
template <auto F> void down_batch(sycl::queue& q, const Job* jobs, int nj, const uint32_t* ent, const float* wt, size_t dn_off, ActB x, half* out, const void* tab) {
    constexpr int T = kJob / 8;
    launch_esimd<T, kTileSlm>(q, size_t(nj) * 32, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        es::slm_init<kTileSlm>(); const int g = int(it.get_group_linear_id()), r0 = g % 32 * 64; const Job j = load_job(jobs + g / 32); const Share my = share_of<T, 1>(int(it.get_local_linear_id()), j.count / 8); const int e0 = j.first + std::max(0, my.group) * 8;
        U8 en = ld<8>(ent + e0); es::simd<float, 512> acc; const uint8_t* base = j.at + dn_off + size_t(r0) * row_stride<F, 512>();
        product<F, 512, T>(it, [=](int k) SYCL_ESIMD_FUNCTION -> const uint8_t* { return base + size_t(k) * 8 * row_stride<F, 512>(); }, tab, x.q + size_t(e0) * 512, x.s + size_t(e0) * 32, my, acc); F8 w = es::gather<float, 8>(wt, U8(en * 4));
        for (int k = my.a; k < my.b; k++) { es::simd<float, 64> y = acc.template select<64, 1>((k - my.a) * 64) * w.template replicate<8>(); store_rows(out, U8(en * 4096 + uint32_t((r0 + k * 8) * 2)), y); }
    });
}
// int8 for entries a .. b - 1 of the values between the two kernels.
inline void quant_batch(sycl::queue& q, const half* v, int a, int b, ActB o) {
    q.parallel_for(sycl::nd_range<1>(size_t(b - a) * 256, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(), sb = sg.get_group_linear_id(), e = a + int(it.get_group_linear_id()); const half* x = v + size_t(e) * 512 + sb * 32; store_block<512>(sg, ln, sb, float(x[ln]), float(x[16 + ln]), o.at(e, 512)); });
}
// Adds up each token's U experts.
template <int U> void sum_batch(sycl::queue& q, const half* v, int n, float* y) {
    q.parallel_for(sycl::nd_range<1>(size_t(n) * 256, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const size_t t = it.get_global_linear_id() >> 4; float a[8];
        _Pragma("unroll") for (int j = 0; j < 8; j++) a[j] = 0; const size_t tok = t / 16, at = t % 16 * 128;
        _Pragma("unroll") for (int s = 0; s < U; s++) { const auto x = blk<half, 8>(sg, v + (tok * U + s) * 2048 + at); _Pragma("unroll") for (int j = 0; j < 8; j++) a[j] += float(x[j]); }
        sycl::vec<float, 8> o; _Pragma("unroll") for (int j = 0; j < 8; j++) o[j] = a[j]; sg.store<8>(sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(y + tok * 2048 + at), o); });
}

// Unquantized weights, 8 tokens per sub-group.
template <int K> void float_batch(sycl::queue& q, const float* w, int N, const float* x, int n, float* y) {
    const int B = n / 8;
    q.parallel_for(sycl::nd_range<1>(size_t(N) * B * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const int g = it.get_group_linear_id(), r = g / B, t0 = g % B * 8; float a[8]; _Pragma("unroll") for (int k = 0; k < 8; k++) a[k] = 0;
        for (int c = 0; c < K; c += 64) { const auto wv = blk<float, 4>(sg, w + size_t(r) * K + c); _Pragma("unroll") for (int k = 0; k < 8; k++) { const auto xv = blk<float, 4>(sg, x + size_t(t0 + k) * K + c); _Pragma("unroll") for (int j = 0; j < 4; j++) a[k] = sycl::mad(wv[j], xv[j], a[k]); } }
        _Pragma("unroll") for (int k = 0; k < 8; k++) { const float s = sum_sg(sg, a[k]); if (sg.get_local_linear_id() == 0) y[size_t(t0 + k) * N + r] = s; }
    });
}

// ---- Gated delta net. Every token is real, so the state is updated in place, token after token, with the state's rows in parallel.
template <int D, int KH, int VH> void gdn_conv_batch(sycl::queue& q, const float* in, const float* hist, const float* conv, float* out, int n, float eps) {
    constexpr int H = 2 * KH + VH, C = H * D; const float qs = 1.0f / sycl::sqrt(float(D));
    q.parallel_for(sycl::nd_range<1>(size_t(n) * H * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(), g = it.get_group_linear_id(), t = g / H, h = g % H; float v[D / 16], n2 = 0;
        _Pragma("unroll") for (int j = 0; j < D / 16; j++) { const int c = h * D + j * 16 + ln; float a = 0;
            _Pragma("unroll") for (int i = 0; i < 4; i++) a += (t + i < 3 ? hist[size_t(t + i) * C + c] : in[size_t(t + i - 3) * C + c]) * conv[4 * c + i]; v[j] = silu(a); n2 += v[j] * v[j]; }
        float s = 1; if (h < 2 * KH) { s = 1.0f / sycl::fmax(sycl::sqrt(sum_sg(sg, n2)), eps); if (h < KH) s *= qs; }
        _Pragma("unroll") for (int j = 0; j < D / 16; j++) out[size_t(t) * C + h * D + j * 16 + ln] = v[j] * s;
    });
}
// alpha and beta become the decay and the update strength.
inline void gdn_rates(sycl::queue& q, float* alpha, float* beta, const float* dt, const float* a, int VH, int n) {
    q.parallel_for(sycl::range<1>(size_t(n) * VH), [=](sycl::id<1> id) { const size_t i = id[0], h = i % VH; alpha[i] = sycl::exp(sycl::log1p(sycl::exp(alpha[i] + dt[h])) * a[h]); beta[i] = sigmoid(beta[i]); });
}
template <int D, int KH, int VH, bool BY_KEY = false> void gdn_state_batch(sycl::queue& q, const float* qkv, const float* decay, const float* rate, float* state, float* out, int n) {
    q.parallel_for(sycl::nd_range<1>(VH * D * 16, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(), t = it.get_global_linear_id() >> 4, h = t / D, r = t % D; constexpr int V = 8, C = (2 * KH + VH) * D; float* row = state + size_t(t) * D; auto s = blk<float, V>(sg, row);
        for (int i = 0; i < n; i++) { const float* x = qkv + size_t(i) * C; const auto k = blk<float, V>(sg, x + (KH + key_head<KH, VH, BY_KEY>(h)) * D), qq = blk<float, V>(sg, x + key_head<KH, VH, BY_KEY>(h) * D); const float f = decay[i * VH + h];
            float sk = 0; _Pragma("unroll") for (int j = 0; j < V; j++) { s[j] *= f; sk = sycl::mad(s[j], k[j], sk); } const float d = (x[(2 * KH + h) * D + r] - sum_sg(sg, sk)) * rate[i * VH + h];
            float o = 0; _Pragma("unroll") for (int j = 0; j < V; j++) { s[j] = sycl::mad(k[j], d, s[j]); o = sycl::mad(s[j], qq[j], o); } o = sum_sg(sg, o); if (ln == 0) out[size_t(i) * VH * D + t] = o; }
        sg.store<V>(sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(row), s);
    });
}

// ---- Attention. Queries are stored for XMX: [head][group of 8 tokens][word][token], their scales [head][group][scale][token].
// The 64 words are ordered so that those sharing a scale are adjacent: value 16 * w + 4 * i + b is byte b of word kv_word(w, i).
template <KvQ F> constexpr int kv_word(int w, int i) { return F == KvQ::Int8 ? w * 4 + i : F == KvQ::Int4 ? (w >> 2) * 16 + i * 4 + (w & 3) : (w >> 3) * 32 + i * 8 + (w & 7); }
// keys_only: just write the cache, when nothing reads the result.
template <int D, int H, int KVH, int ROT, KvQ KF, KvQ VF> void attn_prepare_batch(sycl::queue& q, const float* qg, const float* kin, const float* vin, const float* qn, const float* kn, float eps, const Step<ROT>* st, uint32_t* qout, float* qscale, KvHalf kc, KvHalf vc, int n, bool keys_only) {
    const int P = keys_only ? 2 * KVH : H + 2 * KVH;
    q.parallel_for(sycl::nd_range<1>(size_t(n) * P * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(), all = it.get_group_linear_id(), tok = all / P, g = all % P + (keys_only ? H : 0); const Step<ROT>* me = st + tok; const int pos = me->pos; constexpr int V = D / 16, R = ROT / 32; float v[V];
        const bool isv = g >= H + KVH, isq = g < H; const int h = isq ? g : isv ? g - H - KVH : g - H; const float* in = isq ? qg + (size_t(tok) * H + g) * 2 * D : (isv ? vin : kin) + (size_t(tok) * KVH + h) * D;
        _Pragma("unroll") for (int j = 0; j < V; j++) v[j] = in[j * 16 + ln];
        if (isv) { store_kv<VF>(sg, ln, v, vc.row<VF, KVH>(pos, h), vc.scale<VF, KVH>(pos, h)); return; }
        const float* w = isq ? qn : kn; float n2 = 0; _Pragma("unroll") for (int j = 0; j < V; j++) n2 += v[j] * v[j];
        const float r = sycl::rsqrt(sum_sg(sg, n2) / D + eps); _Pragma("unroll") for (int j = 0; j < V; j++) v[j] *= r * w[j * 16 + ln];
        _Pragma("unroll") for (int j = 0; j < R; j++) { const float c = me->c[j * 16 + ln], s = me->s[j * 16 + ln], x0 = v[j], x1 = v[j + R]; v[j] = x0 * c - x1 * s; v[j + R] = x0 * s + x1 * c; }
        if (!isq) { store_kv<KF>(sg, ln, v, kc.row<KF, KVH>(pos, h), kc.scale<KF, KVH>(pos, h)); return; }
        if constexpr (kv_rotated(KF)) rotate_in(sg, ln, v); constexpr int G = kv_scales(KF), J = 16 / G; const size_t block = size_t(h) * (n / 8) + tok / 8; int8_t* o = reinterpret_cast<int8_t*>(qout + block * 512); float* os = qscale + block * 32;
        _Pragma("unroll") for (int a = 0; a < G; a++) { float m = 0; _Pragma("unroll") for (int j = 0; j < J; j++) m = sycl::fmax(m, sycl::fabs(v[a * J + j])); m = sycl::reduce_over_group(sg, m, sycl::maximum<float>()) * (1.0f / 127.0f); const float inv = m > 0 ? 1.0f / m : 0.0f;
            _Pragma("unroll") for (int j = 0; j < J; j++) { const int x = a * J + j; o[(kv_word<KF>(x, ln >> 2) * 8 + (tok & 7)) * 4 + (ln & 3)] = int8_t(sycl::rint(v[x] * inv)); } if (ln == 0) os[a * 8 + (tok & 7)] = m * (1.0f / 16.0f); }
    });
}

// values4() of kernels_hybrid.hpp for N words at once.
template <KvQ F, int N> B4A_ESIMD es::simd<uint32_t, N> values4v(es::simd<uint32_t, N> lo, es::simd<uint32_t, N> hi, int i) {
    constexpr uint32_t one = 0x01010101u; es::simd<uint32_t, N> a = (lo >> (2 * i)) & one, b = (lo >> (2 * i + 1)) & one;
    if constexpr (F == KvQ::Int4) { es::simd<uint32_t, N> u = a + 2 * b + 4 * ((hi >> (2 * i)) & (3 * one)); return ((u | (128 * one)) - 8 * one) ^ (128 * one); }
    else { es::simd<uint32_t, N> m, s;
        if constexpr (F == KvQ::TQ2) { m = (3 * one) ^ (a | (a << 3)); s = b; }  // 3, 10
        else if constexpr (F == KvQ::TQ3) { es::simd<uint32_t, N> x = (hi >> (4 * i)) & 15; x |= x << 7; x |= x << 14; s = x & one; a = (a << 8) - a; b = (b << 8) - b; m = (11 * one) ^ (a & (41 * one)) ^ (b & (54 * one)) ^ (a & b & (118 * one)); }  // 11, 34, 61, 98
        else {  // 6, 18, 31, 44, 58, 75, 97, 127 without a multiplication, which is slow on this card: each bit of a level is an XOR of a, b, d and their products
            auto wide = [](es::simd<uint32_t, N> x) SYCL_ESIMD_KERNEL { return es::simd<uint32_t, N>((x << 8) - x); }; es::simd<uint32_t, N> d = wide((hi >> (2 * i)) & one); s = (hi >> (2 * i + 1)) & one; a = wide(a); b = wide(b);
            constexpr es::bfn_t mix = es::bfn_t::x ^ (es::bfn_t::y & es::bfn_t::z); auto add = [&](es::simd<uint32_t, N> v, uint32_t c) SYCL_ESIMD_KERNEL { m = es::bfn<mix>(m, v, es::simd<uint32_t, N>(c)); }; es::simd<uint32_t, N> ab = a & b;
            m = 6 * one; add(a, 20 * one); add(b, 25 * one); add(ab, 39 * one); add(d, 60 * one); add(a & d, 101 * one); add(b & d, 66 * one); add(ab & d, 72 * one); return es::simd<uint32_t, N>((m ^ es::simd<uint32_t, N>((s << 8) - s)) + s); }
        return (m ^ ((s << 8) - s)) + s; }
}

// One work-group takes one head and 64 tokens through the whole history, 128 positions per round. The group first
// copies the round's keys, and later its values, to local memory as signed bytes, so the cache is read once for all 64 tokens.
// Every 16 tokens have a team of 16 threads. Each thread first scores 8 positions and turns the scores into weights in local
// memory, then sums 16 of the 256 value channels over all positions.
// Softmax runs against the largest score so far. Weights below 1e-7 of it (1e-9 when more than 8,192 rows are read) count as zero, and rows with only such weights are skipped.
// R: fp16 or bf16, for the weights and the values they multiply.
// One cached row as 64 words of signed bytes: in the word order of the queries (QUERY), or plain.
template <KvQ F, bool QUERY> B4A_ESIMD es::simd<uint32_t, 64> cached_row(const uint8_t* p) {
    if constexpr (F == KvQ::Int8) return ld<64>(p);
    else { es::simd<uint32_t, 16> lo = ld<16>(p), hi = 0; es::simd<uint32_t, 64> w;
        if constexpr (F == KvQ::TQ3) { es::simd<uint32_t, 8> x = ld<8>(p + 64); es::simd<uint16_t, 16> y = x.template bit_cast_view<uint16_t>(); hi = es::convert<uint32_t>(y); } else if constexpr (F != KvQ::TQ2) hi = ld<16>(p + 64);
#pragma unroll
        for (int i = 0; i < 4; i++) { es::simd<uint32_t, 16> u = values4v<F, 16>(lo, hi, i);
            if constexpr (!QUERY) w.template select<16, 4>(i) = u;
            else { constexpr int WG = 16 / kv_scales(F);
#pragma unroll
                for (int a = 0; a < 16 / WG; a++) w.template select<WG, 1>(a * WG * 4 + i * WG) = u.template select<WG, 1>(a * WG); } }
        return w; }
}
template <class R, int D, int H, int KVH, KvQ KF, KvQ VF, bool TELL = false> void attn_batch(sycl::queue& q, const uint32_t* qi, const float* qs, KvHalf kc, KvHalf vc, int p0, int n, float* out, const uint32_t* bits = nullptr, float* tops = nullptr, float* sums = nullptr) {  // TELL, tops, sums: each token's and head's largest score and sum of weights, for joining this with rows that lie elsewhere (rotquant.hpp). bits: which blocks of 4 positions each token may see, [128 positions][token]
    // In a long cache weights count down to 1e-9 of the largest, as in kernels_team.hpp. The gain keeps them exact in fp16, and cancels out in the division by the sum.
    const bool fine = p0 + n > 8192; const float cut = fine ? -20.7f : -16.1f, gain = fine ? 32768.0f : 1.0f;
    static_assert(D == 256); const int NB = n / 16, NG = (NB + 3) / 4;
    launch_esimd<64, 4 * 6400 + 32768>(q, size_t(NG) * H, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        constexpr int TEAM = 6400, ROWS = 4 * TEAM; es::slm_init<ROWS + 32768>(); constexpr int G = kv_scales(KF), ST = 8 / G, VG = kv_scales(VF); constexpr float none = -std::numeric_limits<float>::infinity();
        const int g = int(it.get_group_linear_id()), id = int(it.get_local_linear_id()), me = id & 15, h = g % H, nb = g / H * 4 + (id >> 4), MX = (id >> 4) * TEAM, SUM = MX + 1024, ANY = MX + 2048, WT = MX + 2304, kvh = h / (H / KVH), p1 = p0 + nb * 16, last = p1 + 15, end = p0 + std::min(n, g / H * 64 + 64) - 1; const size_t block = size_t(h) * (NB * 2) + nb * 2; const uint32_t* Q = qi + block * 512; const bool on = nb < NB;
        es::simd<float, 64> qsc;
        if (on) {
#pragma unroll
            for (int t = 0; t < 2; t++) qsc.template select<32, 1>(t * 32) = es::block_load<float, 32>(qs + (block + t) * 32); }
        es::simd<float, 256> acc = 0.0f; es::simd<float, 16> M = none, S = 0.0f; es::simd<int, 16> tp(p1, 1);  // acc: [group of 8 tokens][channel][token]
        for (int base = 0; base <= end; base += 128) { const int p = base + me * 8; const bool work = on && p <= last;
            es::simd<uint32_t, 16> sees = 0xFFFFFFFFu; if (bits) { es::simd<uint32_t, 64> all = es::block_load<uint32_t, 64>(bits + size_t(base / 128) * n + g / H * 64, es::properties{es::alignment<4>}); es::simd<uint32_t, 16> any = all.template select<16, 1>(0) | all.template select<16, 1>(16) | all.template select<16, 1>(32) | all.template select<16, 1>(48);
                es::simd<uint32_t, 8> a8 = any.template select<8, 1>(0) | any.template select<8, 1>(8); es::simd<uint32_t, 4> a4 = a8.template select<4, 1>(0) | a8.template select<4, 1>(4); if ((uint32_t(a4[0]) | uint32_t(a4[1]) | uint32_t(a4[2]) | uint32_t(a4[3])) == 0) continue;  /* by hand: es::reduce with bit_or gives a wrong answer here */ sees = all.template select<16, 1>((id >> 4) * 16); }  // none of the 64 tokens looks here
#pragma unroll
            for (int r = 0; r < 2; r++) { const int x = id * 2 + r; if (base + x > end) break; es::simd<uint32_t, 64> w = cached_row<KF, true>(reinterpret_cast<const uint8_t*>(kc.row<KF, KVH>(base + x, kvh))), v;  // [8 positions][step][position][word]
#pragma unroll
                for (int k = 0; k < 8; k++) v.template select<8, 1>(k * 8) = w.template select<8, 8>(k);
                U8 at(uint32_t(ROWS + x / 8 * 2048 + x % 8 * 32), 256u); es::slm_scatter<uint32_t, 64, 8>(at, v); }
            es::barrier();
            es::simd<float, 128> s = 0.0f; es::simd<float, 16> m = none;  // s: [position][token]
            if (work) {
                { es::simd<uint32_t, 4 * KVH * G> kw = ld<4 * KVH * G>(kc.scale<KF, KVH>(p, 0)); es::simd<half, 8 * KVH * G> kh16 = kw.template bit_cast_view<half>();
                    for (int a = 0; a < G; a++) {
                        es::simd<half, 8> sh = kh16.template select<8, KVH * G>(kvh * G + a); F8 sc = es::convert<float>(sh);
                        es::simd<int32_t, 128> o = 0;
#pragma unroll
                        for (int d = 0; d < ST; d++) { es::simd<int8_t, 256> A = es::slm_block_load<int8_t, 256>(ROWS + me * 2048 + (a * ST + d) * 256);
#pragma unroll
                            for (int t = 0; t < 2; t++) { es::simd<uint32_t, 64> b = es::block_load<uint32_t, 64>(Q + t * 512 + (a * ST + d) * 64); o.template select<64, 1>(t * 64) = es::xmx::dpas<8, 8, int32_t>(es::simd<int32_t, 64>(o.template select<64, 1>(t * 64)), es::simd<int8_t, 256>(b.template bit_cast_view<int8_t>()), A); } }
#pragma unroll
                        for (int t = 0; t < 2; t++) { F8 qf = qsc.template select<8, 1>(t * 32 + a * 8); es::simd<float, 64> f = es::convert<float>(es::simd<int32_t, 64>(o.template select<64, 1>(t * 64)));
#pragma unroll
                            for (int r = 0; r < 8; r++) s.template select<8, 1>(r * 16 + t * 8) += f.template select<8, 1>(r * 8) * (qf * float(sc[r])); } } }
                if (base + 127 > p1)
#pragma unroll
                    for (int k = 0; k < 8; k++) s.template select<16, 1>(k * 16).merge(es::simd<float, 16>(none), tp < p + k);
                if (bits)  // very low instead of -inf, so that differences stay finite
#pragma unroll
                    for (int k = 0; k < 2; k++) { es::simd_mask<16> hidden = ((sees >> (me * 2 + k)) & 1) == 0;
#pragma unroll
                        for (int j = 0; j < 4; j++) s.template select<16, 1>((k * 4 + j) * 16).merge(es::simd<float, 16>(-1e30f), hidden); }
#pragma unroll
                for (int k = 0; k < 8; k++) m = es::max(m, es::simd<float, 16>(s.template select<16, 1>(k * 16)));
            }
            es::slm_block_store<float, 16>(MX + me * 64, m); es::barrier();
            es::simd<float, 16> top = M;
#pragma unroll
            for (int t = 0; t < 16; t++) top = es::max(top, es::slm_block_load<float, 16>(MX + t * 64));
            es::simd<float, 16> keep = es::exp(M - top); keep.merge(0.0f, M == none); M = top; es::simd<float, 16> mine = 0.0f; int any = 0;
            if (work) { es::simd<R, 128> w;  // [group of 8 tokens][position pair][token][2]
#pragma unroll
                for (int k = 0; k < 8; k++) { es::simd<float, 16> x = es::simd<float, 16>(s.template select<16, 1>(k * 16)) - top; es::simd_mask<16> off = x < cut; x = es::exp(es::max(x, -24.0f)) * gain; x.merge(0.0f, off); mine += x; es::simd<R, 16> y = es::convert<R>(x);
#pragma unroll
                    for (int t = 0; t < 2; t++) w.template select<8, 2>(t * 64 + k / 2 * 16 + k % 2) = y.template select<8, 1>(t * 8); }
                any = es::hmax<float>(mine) > 0.0f;
#pragma unroll
                for (int t = 0; t < 2; t++) es::slm_block_store<uint32_t, 32>(WT + me / 2 * 512 + t * 256 + (me & 1) * 128, es::simd<uint32_t, 32>(w.template select<64, 1>(t * 64).template bit_cast_view<uint32_t>()));
            }
            es::slm_block_store<float, 16>(SUM + me * 64, mine); es::slm_block_store<int, 1>(ANY + me * 4, es::simd<int, 1>(any)); es::barrier();
            S *= keep; es::simd<int, 16> some = es::slm_block_load<int, 16>(ANY);
#pragma unroll
            for (int t = 0; t < 2; t++) { F8 k = keep.template select<8, 1>(t * 8);
#pragma unroll
                for (int c = 0; c < 16; c++) acc.template select<8, 1>(t * 128 + c * 8) *= k; }
            es::simd<int, 16> used = some;
#pragma unroll
            for (int t = 0; t < 4; t++) used |= es::slm_block_load<int, 16>(t * TEAM + 2048);
            if (const int b = id >> 3; used[2 * b] | used[2 * b + 1])
#pragma unroll
                for (int r = 0; r < 2; r++) { const int x = id * 2 + r; if (base + x > end) break; es::simd<uint32_t, 64> w = cached_row<VF, false>(reinterpret_cast<const uint8_t*>(vc.row<VF, KVH>(base + x, kvh))), v;  // [16 positions][16 channels][position]
#pragma unroll
                    for (int k = 0; k < 4; k++) v.template select<16, 1>(k * 16) = w.template select<16, 4>(k);
                    es::simd<uint32_t, 16> at(uint32_t(ROWS + b * 4096 + x % 16 * 16), 256u); es::slm_scatter<uint32_t, 64, 4>(at, v); }
            es::barrier();
            if (on) for (int b = 0; b < 8; b++) { if (!(some[2 * b] | some[2 * b + 1])) continue; S += es::slm_block_load<float, 16>(SUM + b * 128) + es::slm_block_load<float, 16>(SUM + b * 128 + 64); const int pv = base + b * 16;
                es::simd<uint32_t, 8 * KVH * VG> vw = ld<8 * KVH * VG>(vc.scale<VF, KVH>(pv, 0)); es::simd<half, 16 * KVH * VG> vh = vw.template bit_cast_view<half>(); es::simd<half, 16> vs16 = vh.template select<16, KVH * VG>(kvh * VG + me / (16 / VG)); es::simd<float, 16> vs = es::convert<float>(vs16);
                es::simd<int8_t, 256> u = es::slm_block_load<int8_t, 256>(ROWS + b * 4096 + me * 256);  // [position][channel]
                es::simd<R, 256> A;  // [channel][position]
#pragma unroll
                for (int c = 0; c < 16; c++) { es::simd<int8_t, 16> x = u.template select<16, 16>(c); A.template select<16, 1>(c * 16) = es::convert<R>(es::simd<float, 16>(es::convert<float>(x) * vs)); }
#pragma unroll
                for (int t = 0; t < 2; t++) { es::simd<uint32_t, 64> wr = es::slm_block_load<uint32_t, 64>(WT + b * 512 + t * 256); es::simd<R, 128> w = wr.template bit_cast_view<R>();
#pragma unroll
                    for (int c = 0; c < 2; c++) { es::simd<float, 64> old = acc.template select<64, 1>(t * 128 + c * 64); acc.template select<64, 1>(t * 128 + c * 64) = es::xmx::dpas<8, 8, float>(old, w, es::simd<R, 128>(A.template select<128, 1>(c * 128))); } } }
            es::barrier();  // before the next keys replace the values
        }
        if (!on) return;
        es::simd<float, 16> one = es::inv(S); if constexpr (TELL) if (me == 0) { es::simd<uint32_t, 16> at((nb * 16 * H + h) * 4, uint32_t(H * 4)); es::scatter<float, 16>(tops, at, M); es::scatter<float, 16>(sums, at, es::simd<float, 16>(S * (1.0f / gain))); }
#pragma unroll
        for (int t = 0; t < 2; t++) { F8 k = one.template select<8, 1>(t * 8); es::simd<uint32_t, 8> at(uint32_t(((nb * 16 + t * 8) * H + h) * D + me * 16) * 4, uint32_t(H * D * 4));
#pragma unroll
            for (int c = 0; c < 16; c++) acc.template select<8, 1>(t * 128 + c * 8) *= k;
            es::scatter<float, 64, 8>(out, at, es::simd<float, 64>(acc.template select<64, 1>(t * 128))); es::scatter<float, 64, 8>(out, es::simd<uint32_t, 8>(at + 32), es::simd<float, 64>(acc.template select<64, 1>(t * 128 + 64))); }
    });
}
// Undoes the rotation of the values, applies the sigmoid gate, and quantizes for the output projection.
template <int D, int H, KvQ VF, class Act = ActB> void attn_out_batch(sycl::queue& q, const float* qg, const float* in, int n, Act act) {
    q.parallel_for(sycl::nd_range<1>(size_t(n) * H * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(); const size_t h = it.get_group_linear_id(), tok = h / H; constexpr int V = D / 16; float v[V]; _Pragma("unroll") for (int j = 0; j < V; j++) v[j] = in[h * D + j * 16 + ln];
        if constexpr (kv_rotated(VF)) rotate_out(sg, ln, v); _Pragma("unroll") for (int j = 0; j < V; j++) v[j] *= sigmoid(qg[(2 * h + 1) * D + j * 16 + ln]);
        if constexpr (std::is_same_v<Act, float*>) { _Pragma("unroll") for (int j = 0; j < V; j++) act[h * D + j * 16 + ln] = v[j]; }
        else _Pragma("unroll") for (int m = 0; m < D / 32; m++) store_block<H * D>(sg, ln, int(h % H) * (D / 32) + m, v[2 * m], v[2 * m + 1], act.at(int(tok), H * D));
    });
}
} // namespace b4a
