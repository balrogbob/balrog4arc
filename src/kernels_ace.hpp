// Kernels for ACE-Step 1.5, the music model. All its parts are layers of one kind: 16 heads of 128 for queries, 8 for keys and values, and a gated feed-forward.
// The int8 matrices and the bytes that go into them are MOSS-Image's (kernels_moss.hpp); here are the same in fp16, which the music model needs to stay close to the
// original, the attention, which has to know several shapes, and the kernels for two tokens at a time, which the song planner needs.
#pragma once
#include "kernels_moss.hpp"

namespace b4a::ace {
using namespace moss;
constexpr int QH = 16, VH = 8, QW = QH * HD, VW = VH * HD;  // heads of the queries, of keys and values, and their widths

template <int N> MOSS_FN void store_half(half* p, es::simd<float, N> v) { es::simd<half, N> o = es::convert<half>(v); es::block_store<uint32_t, N / 2>(reinterpret_cast<uint32_t*>(p), es::simd<uint32_t, N / 2>(o.template bit_cast_view<uint32_t>()), es::properties{es::alignment<STORE>}); }
// Between a feed-forward's two matrices the numbers are kept at a sixteenth: the planner reaches 102,206, more than fp16 can hold. matrix<K, Tail::Swish> does the same.
constexpr float SMALL = moss::SWISH_SCALE, BACK = 1.0f / SMALL;
// Which keys a query sees: all n, those up to itself, those at most 128 away, or those in its own group of 5.
enum class See { All, Past, Near, Five, Six };

MOSS_FN es::simd<uint32_t, 64> head_row(const half* p, const float* w, const float* turn) {  // normalized, scaled and turned by its position
    es::simd<float, 128> v = es::convert<float>(loadh<128>(p)); es::simd<float, 1> m = es::reduce<float>(es::simd<float, 128>(v * v), std::plus<>()) * (1.0f / HD) + 1e-6f; m = es::rsqrt(m); const float r = m[0]; v *= r;
    v.template select<64, 1>(0) *= loadf<64>(w); v.template select<64, 1>(64) *= loadf<64>(w + 64);
    if (turn) { es::simd<float, 64> co = loadf<64>(turn), si = loadf<64>(turn + 64), a = v.template select<64, 1>(0), b = v.template select<64, 1>(64); v.template select<64, 1>(0) = a * co - b * si; v.template select<64, 1>(64) = b * co + a * si; }
    es::simd<half, 128> o = es::convert<half>(v); return o.template bit_cast_view<uint32_t>();
}
// in: [token][stride]. qs [head][q / 8][d / 16][q % 8][16]. rope: [token][cos of 64, sin of 64], or nothing. qw holds the factor 1 / sqrt(128).
inline sycl::event queries(sycl::queue& q, const half* in, int stride, const float* qw, const float* rope, int T, half* qs) {
    return launch<1, 0>(q, size_t(QH) * (T / 8), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const int id = int(it.get_global_linear_id()), h = id / (T / 8), t0 = id % (T / 8) * 8; es::simd<uint32_t, 64> i(0u, 1u), at = (i >> 3) * 256u + (i & 7u) * 4u;
        for (int t = t0; t < t0 + 8; t++) scatter64(reinterpret_cast<uint32_t*>(qs + (size_t(h) * T + t0) * HD), es::simd<uint32_t, 64>(at + uint32_t(t & 7) * 32u), head_row(in + size_t(t) * stride + h * HD, qw, rope ? rope + size_t(t) * HD : nullptr)); });
}
// in: [token][stride] with the keys' 1024 numbers and then the values'. room: how many keys there is place for, a multiple of 16.
//   ks [head][k / 8][d / 16][pair][k % 8][2]   vs, bf16 [head][k / 16][c / 8][pair of keys][c % 8][2]
inline sycl::event keys(sycl::queue& q, const half* in, int stride, const float* kw, const float* rope, int T, int room, half* ks, bf16* vs) {
    return launch<1, 0>(q, size_t(VH) * (T / 16), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const int id = int(it.get_global_linear_id()), h = id / (T / 16), t0 = id % (T / 16) * 16; const size_t plane = size_t(room) * HD; es::simd<uint32_t, 64> i(0u, 1u), step = (i >> 3) * 256u, low = i & 7u;
        for (int t = t0; t < t0 + 16; t++) scatter64(reinterpret_cast<uint32_t*>(ks + h * plane + size_t(t / 8) * 8 * HD), es::simd<uint32_t, 64>(step + low * 32u + uint32_t(t & 7) * 4u), head_row(in + size_t(t) * stride + h * HD, kw, rope ? rope + size_t(t) * HD : nullptr));
        for (int t = t0; t < t0 + 16; t += 2) { es::simd<bf16, 256> z;
#pragma unroll
            for (int k = 0; k < 2; k++) { es::simd<float, 128> v = es::convert<float>(loadh<128>(in + size_t(t + k) * stride + VW + h * HD)); z.template select<128, 2>(k) = es::convert<bf16>(v); }
            auto d = z.template bit_cast_view<uint32_t>(); uint32_t* to = reinterpret_cast<uint32_t*>(vs + h * plane + size_t(t0) * HD); es::simd<uint32_t, 64> at = step + uint32_t((t & 15) / 2 * 32) + low * 4u;
            scatter64(to, at, es::simd<uint32_t, 64>(d.template select<64, 1>(0))); scatter64(to, es::simd<uint32_t, 64>(at + 2048u), es::simd<uint32_t, 64>(d.template select<64, 1>(64))); } });
}
// MOSS-Image's attention, with a head of keys for every two of queries, and for each query only the keys it may see. A work-group takes 64 queries of a head, 128 keys
// at a time: its 32 threads first score 32 queries against 8 keys each, then sum 8 channels each. The largest score so far is kept. T: queries, n of keys, room: as above.
// GROUP: 5 or 6 for See::Five and See::Six, 0 for the others.
template <int GROUP> inline sycl::event attention_of(sycl::queue& q, const half* qs, int T, const half* ks, const bf16* vs, int n, int room, See see, half* out) {
    const int B = T / 64;
    return launch<32, kAttSlm>(q, size_t(QH) * B, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        es::slm_init<kAttSlm>(); const int g = int(it.get_group_linear_id()), me = int(it.get_local_linear_id()), h = g / B, q0 = g % B * 64, part = me >> 4, mine = me & 15;
        const size_t plane = size_t(room) * HD; const half *Q = qs + (size_t(h) * T + q0) * HD, *K = ks + h / 2 * plane + size_t(mine) * 8 * HD; const bf16* V = vs + h / 2 * plane + mine * 128;
        { es::simd<uint32_t, 64> a = es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(Q + me * 256)), b = es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(Q + me * 256 + 128)); es::slm_block_store<uint32_t, 64>(me * 512, a); es::slm_block_store<uint32_t, 64>(me * 512 + 256, b); }
        es::barrier();
        es::simd<int, 32> row(q0 + part * 32, 1), lo = 0, hi = n; int first = 0, last = n;  // the keys from lo to before hi; first and last: over the whole group
        if constexpr (GROUP > 0) {
#pragma unroll
            for (int r = 0; r < 32; r++) { const int a = (q0 + part * 32 + r) / GROUP * GROUP; lo[r] = a; hi[r] = a + GROUP < n ? a + GROUP : n; }
            first = q0 >= GROUP ? q0 - GROUP + 1 : 0; last = q0 + 63 + GROUP < n ? q0 + 63 + GROUP : n; }
        else if (see == See::Past) { hi = es::min(hi, es::simd<int, 32>(row + 1)); last = q0 + 64 < n ? q0 + 64 : n; }
        else if (see == See::Near) { lo = es::max(lo, es::simd<int, 32>(row - 128)); hi = es::min(hi, es::simd<int, 32>(row + 129)); first = q0 > 128 ? q0 - 128 : 0; last = q0 + 192 < n ? q0 + 192 : n; }
        const int least = es::hmax<int>(lo), most = es::hmin<int>(hi);
        es::simd<float, 256> acc = 0.0f; es::simd<float, 32> S = 0.0f, best = -1e30f;
        for (int st = first / 128; st < (last + 127) / 128; st++) {
            { es::simd<float, 256> s = 0.0f;  // [8 queries][query][key]
#pragma unroll
            for (int d = 0; d < 8; d++) { es::simd<uint32_t, 64> raw = es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(K + size_t(st) * 128 * HD + d * 128)); es::simd<half, 128> kk = raw.template bit_cast_view<half>();
#pragma unroll
                for (int b = 0; b < 4; b++) { es::simd<uint32_t, 64> qr = es::slm_block_load<uint32_t, 64>(((part * 4 + b) * 8 + d) * 256); s.template select<64, 1>(b * 64) = macs<float>(es::simd<float, 64>(s.template select<64, 1>(b * 64)), kk, es::simd<half, 128>(qr.template bit_cast_view<half>())); } }
            const int k0 = st * 128 + mine * 8;
            if (k0 < least || k0 + 8 > most)
#pragma unroll
                for (int k = 0; k < 8; k++) { es::simd_mask<32> hid = (lo > k0 + k) | (hi <= k0 + k); es::simd<float, 32> c = s.template select<32, 8>(k); c.merge(-1e30f, hid); s.template select<32, 8>(k) = c; }
            { es::simd<float, 32> top;
#pragma unroll
                for (int r = 0; r < 32; r++) top[r] = es::hmax<float>(es::simd<float, 8>(s.template select<8, 1>(r * 8)));
                es::slm_block_store<float, 32>(32768 + me * 128, top); es::barrier(); top = best;
#pragma unroll
                for (int k = 0; k < 16; k++) top = es::max(top, es::slm_block_load<float, 32>(32768 + (part * 16 + k) * 128));
                es::simd<float, 32> less = es::exp(es::max(es::simd<float, 32>(best - top), es::simd<float, 32>(-86.0f))); S *= less; best = top; top = es::max(top, es::simd<float, 32>(-1e29f));  // a query that has seen no key yet: none may count
#pragma unroll
                for (int r = 0; r < 32; r++) { const float f = less[r], o = top[r]; acc.template select<8, 1>(r * 8) *= f; s.template select<8, 1>(r * 8) -= o; } }
#pragma unroll
            for (int b = 0; b < 4; b++) { es::simd<float, 64> e = s.template select<64, 1>(b * 64); es::simd_mask<64> low = e < -86.0f; e = es::exp(es::max(e, es::simd<float, 64>(-86.0f))); e.merge(0.0f, low);
#pragma unroll
                for (int r = 0; r < 8; r++) S[b * 8 + r] += es::reduce<float>(es::simd<float, 8>(e.template select<8, 1>(r * 8)), std::plus<>());
                es::simd<bf16, 64> z = es::convert<bf16>(e); const es::simd<uint32_t, 32> i(0u, 1u), put = (i >> 2) * 32u + (i & 3u) * 4u;  // made here: kept over the loop, it was one register too many
                es::slm_scatter<uint32_t, 32>(es::simd<uint32_t, 32>(put + uint32_t(16384 + ((part * 4 + b) * 8 + (mine >> 1)) * 256 + (mine & 1) * 16)), es::simd<uint32_t, 32>(z.template bit_cast_view<uint32_t>())); } }
            es::barrier();
#pragma unroll
            for (int k = 0; k < 8; k++) { es::simd<uint32_t, 64> raw = es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(V + (size_t(st) * 8 + k) * 16 * HD)); es::simd<bf16, 128> vv = raw.template bit_cast_view<bf16>();
#pragma unroll
                for (int b = 0; b < 4; b++) { es::simd<uint32_t, 64> wr = es::slm_block_load<uint32_t, 64>(16384 + ((part * 4 + b) * 8 + k) * 256); acc.template select<64, 1>(b * 64) = macs<float>(es::simd<float, 64>(acc.template select<64, 1>(b * 64)), vv, es::simd<bf16, 128>(wr.template bit_cast_view<bf16>())); } }
            es::barrier();
        }
        es::slm_block_store<float, 32>(36864 + me * 128, S); es::barrier(); S = 0.0f;
#pragma unroll
        for (int k = 0; k < 16; k++) S += es::slm_block_load<float, 32>(36864 + (part * 16 + k) * 128);
        es::simd<float, 32> one = es::inv(es::simd<float, 32>(es::max(S, es::simd<float, 32>(1e-30f)))); half* to = out + size_t(q0 + part * 32) * QW + h * HD + mine * 8;  // rows of padding may see nothing; they become 0
#pragma unroll
        for (int r = 0; r < 32; r++) { const float f = one[r]; es::simd<float, 8> v = acc.template select<8, 1>(r * 8) * f; es::simd<half, 8> o = es::convert<half>(v); es::block_store<uint32_t, 4>(reinterpret_cast<uint32_t*>(to + size_t(r) * QW), es::simd<uint32_t, 4>(o.template bit_cast_view<uint32_t>()), es::properties{es::alignment<STORE>}); }
    });
}
inline sycl::event attention(sycl::queue& q, const half* qs, int T, const half* ks, const bf16* vs, int n, int room, See see, half* out) {
    return see == See::Five ? attention_of<5>(q, qs, T, ks, vs, n, room, see, out) : see == See::Six ? attention_of<6>(q, qs, T, ks, vs, n, room, see, out) : attention_of<0>(q, qs, T, ks, vs, n, room, see, out);
}

// ---- The matrices in fp16. Inputs: y = x / rms(x) * mul + add with NORM, laid out [token / 8][k / 16][token % 8][16], as the instruction wants them.
template <int K, bool NORM, class In> sycl::event lay(sycl::queue& q, const In* x, const float* mul, const float* add, int T, half* out) {
    return launch<1, 0>(q, size_t(T), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const int t = int(it.get_global_linear_id()); const In* X = x + size_t(t) * K; float r = 1.0f; half* to = out + size_t(t / 8) * K * 8 + t % 8 * 16;
        auto load = [&](int c) SYCL_ESIMD_FUNCTION { es::simd<float, 64> v; if constexpr (std::is_same_v<In, float>) v = loadf<64>(X + c); else v = es::convert<float>(loadh<64>(X + c)); return v; };
        if constexpr (NORM) { es::simd<float, 64> sum = 0.0f; for (int c = 0; c < K; c += 64) { es::simd<float, 64> v = load(c); sum += v * v; } es::simd<float, 1> m = es::reduce<float>(sum, std::plus<>()) * (1.0f / K) + 1e-6f; m = es::rsqrt(m); r = m[0]; }
        es::simd<uint32_t, 64> i(0u, 1u), at = (i >> 3) * 256u + (i & 7u) * 4u;
        for (int c = 0; c < K; c += 128) { es::simd<half, 128> h;
#pragma unroll
            for (int j = 0; j < 2; j++) { es::simd<float, 64> v = load(c + j * 64); if constexpr (NORM) { v *= r; v *= loadf<64>(mul + c + j * 64); v += loadf<64>(add + c + j * 64); } h.template select<64, 1>(j * 64) = es::convert<half>(v); }
            scatter64(reinterpret_cast<uint32_t*>(to + size_t(c) * 8), at, es::simd<uint32_t, 64>(h.template bit_cast_view<uint32_t>())); }
    });
}
// What happens to 32 rows of a finished token, as in matrix().
template <Tail F> MOSS_FN void finish(es::simd<float, 32> y, void* out, const float* gate, size_t token, int N, int row0) {
    if constexpr (F == Tail::Store) { es::simd<half, 32> h = es::convert<half>(y); es::block_store<uint32_t, 16>(reinterpret_cast<uint32_t*>(static_cast<half*>(out) + token * N + row0), es::simd<uint32_t, 16>(h.template bit_cast_view<uint32_t>()), es::properties{es::alignment<STORE>}); }
    else if constexpr (F == Tail::Add) { float* p = static_cast<float*>(out) + token * N + row0; es::simd<float, 32> old = loadf<32>(p); old += y * loadf<32>(gate + row0); es::block_store<float, 32>(p, old, es::properties{es::alignment<STORE>}); }
    else { static_assert(F == Tail::Swish); es::simd<float, 16> h = y.template select<16, 1>(0), g = y.template select<16, 1>(16), e = es::exp(es::max(es::min(es::simd<float, 16>(-g), es::simd<float, 16>(80.0f)), es::simd<float, 16>(-80.0f))); h *= g * es::inv(es::simd<float, 16>(e + 1.0f)); h *= SMALL;
        es::simd<half, 16> o = es::convert<half>(h); es::block_store<uint32_t, 8>(reinterpret_cast<uint32_t*>(static_cast<half*>(out) + token * (N / 2) + row0 / 2), es::simd<uint32_t, 8>(o.template bit_cast_view<uint32_t>()), es::properties{es::alignment<STORE>}); }
}
// matrix() for fp16: 256 rows by 128 tokens per work-group, whose 64 threads fetch 64 columns at a time into local memory and each multiply 32 rows by 16 tokens.
template <int K, Tail F> sycl::event matrix16(sycl::queue& q, const half* w, int N, const half* x, int T, void* out, const float* gate = nullptr) {
    static_assert(K % 64 == 0); if (N % 256 || T % PAD) throw std::runtime_error("a matrix of this size has no kernel"); const int NT = N / 256, ST = T / 128;
    return launch<XMX ? 64 : 1, XMX ? kMatSlm : 0>(q, size_t(NT) * ST * (XMX ? 1 : 64), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        es::simd<float, 512> acc = 0.0f; int row0, tok0;  // [8 rows of the matrix][8 tokens][token][row]
        if constexpr (XMX) {
            es::slm_init<kMatSlm>(); const int g = int(it.get_group_linear_id()), me = int(it.get_local_linear_id());
            const int band = g / (4 * ST), left = NT - band * 4, wide = left < 4 ? left : 4, r = g - band * 4 * ST, n0 = (band * 4 + r % wide) * 256, s0 = r / wide * 128, tn = me & 7, ts = me >> 3;
            const half *W = w + size_t(n0) * K + size_t(me >> 1) * 8 * K + (me & 1) * 256, *X = x + size_t(s0) * K + size_t(me >> 2) * 8 * K + (me & 3) * 128;
            for (int k = 0; k < K / 64; k++) {
                es::simd<uint32_t, 64> a = es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(W + size_t(k) * 512)), b = es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(W + size_t(k) * 512 + 128)), c = es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(X + size_t(k) * 512));
                es::slm_block_store<uint32_t, 64>(me * 512, a); es::slm_block_store<uint32_t, 64>(me * 512 + 256, b); es::slm_block_store<uint32_t, 64>(32768 + me * 256, c);
                es::barrier();
#pragma unroll
                for (int i = 0; i < 4; i++) { es::simd<uint32_t, 64> A0 = es::slm_block_load<uint32_t, 64>(32768 + (ts * 2 * 4 + i) * 256), A1 = es::slm_block_load<uint32_t, 64>(32768 + ((ts * 2 + 1) * 4 + i) * 256);
#pragma unroll
                    for (int n = 0; n < 4; n++) { es::simd<uint32_t, 64> B = es::slm_block_load<uint32_t, 64>(((tn * 4 + n) * 4 + i) * 256); es::simd<half, 128> b16 = B.template bit_cast_view<half>();
                        acc.template select<64, 1>(n * 128) = macs<float>(es::simd<float, 64>(acc.template select<64, 1>(n * 128)), b16, es::simd<half, 128>(A0.template bit_cast_view<half>()));
                        acc.template select<64, 1>(n * 128 + 64) = macs<float>(es::simd<float, 64>(acc.template select<64, 1>(n * 128 + 64)), b16, es::simd<half, 128>(A1.template bit_cast_view<half>())); } }
                if (k + 1 < K / 64) es::barrier();
            }
            row0 = n0 + tn * 32; tok0 = s0 + ts * 16;
        } else {
            const int id = int(it.get_global_linear_id()); row0 = id / (ST * 8) * 32; tok0 = id % (ST * 8) * 16; const half *W = w + size_t(row0) * K, *X = x + size_t(tok0) * K;
            for (int k = 0; k < K; k += 16) { es::simd<half, 128> A0 = loadh<128>(X + size_t(k) * 8), A1 = loadh<128>(X + size_t(8) * K + size_t(k) * 8);
#pragma unroll
                for (int n = 0; n < 4; n++) { es::simd<half, 128> b16 = loadh<128>(W + size_t(n) * 8 * K + size_t(k) * 8); acc.template select<64, 1>(n * 128) = macs<float>(es::simd<float, 64>(acc.template select<64, 1>(n * 128)), b16, A0); acc.template select<64, 1>(n * 128 + 64) = macs<float>(es::simd<float, 64>(acc.template select<64, 1>(n * 128 + 64)), b16, A1); } }
        }
#pragma unroll
        for (int t = 0; t < 16; t++) { es::simd<float, 32> y;
#pragma unroll
            for (int n = 0; n < 4; n++) y.template select<8, 1>(n * 8) = acc.template select<8, 1>(n * 128 + t * 8);
            finish<F>(y, out, gate, size_t(tok0 + t), N, row0); }
    });
}

// ---- Two tokens at a time (speech, talker_tts.hpp, uses only the first: `songs` is 1 then): the planner writes a song with its description and one without, and compares them. Each thread takes 32 rows for the feed-forward's
// way up and 16 otherwise. WIDE: fp16 instead of int8. Rows from `first` on; Tail::Situ stands for plain float numbers here, [token][rows], with gate, if there is one, added to them.
// The matrix unit still gets 8 tokens, 6 of them zeros: asked for 1 or 2 alone (dpas<8, 2>) it gives wrong sums, without any error.
template <class T, int M> MOSS_FN es::simd<T, 4 * M> eight(es::simd<T, M> x) { es::simd<T, 4 * M> y = 0; y.template select<M, 1>(0) = x; return y; }
template <int K, Tail F, bool WIDE> sycl::event few(sycl::queue& q, const void* w, const float* ws, int rows, const void* x, const float* xs, void* out, const float* gate = nullptr) {
    constexpr int ROWS = F == Tail::Swish ? 32 : 16, STEPS = K / (WIDE ? 16 : 32); using T = std::conditional_t<WIDE, half, int8_t>; using R = std::conditional_t<WIDE, float, int32_t>; constexpr int E = 256 / sizeof(T);
    static_assert(STEPS % 4 == 0); if (rows % ROWS) throw std::runtime_error("a matrix of this size has no kernel");
    return launch<1, 0>(q, size_t(rows / ROWS), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const int row0 = int(it.get_global_linear_id()) * ROWS; es::simd<R, ROWS * 8> acc = 0; const uint32_t *W = static_cast<const uint32_t*>(w) + size_t(row0 / 8) * STEPS * 64, *X = static_cast<const uint32_t*>(x);  // acc[8 rows][token][row]
        for (int k = 0; k < STEPS; k += 4)
#pragma unroll
            for (int j = 0; j < 4; j++) { es::simd<uint32_t, 64> v = eight(es::simd<uint32_t, 16>(es::block_load<uint32_t, 16>(X + size_t(k + j) * 64)));
#pragma unroll
                for (int n = 0; n < ROWS / 8; n++) { es::simd<uint32_t, 64> a = es::block_load<uint32_t, 64>(W + (size_t(n) * STEPS + k + j) * 64); acc.template select<64, 1>(n * 64) = macs<R>(es::simd<R, 64>(acc.template select<64, 1>(n * 64)), es::simd<T, E>(a.template bit_cast_view<T>()), es::simd<T, E>(v.template bit_cast_view<T>())); } }
#pragma unroll
        for (int t = 0; t < 2; t++) { es::simd<float, ROWS> y;
#pragma unroll
            for (int n = 0; n < ROWS / 8; n++) y.template select<8, 1>(n * 8) = es::convert<float>(es::simd<R, 8>(acc.template select<8, 1>(n * 64 + t * 8)));
            if constexpr (!WIDE) { y *= loadf<ROWS>(ws + row0); es::simd<float, 1> s = es::block_load<float, 1>(xs + t, es::properties{es::alignment<4>}); const float f = s[0]; y *= f; }
            if constexpr (F == Tail::Swish) finish<F>(y, out, gate, size_t(t), rows, row0);
            else if constexpr (F == Tail::Store) store_half(static_cast<half*>(out) + size_t(t) * rows + row0, y);
            else { float* p = static_cast<float*>(out) + size_t(t) * rows + row0; if constexpr (F == Tail::Add) y = y * loadf<ROWS>(gate + row0) + loadf<ROWS>(p); else if (gate) y += loadf<ROWS>(gate + row0); es::block_store<float, ROWS>(p, y, es::properties{es::alignment<STORE>}); } }
    });
}
// lay() or quantize() for these two tokens: with so few, a work-group shares each token, a thread for every 256 columns.
template <int K, bool NORM, bool WIDE, class In> sycl::event prepare(sycl::queue& q, const In* x, const float* mul, void* out, float* scale, int songs = 2) {
    constexpr int G = K / 256, WG = G <= 8 ? 8 : G <= 16 ? 16 : 32; static_assert(K % 256 == 0 && G <= 32);
    return launch<WG, 256>(q, size_t(songs), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { es::slm_init<256>(); const int t = int(it.get_group_linear_id()), me = int(it.get_local_linear_id()); const bool on = me < G; const In* X = x + size_t(t) * K + me * 256; es::simd<float, 256> v = 0.0f;
        if (on)
#pragma unroll
            for (int c = 0; c < 4; c++) { if constexpr (std::is_same_v<In, float>) v.template select<64, 1>(c * 64) = loadf<64>(X + c * 64); else v.template select<64, 1>(c * 64) = es::convert<float>(loadh<64>(X + c * 64)); }
        auto together = [&](es::simd<float, 1> mine, bool most) SYCL_ESIMD_FUNCTION { es::slm_block_store<float, 1>(me * 4, mine); es::barrier(); es::simd<float, WG> all = es::slm_block_load<float, WG>(0); const float r = most ? es::hmax<float>(all) : es::reduce<float>(all, std::plus<>()); es::barrier(); return r; };
        if constexpr (NORM) { es::simd<float, 64> sum = 0.0f;
#pragma unroll
            for (int c = 0; c < 4; c++) { es::simd<float, 64> y = v.template select<64, 1>(c * 64); sum += y * y; }
            es::simd<float, 1> m = together(es::reduce<float>(sum, std::plus<>()), false) * (1.0f / K) + 1e-6f; m = es::rsqrt(m); const float r = m[0]; v *= r;
            if (on)
#pragma unroll
                for (int c = 0; c < 4; c++) v.template select<64, 1>(c * 64) *= loadf<64>(mul + me * 256 + c * 64); }
        es::simd<uint32_t, 64> i(0u, 1u), at = (i >> 3) * 256u + (i & 7u) * 4u;
        if constexpr (WIDE) { if (on)
#pragma unroll
            for (int j = 0; j < 2; j++) { es::simd<float, 128> y = v.template select<128, 1>(j * 128); es::simd<half, 128> h = es::convert<half>(y); scatter64(reinterpret_cast<uint32_t*>(static_cast<half*>(out) + t * 16 + size_t(me * 256 + j * 128) * 8), at, es::simd<uint32_t, 64>(h.template bit_cast_view<uint32_t>())); } }
        else { rotate256(v); es::simd<float, 64> top = 0.0f;
#pragma unroll
            for (int c = 0; c < 4; c++) top = es::max(top, es::abs(es::simd<float, 64>(v.template select<64, 1>(c * 64))));
            const float mx = together(es::hmax<float>(top), true), inv = mx > 0.0f ? 127.0f / mx : 0.0f; if (me == 0) { es::simd<float, 1> s = mx * (1.0f / 127.0f); es::block_store<float, 1>(scale + t, s, es::properties{es::alignment<4>}); }
            if (on) { es::simd<int8_t, 256> z;
#pragma unroll
                for (int c = 0; c < 4; c++) { es::simd<float, 64> y = v.template select<64, 1>(c * 64) * inv; y = es::rnde<float, 64>(y); es::simd<int32_t, 64> n = es::convert<int32_t>(y); z.template select<64, 1>(c * 64) = es::convert<int8_t>(n); }
                scatter64(reinterpret_cast<uint32_t*>(static_cast<int8_t*>(out) + t * 32 + size_t(me) * 2048), at, es::simd<uint32_t, 64>(z.template bit_cast_view<uint32_t>())); } } });
}
// The new key and value of both songs, at their places in[0] and in[1]. y: [song][stride], from the keys on. Layout as in keys().
inline sycl::event append(sycl::queue& q, const half* y, int stride, const float* kw, const float* rope, const int at[2], int room, half* const ks[2], bf16* const vs[2], int songs = 2) {
    const int a0 = at[0], a1 = at[1]; half *k0 = ks[0], *k1 = ks[1]; bf16 *v0 = vs[0], *v1 = vs[1];
    return launch<1, 0>(q, size_t(songs) * VH, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const int id = int(it.get_global_linear_id()), h = id % VH, s = id / VH, t = s ? a1 : a0; const half* in = y + size_t(s) * stride + h * HD; const size_t plane = size_t(room) * HD; es::simd<uint32_t, 64> i(0u, 1u), step = (i >> 3) * 256u, low = i & 7u;
        scatter64(reinterpret_cast<uint32_t*>((s ? k1 : k0) + h * plane + size_t(t / 8) * 8 * HD), es::simd<uint32_t, 64>(step + low * 32u + uint32_t(t & 7) * 4u), head_row(in, kw, rope + size_t(t) * HD));
        es::simd<float, 128> v = es::convert<float>(loadh<128>(in + VW)); es::simd<bf16, 128> z = es::convert<bf16>(v); es::simd<uint16_t, 128> u = z.template bit_cast_view<uint16_t>(); uint32_t* to = reinterpret_cast<uint32_t*>((s ? v1 : v0) + h * plane + size_t(t / 16) * 16 * HD);
#pragma unroll
        for (int b = 0; b < 2; b++) { es::simd<uint32_t, 64> place = step + uint32_t(b * 2048 + (t & 15) / 2 * 32) + low * 4u, n = es::convert<uint32_t>(es::simd<uint16_t, 64>(u.template select<64, 1>(b * 64)));
            if (t & 1) {
#pragma unroll
                for (int g = 0; g < 64; g += 32) { es::simd<uint32_t, 32> old = es::gather<uint32_t, 32>(to, es::simd<uint32_t, 32>(place.template select<32, 1>(g))); n.template select<32, 1>(g) = (old & 0xFFFFu) | (n.template select<32, 1>(g) << 16); } }
            scatter64(to, place, n); } });
}
// The attention of one new token per song over the n[song] keys so far. A work-group takes the two heads that share their keys; its 16 threads share out the keys.
inline sycl::event look_back(sycl::queue& q, const half* y, int stride, const float* qw, const float* rope, const int n[2], int room, half* const ks[2], bf16* const vs[2], half* out, int songs = 2) {
    const int n0 = n[0], n1 = n[1]; const half *k0 = ks[0], *k1 = ks[1]; const bf16 *v0 = vs[0], *v1 = vs[1]; constexpr int SLM = 16 * 1024 + 16 * 16;
    return launch<16, SLM>(q, size_t(songs) * VH, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { es::slm_init<SLM>(); const int g = int(it.get_group_linear_id()), me = int(it.get_local_linear_id()), h = g % VH, s = g / VH, n = s ? n1 : n0; const size_t plane = size_t(room) * HD * h; const half* K = (s ? k1 : k0) + plane; const bf16* V = (s ? v1 : v0) + plane;
        es::simd<uint32_t, 128> qq;  // [d / 16][head][8 pairs]
#pragma unroll
        for (int e = 0; e < 2; e++) { es::simd<uint32_t, 64> r = head_row(y + size_t(s) * stride + (h * 2 + e) * HD, qw, rope + size_t(n - 1) * HD);
#pragma unroll
            for (int d = 0; d < 8; d++) qq.template select<8, 1>(d * 16 + e * 8) = r.template select<8, 1>(d * 8); }
        es::simd<float, 256> acc = 0.0f; es::simd<float, 2> S = 0.0f, best = -1e30f; es::simd<int, 16> num(0, 1);  // acc[c / 8][head][8]
        for (int b = me * 16; b < n; b += 256) { es::simd<float, 128> sc = 0.0f;  // [8 keys][head, of 8][key]
#pragma nounroll
            for (int d0 = 0; d0 < 8; d0 += 4)  // in two rounds, or all keys are loaded before the first is used, and the registers run out
#pragma unroll
              for (int d = d0; d < d0 + 4; d++)
#pragma unroll
                for (int j = 0; j < 2; j++) { es::simd<half, 32> qd = qq.template select<16, 1>(d * 16).template bit_cast_view<half>(); sc.template select<64, 1>(j * 64) = macs<float>(es::simd<float, 64>(sc.template select<64, 1>(j * 64)), loadh<128>(K + size_t(b + j * 8) * HD + d * 128), eight(qd)); }
            es::simd<bf16, 32> we; es::simd_mask<16> hid = num + b >= n;
#pragma unroll
            for (int e = 0; e < 2; e++) { es::simd<float, 16> r; r.template select<8, 1>(0) = sc.template select<8, 1>(e * 8); r.template select<8, 1>(8) = sc.template select<8, 1>(64 + e * 8); r.merge(-1e30f, hid); const float old = best[e], m = es::hmax<float>(r), top = m > old ? m : old;
                es::simd<float, 1> d = old - top; d = es::exp(es::max(d, es::simd<float, 1>(-86.0f))); const float less = d[0]; best[e] = top; r -= top; es::simd_mask<16> low = r < -86.0f; r = es::exp(es::max(r, es::simd<float, 16>(-86.0f))); r.merge(0.0f, low); S[e] = S[e] * less + es::reduce<float>(r, std::plus<>()); we.template select<16, 1>(e * 16) = es::convert<bf16>(r);
#pragma unroll
                for (int c = 0; c < 16; c++) acc.template select<8, 1>(c * 16 + e * 8) *= less; }
            es::simd<bf16, 128> w8 = eight(we);
#pragma nounroll
            for (int c0 = 0; c0 < 16; c0 += 4)
#pragma unroll
              for (int c = c0; c < c0 + 4; c++) { es::simd<half, 128> raw = loadh<128>(reinterpret_cast<const half*>(V + size_t(b) * HD + c * 128)); es::simd<float, 64> sum = 0.0f; sum = macs<float>(sum, es::simd<bf16, 128>(raw.template bit_cast_view<bf16>()), w8); acc.template select<16, 1>(c * 16) += sum.template select<16, 1>(0); } }
#pragma unroll
        for (int p = 0; p < 4; p++) es::slm_block_store<float, 64>(me * 1024 + p * 256, es::simd<float, 64>(acc.template select<64, 1>(p * 64)));
        es::simd<float, 4> note; note.template select<2, 1>(0) = best; note.template select<2, 1>(2) = S; es::slm_block_store<float, 4>(16384 + me * 16, note); es::barrier(); es::simd<float, 64> all = es::slm_block_load<float, 64>(16384);
#pragma unroll
        for (int e = 0; e < 2; e++) { es::simd<float, 16> m = all.template select<16, 4>(e), f = all.template select<16, 4>(2 + e); const float top = es::hmax<float>(m); m = es::exp(es::max(es::simd<float, 16>(m - top), es::simd<float, 16>(-86.0f))); f *= m; es::simd<float, 1> sum = es::reduce<float>(f, std::plus<>()); sum = es::inv(sum); const float share = sum[0]; m *= share; es::simd<float, 8> o = 0.0f;
#pragma unroll
            for (int k = 0; k < 16; k++) { const float mk = m[k]; o += es::slm_block_load<float, 8>(k * 1024 + me * 64 + e * 32) * mk; }
            es::simd<half, 8> r = es::convert<half>(o); es::block_store<uint32_t, 4>(reinterpret_cast<uint32_t*>(out + size_t(s) * QW + (h * 2 + e) * HD + me * 8), es::simd<uint32_t, 4>(r.template bit_cast_view<uint32_t>()), es::properties{es::alignment<STORE>}); } });
}
} // namespace b4a::ace
