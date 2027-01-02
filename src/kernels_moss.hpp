// MOSS-Image's transformer: 42 equal blocks of width 3072 over the picture's and the prompt's tokens together. Every matrix of a block is int8 and runs
// on the XMX units; attention is fp16 for the scores and bf16 for the weighted sum. The forward pass follows OpenMOSS/MOSS-Image (Apache-2.0),
// comfyui/moss-image/model.py. The int8 files were rotated before rounding (ConvRot): W' = W H, with H a Hadamard matrix for every 256 columns, so the
// inputs are turned the same way before they become bytes. That format is comfy_kitchen's (Apache-2.0). The kernels are our own.
//
// PS, the number of tokens, is always a multiple of 128; the ones past n are padding, which nothing attends to.
#pragma once
#include <cmath>
#include <stdexcept>
#include <string>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

namespace b4a::moss {
namespace es = sycl::ext::intel::esimd; using half = sycl::half;
// With MOSS_XE the same kernels are built for graphics units without XMX, such as the Iris Xe inside a processor: macs() then does with 4-way dot products (dp4a)
// and fp16 multiplications what one XMX instruction does on the card, and fp16 stands in for bf16, which such a unit cannot multiply.
#ifdef MOSS_XE
using bf16 = half;
constexpr bool XMX = false;
#else
using bf16 = sycl::ext::oneapi::bfloat16;
constexpr bool XMX = true;
#endif
#define MOSS_FN inline __attribute__((always_inline)) SYCL_ESIMD_FUNCTION
constexpr int DIM = 3072, HEADS = 24, HD = 128, FF = 8192, PAD = 128;
// The graphics card, or with MOSS_XE the first unit without XMX.
inline sycl::queue open_unit() {
    for (auto& p : sycl::platform::get_platforms()) if (p.get_backend() == sycl::backend::ext_oneapi_level_zero) for (auto& d : p.get_devices()) if (d.is_gpu() && d.has(sycl::aspect::ext_intel_matrix) == XMX) return sycl::queue{d, sycl::property::queue::in_order()};
    throw std::runtime_error(XMX ? "no Arc graphics card found" : "no graphics unit without XMX found");
}
// The driver does not refuse a launch that the card cannot run, it hangs. So the limits are checked here, when compiling.
template <int WG, int SLM, class Fn> sycl::event launch(sycl::queue& q, size_t groups, Fn&& f) {
    static_assert(WG >= 1 && WG <= 64 && (WG & (WG - 1)) == 0, "work-group too large for this card"); static_assert(SLM >= 0 && SLM <= 65536, "too much local memory for this card");
    if (groups == 0 || groups > (size_t(1) << 31) / WG) throw std::runtime_error("bad kernel launch: " + std::to_string(groups) + " groups of " + std::to_string(WG));
    return q.parallel_for(sycl::nd_range<1>(groups * WG, WG), std::forward<Fn>(f));
}
constexpr int STORE = XMX ? 4 : 16;  // what a store may take for granted about its address. Every one is at a multiple of 16; units without XMX store by the slower scatter if they are not told
// Such units scatter at most 32 values at a time.
MOSS_FN void scatter64(uint32_t* p, es::simd<uint32_t, 64> at, es::simd<uint32_t, 64> v) {
    if constexpr (XMX) es::scatter<uint32_t, 64>(p, at, v);
    else {
#pragma unroll
        for (int i = 0; i < 64; i += 32) es::scatter<uint32_t, 32>(p, es::simd<uint32_t, 32>(at.template select<32, 1>(i)), es::simd<uint32_t, 32>(v.template select<32, 1>(i))); }
}
// acc[8 tokens][8 rows] += w x. w: [8 steps][8 rows][4 int8 or 2 fp16], x: [8 tokens][8 steps][4 or 2].
template <class R, class T, int N> MOSS_FN es::simd<R, 64> macs(es::simd<R, 64> acc, es::simd<T, N> w, es::simd<T, N> x) {
#ifndef MOSS_XE
    return es::xmx::dpas<8, 8, R>(acc, w, x);
#else
    if constexpr (std::is_same_v<R, int32_t>) { auto a = w.template bit_cast_view<int32_t>(); es::simd<int32_t, 64> b = x.template bit_cast_view<int32_t>();
#pragma unroll
        for (int d = 0; d < 8; d++) { es::simd<int32_t, 8> v = a.template select<8, 1>(d * 8);
#pragma unroll
            for (int t = 0; t < 8; t++) { es::simd<int32_t, 8> s = acc.template select<8, 1>(t * 8), o = b.template replicate_w<8, 1>(t * 8 + d); acc.template select<8, 1>(t * 8) = es::dp4a<int32_t, int32_t, int32_t, int32_t, 8>(s, v, o); } } }
    else {
#pragma unroll
        for (int t = 0; t < 8; t++) { es::simd<half, 16> s = w.template select<16, 1>(0) * x.template replicate_vs_w<8, 0, 2>(t * 16);  // 16 lanes of fp16, twice as fast as 8 of float; eight steps, then into the float sums
#pragma unroll
            for (int d = 1; d < 8; d++) s += w.template select<16, 1>(d * 16) * x.template replicate_vs_w<8, 0, 2>(t * 16 + d * 2);
            es::simd<float, 16> f = es::convert<float>(s); acc.template select<8, 1>(t * 8) += f.template select<8, 2>(0) + f.template select<8, 2>(1); } }
    return acc;
#endif
}
template <int N> MOSS_FN es::simd<float, N> loadf(const float* p) { return es::block_load<float, N>(p, es::properties{es::alignment<4>}); }
template <int N> MOSS_FN es::simd<half, N> loadh(const half* p) { es::simd<uint32_t, N / 2> u = es::block_load<uint32_t, N / 2>(reinterpret_cast<const uint32_t*>(p), es::properties{es::alignment<4>}); return u.template bit_cast_view<half>(); }

// ---- Inputs: normalize, scale and shift, rotate, and round to bytes with one scale per token.
// Bytes go to [token / 8][k / 32][token % 8][32], so that one matrix instruction finds its 8 tokens in 256 bytes in a row.
// H for 256 values is four times the same step over 4 values: y[j] = (a + b + c + d) / 2 - x[3 - j]. Each step also moves the digit it worked on to the
// front, so after four the order is right again.
MOSS_FN void rotate256(es::simd<float, 256>& v) {
#pragma unroll
    for (int s = 0; s < 4; s++) {
        es::simd<float, 256> y; es::simd<float, 64> t = v.template select<64, 4>(0) + v.template select<64, 4>(1); t += v.template select<64, 4>(2); t += v.template select<64, 4>(3); t *= 0.5f;
#pragma unroll
        for (int j = 0; j < 4; j++) y.template select<64, 1>(j * 64) = t - v.template select<64, 4>(3 - j);
        v = y;
    }
}
// x[token][K], float or fp16. mul, add: with NORM, y = x / rms(x) * mul + add. One thread per token; the rotation is done twice, once to find the largest value.
// NORM 2 takes the mean away first: y = (x - mean) / deviation * mul + add. PICK: token t is row order[t] of x, or row 0 where order is negative, and rms has SeedVR2's small constant.
// NORM 3 only scales and shifts. BY: token t takes the factors and shifts number order[t], each K long.
template <int K, int NORM, class In, bool PICK = false, bool BY = false> sycl::event quantize(sycl::queue& q, const In* x, const float* mul, const float* add, int PS, int8_t* out, float* scale, const int* order = nullptr) {
    static_assert(K % 256 == 0);
    return launch<1, 0>(q, size_t(PS), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const int t = int(it.get_global_linear_id()); int from = t; if constexpr (PICK) if (order) { from = es::block_load<int, 1>(order + t, es::properties{es::alignment<4>})[0]; if (from < 0) from = 0; } size_t set = 0; if constexpr (BY) set = size_t(es::block_load<int, 1>(order + t, es::properties{es::alignment<4>})[0]) * K; const In* X = x + size_t(from) * K; float r = 1.0f, mean = 0.0f;
        auto load = [&](int g, es::simd<float, 256>& v) SYCL_ESIMD_FUNCTION {
#pragma unroll
            for (int c = 0; c < 4; c++) { if constexpr (std::is_same_v<In, float>) v.template select<64, 1>(c * 64) = loadf<64>(X + g * 256 + c * 64); else v.template select<64, 1>(c * 64) = es::convert<float>(loadh<64>(X + g * 256 + c * 64)); } };
        if constexpr (NORM == 2) { es::simd<float, 64> sum = 0.0f; for (int c = 0; c < K / 64; c++) { if constexpr (std::is_same_v<In, float>) sum += loadf<64>(X + c * 64); else sum += es::convert<float>(loadh<64>(X + c * 64)); } mean = es::reduce<float>(sum, std::plus<>()) * (1.0f / K); }
        if constexpr (NORM == 1 || NORM == 2) { es::simd<float, 64> sum = 0.0f; for (int c = 0; c < K / 64; c++) { es::simd<float, 64> v; if constexpr (std::is_same_v<In, float>) v = loadf<64>(X + c * 64); else v = es::convert<float>(loadh<64>(X + c * 64)); if constexpr (NORM == 2) v -= mean; sum += v * v; }
            es::simd<float, 1> m = es::reduce<float>(sum, std::plus<>()) * (1.0f / K) + (PICK ? 1e-5f : 1e-6f); m = es::rsqrt(m); r = m[0]; }
        auto turned = [&](int g, es::simd<float, 256>& v) SYCL_ESIMD_FUNCTION { load(g, v);
            if constexpr (NORM) {
#pragma unroll
                for (int c = 0; c < 4; c++) { es::simd<float, 64> y = v.template select<64, 1>(c * 64); if constexpr (NORM == 2) y -= mean; y *= r; y *= loadf<64>(mul + set + g * 256 + c * 64); y += loadf<64>(add + set + g * 256 + c * 64); v.template select<64, 1>(c * 64) = y; } }
            rotate256(v); };
        es::simd<float, 64> top = 0.0f; es::simd<float, 256> v;
        for (int g = 0; g < K / 256; g++) { turned(g, v);
#pragma unroll
            for (int c = 0; c < 4; c++) top = es::max(top, es::abs(es::simd<float, 64>(v.template select<64, 1>(c * 64)))); }
        const float mx = es::hmax<float>(top), inv = mx > 0.0f ? 127.0f / mx : 0.0f; int8_t* to = out + size_t(t / 8) * K * 8 + t % 8 * 32;
        es::simd<uint32_t, 64> i(0u, 1u), at = (i >> 3) * 256u + (i & 7u) * 4u;
        for (int g = 0; g < K / 256; g++) { turned(g, v); es::simd<int8_t, 256> z;
#pragma unroll
            for (int c = 0; c < 4; c++) { es::simd<float, 64> y = v.template select<64, 1>(c * 64) * inv; y = es::rnde<float, 64>(y); es::simd<int32_t, 64> n = es::convert<int32_t>(y); z.template select<64, 1>(c * 64) = es::convert<int8_t>(n); }
            scatter64(reinterpret_cast<uint32_t*>(to + g * 2048), at, es::simd<uint32_t, 64>(z.template bit_cast_view<uint32_t>())); }
        es::simd<float, 1> s = mx * (1.0f / 127.0f); es::block_store<float, 1>(scale + t, s, es::properties{es::alignment<4>});
    });
}

// ---- int8 matrices. One work-group multiplies 256 rows by 128 tokens: for every 128 columns its 64 threads fetch the weights and inputs into local memory
// together, then each multiplies 32 rows by 16 tokens. So each byte that is fetched serves 128 tokens or 256 rows.
// LOW adds a LoRA before the tail: lx holds the inputs times its first matrix, [token][rank], and lb its second, packed as for dense().
// Weights: [n / 8][k / 32][4 columns][n % 8][4], as the instruction wants them. Bands of 2048 rows (6 MB) stay in the card's cache while all tokens pass by.
constexpr float SWISH_SCALE = 1.0f / (XMX ? 16 : 64);  // without XMX eight products are summed in fp16: ACE-Step's planner reaches 123,000 there at 1 / 16, beyond fp16's 65,504
enum class Tail { Store, Add, Situ, Swish, Gelu, Join, By };  // Store: fp16 [token][N]. Add: x[token][N] += gate * y. Situ: the feed-forward's gated curve, fp16 [token][N / 2]. Swish: the same for x g / (1 + exp(-g)) times SWISH_SCALE
// Gelu: fp16 [token][N], the curve gelu (tanh) of y + gate. Join: x[order[token]][N] += gate * y + gate[N ..], tokens with a negative order are left out; no order: token after token
// By: x[token][N] += gate * y + shift, with the pair number order[token] of gate[..][gate of N | shift of N]
// Without XMX every thread works alone: 32 rows by 16 tokens, all tokens for a strip of rows before the next.
constexpr int kMatSlm = 49152;
template <int K, Tail F, bool LOW = false> sycl::event matrix(sycl::queue& q, const int8_t* w, const float* ws, int N, const int8_t* x, const float* xs, int PS, void* out, const float* gate = nullptr, const half* lb = nullptr, const half* lx = nullptr, int rank = 0, const int* order = nullptr) {
    static_assert(K % 128 == 0); if (N % 256 || PS % PAD || rank % 16) throw std::runtime_error("a matrix of this size has no kernel");
    const int NT = N / 256, ST = PS / 128;
    return launch<XMX ? 64 : 1, XMX ? kMatSlm : 0>(q, size_t(NT) * ST * (XMX ? 1 : 64), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        es::simd<int32_t, 512> acc = 0; int row0, tok0;  // [8 rows of the matrix][8 tokens][token][row]
        if constexpr (XMX) {
        es::slm_init<kMatSlm>(); const int g = int(it.get_group_linear_id()), me = int(it.get_local_linear_id());
        const int band = g / (8 * ST), left = NT - band * 8, wide = left < 8 ? left : 8, r = g - band * 8 * ST, n0 = (band * 8 + r % wide) * 256, s0 = r / wide * 128, tn = me & 7, ts = me >> 3;
        const int8_t *W = w + size_t(n0) * K + size_t(me >> 1) * 8 * K + (me & 1) * 512, *X = x + size_t(s0) * K + size_t(me >> 2) * 8 * K + (me & 3) * 256;
        for (int k = 0; k < K / 128; k++) {
            es::simd<uint32_t, 64> a = es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(W + size_t(k) * 1024)), b = es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(W + size_t(k) * 1024 + 256)), c = es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(X + size_t(k) * 1024));
            es::slm_block_store<uint32_t, 64>(me * 512, a); es::slm_block_store<uint32_t, 64>(me * 512 + 256, b); es::slm_block_store<uint32_t, 64>(32768 + me * 256, c);
            es::barrier();
#pragma unroll
            for (int i = 0; i < 4; i++) {
                es::simd<int8_t, 256> A0 = es::slm_block_load<int8_t, 256>(32768 + (ts * 2 * 4 + i) * 256), A1 = es::slm_block_load<int8_t, 256>(32768 + ((ts * 2 + 1) * 4 + i) * 256);
#pragma unroll
                for (int n = 0; n < 4; n++) { es::simd<int8_t, 256> B = es::slm_block_load<int8_t, 256>(((tn * 4 + n) * 4 + i) * 256);
                    acc.template select<64, 1>(n * 128) = macs<int32_t>(es::simd<int32_t, 64>(acc.template select<64, 1>(n * 128)), B, A0);
                    acc.template select<64, 1>(n * 128 + 64) = macs<int32_t>(es::simd<int32_t, 64>(acc.template select<64, 1>(n * 128 + 64)), B, A1); }
            }
            if (k + 1 < K / 128) es::barrier();
        }
        row0 = n0 + tn * 32; tok0 = s0 + ts * 16;
        } else {
        const int id = int(it.get_global_linear_id()); row0 = id / (ST * 8) * 32; tok0 = id % (ST * 8) * 16; const int8_t *W = w + size_t(row0) * K, *X = x + size_t(tok0) * K;
        for (int k = 0; k < K; k += 32) { es::simd<int32_t, 128> in; in.template select<64, 1>(0) = es::block_load<int32_t, 64>(reinterpret_cast<const int32_t*>(X + size_t(k) * 8)); in.template select<64, 1>(64) = es::block_load<int32_t, 64>(reinterpret_cast<const int32_t*>(X + size_t(8) * K + size_t(k) * 8));
#pragma unroll
            for (int n = 0; n < 4; n++) { es::simd<int32_t, 64> a = es::block_load<int32_t, 64>(reinterpret_cast<const int32_t*>(W + size_t(n) * 8 * K + size_t(k) * 8));
#pragma unroll
                for (int d = 0; d < 8; d++) { es::simd<int32_t, 8> v = a.template select<8, 1>(d * 8);
#pragma unroll
                    for (int t = 0; t < 16; t++) { es::simd<int32_t, 8> y = acc.template select<8, 1>(n * 128 + t * 8), o = in.template replicate_w<8, 1>(t * 8 + d); acc.template select<8, 1>(n * 128 + t * 8) = es::dp4a<int32_t, int32_t, int32_t, int32_t, 8>(y, v, o); } } } }
        }
        es::simd<float, 32> wsc = loadf<32>(ws + row0); es::simd<float, 16> xsc = loadf<16>(xs + tok0);
        es::simd<float, 32> gt = 0.0f; if constexpr (F == Tail::Add || F == Tail::Gelu || F == Tail::Join) gt = loadf<32>(gate + row0);
        es::simd<float, 32> more = 0.0f; if constexpr (F == Tail::Join) more = loadf<32>(gate + N + row0);
        es::simd<float, 512> f;
#pragma unroll
        for (int i = 0; i < 64; i++) { es::simd<float, 8> y = es::convert<float>(es::simd<int32_t, 8>(acc.template select<8, 1>(i * 8))); y *= wsc.template select<8, 1>(i / 16 * 8); const float xf = xsc[i % 16]; y *= xf; f.template select<8, 1>(i * 8) = y; }
        if constexpr (LOW) for (int k = 0; k < rank; k += 16) { es::simd<half, 256> b;
#pragma unroll
            for (int t = 0; t < 16; t++) b.template select<16, 1>(t * 16) = loadh<16>(lx + size_t(tok0 + t) * rank + k);
#pragma unroll
            for (int n = 0; n < 4; n++) { es::simd<half, 128> a = loadh<128>(lb + size_t(row0 + n * 8) * rank + k * 8);
#pragma unroll
                for (int h = 0; h < 2; h++) f.template select<64, 1>(n * 128 + h * 64) = macs<float>(es::simd<float, 64>(f.template select<64, 1>(n * 128 + h * 64)), a, es::simd<half, 128>(b.template select<128, 1>(h * 128))); } }
#pragma unroll
        for (int t = 0; t < 16; t++) {
            es::simd<float, 32> y; const size_t row = size_t(tok0 + t) * N;
#pragma unroll
            for (int n = 0; n < 4; n++) y.template select<8, 1>(n * 8) = f.template select<8, 1>(n * 128 + t * 8);
            if constexpr (F == Tail::Store) { es::simd<half, 32> h = es::convert<half>(y); es::block_store<uint32_t, 16>(reinterpret_cast<uint32_t*>(static_cast<half*>(out) + row + row0), es::simd<uint32_t, 16>(h.template bit_cast_view<uint32_t>()), es::properties{es::alignment<STORE>}); }
            else if constexpr (F == Tail::Add) { float* p = static_cast<float*>(out) + row + row0; es::simd<float, 32> old = loadf<32>(p); old += y * gt; es::block_store<float, 32>(p, old, es::properties{es::alignment<STORE>}); }
            else if constexpr (F == Tail::Swish) { es::simd<float, 16> h = y.template select<16, 1>(0), gg = y.template select<16, 1>(16), e = es::exp(es::max(es::min(es::simd<float, 16>(-gg), es::simd<float, 16>(80.0f)), es::simd<float, 16>(-80.0f))); h *= gg * es::inv(es::simd<float, 16>(e + 1.0f)); h *= SWISH_SCALE;
                es::simd<half, 16> o = es::convert<half>(h); es::block_store<uint32_t, 8>(reinterpret_cast<uint32_t*>(static_cast<half*>(out) + size_t(tok0 + t) * (N / 2) + row0 / 2), es::simd<uint32_t, 8>(o.template bit_cast_view<uint32_t>()), es::properties{es::alignment<STORE>}); }
            else if constexpr (F == Tail::Gelu) { y += gt; es::simd<float, 32> u = y * y * 0.044715f + 1.0f; u *= y * -1.5957691216057308f; u = es::exp(es::max(es::min(u, es::simd<float, 32>(80.0f)), es::simd<float, 32>(-80.0f))); y *= es::inv(es::simd<float, 32>(u + 1.0f));
                es::simd<half, 32> h = es::convert<half>(y); es::block_store<uint32_t, 16>(reinterpret_cast<uint32_t*>(static_cast<half*>(out) + row + row0), es::simd<uint32_t, 16>(h.template bit_cast_view<uint32_t>()), es::properties{es::alignment<STORE>}); }
            else if constexpr (F == Tail::Join) { int to = tok0 + t; if (order) to = es::block_load<int, 1>(order + tok0 + t, es::properties{es::alignment<4>})[0]; if (to >= 0) { float* p = static_cast<float*>(out) + size_t(to) * N + row0; es::simd<float, 32> old = loadf<32>(p); old += y * gt + more; es::block_store<float, 32>(p, old, es::properties{es::alignment<STORE>}); } }
            else if constexpr (F == Tail::By) { const float* g = gate + size_t(es::block_load<int, 1>(order + tok0 + t, es::properties{es::alignment<4>})[0]) * 2 * N + row0; float* p = static_cast<float*>(out) + row + row0; es::simd<float, 32> old = loadf<32>(p); old += y * loadf<32>(g) + loadf<32>(g + N); es::block_store<float, 32>(p, old, es::properties{es::alignment<STORE>}); }
            else {  // The packing puts 16 hidden rows and their 16 gates side by side. 4 tanh(g / 4) sigmoid(g) * 25 tanh(h / 25), with e = exp(g / 2).
                es::simd<float, 16> h = y.template select<16, 1>(0) * 0.08f, gg = y.template select<16, 1>(16) * 0.5f; h = es::max(es::min(h, es::simd<float, 16>(40.0f)), es::simd<float, 16>(-40.0f)); gg = es::max(es::min(gg, es::simd<float, 16>(20.0f)), es::simd<float, 16>(-40.0f));
                es::simd<float, 16> e = es::exp(gg), e2 = e * e, a = 4.0f - 8.0f * es::inv(es::simd<float, 16>(e + 1.0f)); a *= e2 * es::inv(es::simd<float, 16>(e2 + 1.0f)); es::simd<float, 16> u = es::exp(h); a *= 25.0f - 50.0f * es::inv(es::simd<float, 16>(u + 1.0f));
                es::simd<half, 16> o = es::convert<half>(a); es::block_store<uint32_t, 8>(reinterpret_cast<uint32_t*>(static_cast<half*>(out) + size_t(tok0 + t) * (N / 2) + row0 / 2), es::simd<uint32_t, 8>(o.template bit_cast_view<uint32_t>()), es::properties{es::alignment<STORE>}); }
        }
    });
}

#ifdef MOSS_XE
// ---- Attention without XMX: every thread works alone, and three kernels follow each other for 4 heads and 512 queries at a time. The scores between them then
// stay in the processor's cache. Products are fp16, 16 lanes to an instruction; after every 32 of them the sums move on into floats.
namespace lone {
//   qs [head][q / 16][channel][16 queries]   ks [head][k / 32][channel][32 keys]   vs [head][channel / 32][key][32 channels]
inline sycl::event heads(sycl::queue& q, const half* qkv, const float* qw, const float* kw, const float* rope, int PS, half* qs, half* ks, half* vs) {
    return launch<1, 0>(q, size_t(HEADS) * (PS / 16), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const int id = int(it.get_global_linear_id()), h = id / (PS / 16), t0 = id % (PS / 16) * 16; const size_t plane = size_t(PS) * HD;
        for (int half_ = 0; half_ < 4; half_++) { const int part = half_ >> 1, t8 = t0 + (half_ & 1) * 8; const float* w = part ? kw : qw; es::simd<half, 1024> z;  // [8 tokens][channel]
            for (int t = 0; t < 8; t++) { const half* p = qkv + size_t(t8 + t) * 3 * DIM + part * DIM + h * HD; es::simd<float, 128> v = es::convert<float>(loadh<128>(p));
                es::simd<float, 1> m = es::reduce<float>(es::simd<float, 128>(v * v), std::plus<>()) * (1.0f / HD) + 1e-6f; m = es::rsqrt(m); const float r = m[0]; v *= r; v.template select<64, 1>(0) *= loadf<64>(w); v.template select<64, 1>(64) *= loadf<64>(w + 64);
                es::simd<float, 64> co = loadf<64>(rope + size_t(t8 + t) * 128), si = loadf<64>(rope + size_t(t8 + t) * 128 + 64), a = v.template select<64, 1>(0), b = v.template select<64, 1>(64); v.template select<64, 1>(0) = a * co - b * si; v.template select<64, 1>(64) = b * co + a * si;
                z.template select<128, 1>(t * 128) = es::convert<half>(v); }
            half* to = part ? ks + h * plane + size_t(t0 / 32) * 32 * HD + t8 % 32 : qs + h * plane + size_t(t0) * HD + (t8 - t0); const int step = part ? 32 : 16;
            for (int c = 0; c < HD; c++) { es::simd<half, 8> o = z.template select<8, 128>(c); es::block_store<uint32_t, 4>(reinterpret_cast<uint32_t*>(to + c * step), es::simd<uint32_t, 4>(o.template bit_cast_view<uint32_t>()), es::properties{es::alignment<16>}); } }
        for (int t = t0; t < t0 + 16; t++) { es::simd<half, 128> v = loadh<128>(qkv + size_t(t) * 3 * DIM + 2 * DIM + h * HD);
#pragma unroll
            for (int c = 0; c < 4; c++) { es::simd<half, 32> o = v.template select<32, 1>(c * 32); es::block_store<uint32_t, 16>(reinterpret_cast<uint32_t*>(vs + h * plane + size_t(c) * 32 * PS + size_t(t) * 32), es::simd<uint32_t, 16>(o.template bit_cast_view<uint32_t>()), es::properties{es::alignment<16>}); } }
    });
}
// sum[16][32] = a b over K, a multiple of 32. a: [k][16], b: [k][32]
MOSS_FN void product(const half* a, const half* b, int K, es::simd<float, 512>& sum) {
    sum = 0.0f;
    for (int k = 0; k < K; k += 32) { es::simd<half, 512> h = half(0);
        for (int e = 0; e < 32; e += 4) { es::simd<half, 64> x = loadh<64>(a + size_t(k + e) * 16); es::simd<half, 128> y = loadh<128>(b + size_t(k + e) * 32);
#pragma unroll
            for (int c = 0; c < 4; c++)
#pragma unroll
                for (int l = 0; l < 2; l++) { es::simd<half, 16> v = y.template select<16, 1>(c * 32 + l * 16);
#pragma unroll
                    for (int t = 0; t < 16; t++) { es::simd<half, 16> o = x.template replicate_w<16, 1>(c * 16 + t); h.template select<16, 1>(t * 32 + l * 16) += v * o; } } }
#pragma unroll
        for (int t = 0; t < 32; t++) sum.template select<16, 1>(t * 16) += es::convert<float>(es::simd<half, 16>(h.template select<16, 1>(t * 16))); }
}
inline sycl::event attention(sycl::queue& q, const half* qs, const half* ks, const half* vs, int n, int PS, half* out, half* room) {
    const size_t plane = size_t(PS) * HD; const int KT = PS / 32; sycl::event last; float* tops = reinterpret_cast<float*>(room + size_t(4) * 512 * PS);  // [head][q / 16][k / 32][16], behind them the sums [head][q / 16][16]
    for (int h0 = 0; h0 < HEADS; h0 += 4) for (int q0 = 0; q0 < PS; q0 += 512) { const int QT = (PS - q0 < 512 ? PS - q0 : 512) / 16; float* sums = tops + size_t(4) * QT * KT * 16;
        // Scores of 16 queries and 32 keys, as their distance from the largest of the 32. [head][q / 16][k / 32][q % 16][k % 32]
        launch<1, 0>(q, size_t(4) * KT * QT, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const int id = int(it.get_global_linear_id()), t = id % QT, k = id / QT % KT, h = id / (QT * KT); es::simd<float, 512> s; product(qs + (h0 + h) * plane + size_t(q0 + t * 16) * HD, ks + (h0 + h) * plane + size_t(k) * 32 * HD, HD, s);
            es::simd<float, 16> top; es::simd<int, 32> at(k * 32, 1); es::simd_mask<32> past = at >= n; const size_t place = (size_t(h) * QT + t) * KT + k; half* to = room + place * 512;
#pragma unroll
            for (int i = 0; i < 16; i++) { es::simd<float, 32> v = s.template select<32, 1>(i * 32); v.merge(es::simd<float, 32>(-1e30f), past); const float m = es::hmax<float>(v); top[i] = m; v = es::max(es::simd<float, 32>(v - m), es::simd<float, 32>(-60000.0f)); es::simd<half, 32> o = es::convert<half>(v); es::block_store<uint32_t, 16>(reinterpret_cast<uint32_t*>(to + i * 32), es::simd<uint32_t, 16>(o.template bit_cast_view<uint32_t>()), es::properties{es::alignment<16>}); }
            es::block_store<float, 16>(tops + place * 16, top, es::properties{es::alignment<16>}); });
        // Weights relative to each query's largest, in the same place: [head][q / 16][key][16 queries]
        launch<1, 0>(q, size_t(4) * QT, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const size_t id = it.get_global_linear_id(); const float* tp = tops + id * KT * 16; half* p = room + id * KT * 512; es::simd<float, 16> best = -1e30f, sum = 0.0f; for (int k = 0; k < KT; k++) best = es::max(best, loadf<16>(tp + size_t(k) * 16));
            for (int k = 0; k < KT; k++, p += 512) { es::simd<half, 512> s; es::simd<float, 16> less = loadf<16>(tp + size_t(k) * 16) - best;
#pragma unroll
                for (int i = 0; i < 4; i++) s.template select<128, 1>(i * 128) = loadh<128>(p + i * 128);
                for (int e = 0; e < 32; e++) { es::simd<half, 16> c = s.template select<16, 32>(e); es::simd<float, 16> v = es::convert<float>(c) + less; es::simd_mask<16> low = v < -16.5f; v = es::exp(es::max(v, es::simd<float, 16>(-20.0f))); v.merge(0.0f, low); sum += v; es::simd<half, 16> o = es::convert<half>(v);
                    es::block_store<uint32_t, 8>(reinterpret_cast<uint32_t*>(p + e * 16), es::simd<uint32_t, 8>(o.template bit_cast_view<uint32_t>()), es::properties{es::alignment<16>}); } }
            es::block_store<float, 16>(sums + id * 16, es::simd<float, 16>(es::inv(sum)), es::properties{es::alignment<16>}); });
        // Values under those weights: 16 queries and 32 channels to a thread. out: [token][DIM]
        last = launch<1, 0>(q, size_t(4) * 4 * QT, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const int id = int(it.get_global_linear_id()), t = id % QT, c = id / QT % 4, h = id / (QT * 4); const size_t row = size_t(h) * QT + t; es::simd<float, 512> s; product(room + row * KT * 512, vs + (h0 + h) * plane + size_t(c) * 32 * PS, PS, s); es::simd<float, 16> one = loadf<16>(sums + row * 16);
#pragma unroll
            for (int i = 0; i < 16; i++) { const float f = one[i]; es::simd<float, 32> v = s.template select<32, 1>(i * 32) * f; es::simd<half, 32> o = es::convert<half>(v); es::block_store<uint32_t, 16>(reinterpret_cast<uint32_t*>(out + size_t(q0 + t * 16 + i) * DIM + (h0 + h) * HD + c * 32), es::simd<uint32_t, 16>(o.template bit_cast_view<uint32_t>()), es::properties{es::alignment<16>}); } }); }
    return last;
}
} // namespace lone
#endif

// ---- Attention.
// Queries and keys: normalized per head, scaled, turned by their position. rope: [token][cos of 64, sin of 64]. qw already holds the factor 1 / sqrt(128).
//   qs [head][q / 8][d / 16][q % 8][16]   ks [head][k / 8][d / 16][pair][k % 8][2]   vs, bf16 [head][k / 16][c / 8][pair of keys][c % 8][2]
inline sycl::event heads(sycl::queue& q, const half* qkv, const float* qw, const float* kw, const float* rope, int PS, half* qs, half* ks, bf16* vs) {
#ifdef MOSS_XE
    return lone::heads(q, qkv, qw, kw, rope, PS, qs, ks, vs);
#endif
    return launch<1, 0>(q, size_t(HEADS) * (PS / 16), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const int id = int(it.get_global_linear_id()), h = id / (PS / 16), t0 = id % (PS / 16) * 16; const size_t plane = size_t(PS) * HD;
        es::simd<float, 128> wq, wk; wq.template select<64, 1>(0) = loadf<64>(qw); wq.template select<64, 1>(64) = loadf<64>(qw + 64); wk.template select<64, 1>(0) = loadf<64>(kw); wk.template select<64, 1>(64) = loadf<64>(kw + 64);
        es::simd<uint32_t, 64> i(0u, 1u), step = (i >> 3) * 256u, in = i & 7u;
        auto turn = [&](const half* p, const es::simd<float, 128>& w, int t) SYCL_ESIMD_FUNCTION -> es::simd<uint32_t, 64> {
            es::simd<float, 128> v = es::convert<float>(loadh<128>(p)); es::simd<float, 1> m = es::reduce<float>(es::simd<float, 128>(v * v), std::plus<>()) * (1.0f / HD) + 1e-6f; m = es::rsqrt(m); const float r = m[0]; v *= r; v *= w;
            es::simd<float, 64> co = loadf<64>(rope + size_t(t) * 128), si = loadf<64>(rope + size_t(t) * 128 + 64), a = v.template select<64, 1>(0), b = v.template select<64, 1>(64); v.template select<64, 1>(0) = a * co - b * si; v.template select<64, 1>(64) = b * co + a * si;
            es::simd<half, 128> o = es::convert<half>(v); return o.template bit_cast_view<uint32_t>(); };
        for (int t = t0; t < t0 + 16; t++) { const half* p = qkv + size_t(t) * 3 * DIM + h * HD; const uint32_t r = uint32_t(t & 7);
            scatter64(reinterpret_cast<uint32_t*>(qs + h * plane + size_t(t / 8) * 8 * HD), es::simd<uint32_t, 64>(step + r * 32u + in * 4u), turn(p, wq, t));
            scatter64(reinterpret_cast<uint32_t*>(ks + h * plane + size_t(t / 8) * 8 * HD), es::simd<uint32_t, 64>(step + in * 32u + r * 4u), turn(p + DIM, wk, t)); }
        for (int t = t0; t < t0 + 16; t += 2) { es::simd<bf16, 256> z;
#pragma unroll
            for (int k = 0; k < 2; k++) { es::simd<float, 128> v = es::convert<float>(loadh<128>(qkv + size_t(t + k) * 3 * DIM + 2 * DIM + h * HD)); z.template select<128, 2>(k) = es::convert<bf16>(v); }
            auto d = z.template bit_cast_view<uint32_t>(); uint32_t* to = reinterpret_cast<uint32_t*>(vs + h * plane + size_t(t0) * HD); es::simd<uint32_t, 64> at = step + uint32_t((t & 15) / 2 * 32) + in * 4u;
            scatter64(to, at, es::simd<uint32_t, 64>(d.template select<64, 1>(0))); scatter64(to, es::simd<uint32_t, 64>(at + 2048u), es::simd<uint32_t, 64>(d.template select<64, 1>(64))); }
    });
}
// One work-group: 64 queries of one head over all keys, 128 keys at a time. First its 32 threads score 32 queries against 8 keys each and leave the weights in
// local memory, then each sums 8 channels for 32 queries. So a score is worked out once, for all channels.
// BOUND: the scores cannot pass 60, known from the norms' stored factors, so exp(score) needs no largest score. Otherwise the largest so far is kept, and what
// was summed up before is scaled down when a larger one turns up. out: fp16 [token][DIM].
constexpr int kAttSlm = 16384 + 16384 + 4096 + 4096;
// room: attention_room(PS) numbers of working memory, only without XMX.
constexpr size_t attention_room(int PS) { return XMX ? 0 : size_t(4) * 512 * PS * 5 / 4; }
// H: how many heads of 128 channels. first, some: only these groups of 64 queries, counted through all heads, so that a long attention can go in parts.
// asks: how many queries there are, a multiple of 64, if not PS: for attention to a prompt, whose PS keys are others than the queries' own.
// WIN: so many windows of PS tokens stand one after the other in every array, and counts says how many of each count.
// LOG: logs[head][query] gets the logarithm of the sum of exp(score), which the way back needs (kernels_train.hpp). Not with WIN.
template <bool BOUND, bool WIN = false, int H = HEADS, bool LOG = false> sycl::event attention(sycl::queue& q, const half* qs, const half* ks, const bf16* vs, int n, int PS, half* out, half* room = nullptr, int wins = 1, const int* counts = nullptr, int first = 0, int some = -1, int asks = 0, float* logs = nullptr) {
#ifdef MOSS_XE
    if (WIN || asks) throw std::runtime_error("this kind of attention has no kernel for this unit");
    return lone::attention(q, qs, ks, vs, n, PS, out, room);
#endif
    const int QS = asks ? asks : PS, B = QS / 64;
    return launch<32, kAttSlm>(q, some >= 0 ? size_t(some) : size_t(H) * B * (WIN ? wins : 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        es::slm_init<kAttSlm>(); const int all = first + int(it.get_group_linear_id()), win = WIN ? all / (H * B) : 0, g = WIN ? all % (H * B) : all, me = int(it.get_local_linear_id()), h = g / B, q0 = g % B * 64, part = me >> 4, mine = me & 15;  // part: which 32 queries
        const size_t plane = size_t(PS) * HD; int count = n; size_t before = 0; if constexpr (WIN) { before = size_t(win) * H * plane; count = es::block_load<int, 1>(counts + win, es::properties{es::alignment<4>})[0]; }
        const half *Q = qs + before + size_t(h) * QS * HD + size_t(q0) * HD, *K = ks + before + h * plane + size_t(mine) * 8 * HD; const bf16* V = vs + before + h * plane + mine * 128;
        { es::simd<uint32_t, 64> a = es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(Q + me * 256)), b = es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(Q + me * 256 + 128)); es::slm_block_store<uint32_t, 64>(me * 512, a); es::slm_block_store<uint32_t, 64>(me * 512 + 256, b); }
        es::barrier();
        es::simd<float, 256> acc = 0.0f; es::simd<float, 32> S = 0.0f, best = -1e30f; es::simd<uint32_t, 32> i(0u, 1u), put = (i >> 2) * 32u + (i & 3u) * 4u;
        for (int st = 0; st < PS / 128; st++) {
            { es::simd<float, 256> s = 0.0f;  // [8 queries][query][key]
#pragma unroll
            for (int d = 0; d < 8; d++) { es::simd<uint32_t, 64> raw = es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(K + size_t(st) * 128 * HD + d * 128)); es::simd<half, 128> kk = raw.template bit_cast_view<half>();
#pragma unroll
                for (int b = 0; b < 4; b++) { es::simd<uint32_t, 64> qr = es::slm_block_load<uint32_t, 64>(((part * 4 + b) * 8 + d) * 256); s.template select<64, 1>(b * 64) = macs<float>(es::simd<float, 64>(s.template select<64, 1>(b * 64)), kk, es::simd<half, 128>(qr.template bit_cast_view<half>())); } }
            const int k0 = st * 128 + mine * 8;
            if (k0 + 8 > count) { es::simd<int, 8> at(k0, 1); es::simd_mask<8> past = at >= count;
#pragma unroll
                for (int r = 0; r < 32; r++) s.template select<8, 1>(r * 8).merge(-1e30f, past); }
            if constexpr (!BOUND) { es::simd<float, 32> top;
#pragma unroll
                for (int r = 0; r < 32; r++) top[r] = es::hmax<float>(es::simd<float, 8>(s.template select<8, 1>(r * 8)));
                es::slm_block_store<float, 32>(32768 + me * 128, top); es::barrier(); top = best;
#pragma unroll
                for (int k = 0; k < 16; k++) top = es::max(top, es::slm_block_load<float, 32>(32768 + (part * 16 + k) * 128));
                es::simd<float, 32> less = es::exp(es::max(es::simd<float, 32>(best - top), es::simd<float, 32>(-86.0f))); S *= less; best = top;
#pragma unroll
                for (int r = 0; r < 32; r++) { const float f = less[r], o = top[r]; acc.template select<8, 1>(r * 8) *= f; s.template select<8, 1>(r * 8) -= o; } }
#pragma unroll
            for (int b = 0; b < 4; b++) { es::simd<float, 64> e = s.template select<64, 1>(b * 64); es::simd_mask<64> low = e < -86.0f; e = es::exp(es::max(e, es::simd<float, 64>(-86.0f))); e.merge(0.0f, low);
#pragma unroll
                for (int r = 0; r < 8; r++) S[b * 8 + r] += es::reduce<float>(es::simd<float, 8>(e.template select<8, 1>(r * 8)), std::plus<>());
                es::simd<bf16, 64> z = es::convert<bf16>(e); es::slm_scatter<uint32_t, 32>(es::simd<uint32_t, 32>(put + uint32_t(16384 + ((part * 4 + b) * 8 + (mine >> 1)) * 256 + (mine & 1) * 16)), es::simd<uint32_t, 32>(z.template bit_cast_view<uint32_t>())); } }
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
        if constexpr (LOG) if (mine == 0) { es::simd<float, 32> l = es::log(S); if constexpr (!BOUND) l += best; es::block_store<float, 32>(logs + size_t(h) * QS + q0 + part * 32, l, es::properties{es::alignment<4>}); }
        es::simd<float, 32> one = es::inv(S); half* to = out + before + size_t(q0 + part * 32) * H * HD + h * HD + mine * 8;
#pragma unroll
        for (int r = 0; r < 32; r++) { const float f = one[r]; es::simd<float, 8> v = acc.template select<8, 1>(r * 8) * f; es::simd<half, 8> o = es::convert<half>(v); es::block_store<uint32_t, 4>(reinterpret_cast<uint32_t*>(to + size_t(r) * H * HD), es::simd<uint32_t, 4>(o.template bit_cast_view<uint32_t>()), es::properties{es::alignment<STORE>}); }
    });
}

// ---- The small float layers: the picture's and the prompt's way in, the prompt's two blocks of its own, the way out. They run once per picture or are narrow,
// so they stay in fp16. w: [n / 8][k / 16][pair][n % 8][2]. x: fp16 [token][K]. K, N and T are multiples of 16.
enum class Out { Half, Float, Add, Situ };
template <Out F> sycl::event dense(sycl::queue& q, const half* w, const float* bias, const half* x, int K, int N, int T, void* out) {
    if (K % 16 || N % (F == Out::Situ ? 32 : 16) || T % 16) throw std::runtime_error("a matrix of this size has no kernel");
    const int GN = N / 32 + (N % 32 ? 1 : 0), GT = T / 16; const bool odd = N % 32 != 0; const float* bi = bias;
    return launch<1, 0>(q, size_t(GN) * GT, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const int id = int(it.get_global_linear_id()), n0 = id / GT * 32, t0 = id % GT * 16; const bool narrow = odd && id / GT == GN - 1; es::simd<float, 512> acc = 0.0f;  // [8 rows][8 tokens][token][row]
        const half *W = w + size_t(n0) * K, *X = x + size_t(t0) * K;
        for (int k = 0; k < K; k += 16) { es::simd<half, 256> b;
#pragma unroll
            for (int t = 0; t < 16; t++) b.template select<16, 1>(t * 16) = loadh<16>(X + size_t(t) * K + k);
#pragma unroll
            for (int g = 0; g < 4; g++) { es::simd<half, 128> a = 0; if (g < 2 || !narrow) { es::simd<uint32_t, 64> raw = es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(W + size_t(g) * 8 * K + size_t(k) * 8)); a = raw.template bit_cast_view<half>(); }
#pragma unroll
                for (int h = 0; h < 2; h++) acc.template select<64, 1>(g * 128 + h * 64) = macs<float>(es::simd<float, 64>(acc.template select<64, 1>(g * 128 + h * 64)), a, es::simd<half, 128>(b.template select<128, 1>(h * 128))); } }
#pragma unroll
        for (int t = 0; t < 16; t++) { es::simd<float, 32> y;
#pragma unroll
            for (int g = 0; g < 4; g++) y.template select<8, 1>(g * 8) = acc.template select<8, 1>(g * 128 + t * 8);
            if constexpr (F == Out::Situ) { if (bi) y += loadf<32>(bi + n0);
                es::simd<float, 16> h = y.template select<16, 1>(0) * 0.08f, gg = y.template select<16, 1>(16) * 0.5f; h = es::max(es::min(h, es::simd<float, 16>(40.0f)), es::simd<float, 16>(-40.0f)); gg = es::max(es::min(gg, es::simd<float, 16>(20.0f)), es::simd<float, 16>(-40.0f));
                es::simd<float, 16> e = es::exp(gg), e2 = e * e, a = 4.0f - 8.0f * es::inv(es::simd<float, 16>(e + 1.0f)); a *= e2 * es::inv(es::simd<float, 16>(e2 + 1.0f)); es::simd<float, 16> u = es::exp(h); a *= 25.0f - 50.0f * es::inv(es::simd<float, 16>(u + 1.0f));
                es::simd<half, 16> o = es::convert<half>(a); es::block_store<uint32_t, 8>(reinterpret_cast<uint32_t*>(static_cast<half*>(out) + size_t(t0 + t) * (N / 2) + n0 / 2), es::simd<uint32_t, 8>(o.template bit_cast_view<uint32_t>()), es::properties{es::alignment<STORE>}); }
            else {
#pragma unroll
                for (int part = 0; part < 2; part++) { if (part && narrow) break; const int n = n0 + part * 16; es::simd<float, 16> v = y.template select<16, 1>(part * 16); if (bi) v += loadf<16>(bi + n); const size_t at = size_t(t0 + t) * N + n;
                    if constexpr (F == Out::Half) { es::simd<half, 16> o = es::convert<half>(v); es::block_store<uint32_t, 8>(reinterpret_cast<uint32_t*>(static_cast<half*>(out) + at), es::simd<uint32_t, 8>(o.template bit_cast_view<uint32_t>()), es::properties{es::alignment<STORE>}); }
                    else { float* p = static_cast<float*>(out) + at; if constexpr (F == Out::Add) v += loadf<16>(p); es::block_store<float, 16>(p, v, es::properties{es::alignment<STORE>}); } } }
        }
    });
}
// y = x / rms(x) * mul + add, as fp16; NORM 2 takes the mean away first. Without NORM only the format changes. K is a multiple of 64.
// by: token t takes the factors and shifts number by[t].
template <int NORM> sycl::event to_half(sycl::queue& q, const float* x, const float* mul, const float* add, int K, int T, half* out, const int* by = nullptr) {
    return launch<1, 0>(q, size_t(T), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const int t = int(it.get_global_linear_id()); const float* X = x + size_t(t) * K; const size_t set = by ? size_t(es::block_load<int, 1>(by + t, es::properties{es::alignment<4>})[0]) * K : 0; float r = 1.0f, mean = 0.0f; if constexpr (NORM == 2) { es::simd<float, 64> sum = 0.0f; for (int c = 0; c < K; c += 64) sum += loadf<64>(X + c); mean = es::reduce<float>(sum, std::plus<>()) * (1.0f / K); }
        if constexpr (NORM) { es::simd<float, 64> sum = 0.0f; for (int c = 0; c < K; c += 64) { es::simd<float, 64> v = loadf<64>(X + c); if constexpr (NORM == 2) v -= mean; sum += v * v; } es::simd<float, 1> m = es::reduce<float>(sum, std::plus<>()) * (1.0f / K) + 1e-6f; m = es::rsqrt(m); r = m[0]; }
        for (int c = 0; c < K; c += 64) { es::simd<float, 64> v = loadf<64>(X + c); if constexpr (NORM) { if constexpr (NORM == 2) v -= mean; v *= r; v *= loadf<64>(mul + set + c); if (add) v += loadf<64>(add + set + c); }
            es::simd<half, 64> o = es::convert<half>(v); es::block_store<uint32_t, 32>(reinterpret_cast<uint32_t*>(out + size_t(t) * K + c), es::simd<uint32_t, 32>(o.template bit_cast_view<uint32_t>()), es::properties{es::alignment<STORE>}); }
    });
}
} // namespace b4a::moss
