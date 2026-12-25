// The vision encoder of the Qwen3-VL family (projector qwen3vl_merger), used by Qwen3.5, Qwen3.6, Qwen3.8, Qwen4 and Bonsai files, and its two relatives in
// .strata files: Ling's is the same with another last step; Hy4's has no rotation, other positions, and a learned row after each line of the image.
// 27 layers over patches of 16 x 16 pixels, every patch seeing every other; then 2 x 2 patches become one row for the language model.
// The weights stay in system RAM and are copied to VRAM one matrix at a time, about 3 ms per layer, so the language model keeps its VRAM.
// Inkling 2 has its own shape: patches of 20 x 20, heads of 64 values, a summary token, and a factor for what each layer adds.
// Muse-Glimmer 1.5: 50 layers over patches of 14 x 14, heads of 96 values. In three layers of four a patch sees only its window of 32 x 32 patches.
// Follows llama.cpp's tools/mtmd/models/qwen3vl.cpp and muse-glimmer.cpp (MIT), for Ling, Hy4 and Inkling Strata's source (MIT). Matrix work runs on the XMX units in fp16: with bf16, the format
// of the files, scores of up to 70 were rounded too far. Only the attention weights and the values are bf16, for its range.
#include "vision_api.h"
#include "gguf.hpp"
#include <cmath>
#include <atomic>
#include <memory>
#include <mutex>
#include <thread>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

namespace es = sycl::ext::intel::esimd; using bf16 = sycl::ext::oneapi::bfloat16; using half = sycl::half;
namespace {
using b4a::Gguf;
constexpr int HEADS = 16, TB = 16;  // TB: tokens per thread in the matrix kernel
float from_half(uint16_t h) { const uint32_t s = uint32_t(h & 0x8000) << 16, e = (h >> 10) & 31, m = h & 1023; float f; if (e == 0) { f = std::ldexp(float(m), -24); return s ? -f : f; } const uint32_t u = s | (e == 31 ? 0x7f800000u : (e + 112) << 23) | (m << 13); std::memcpy(&f, &u, 4); return f; }

SYCL_ESIMD_FUNCTION inline es::simd<half, 16> row16(const half* p) { es::simd<uint32_t, 8> u = es::block_load<uint32_t, 8>(reinterpret_cast<const uint32_t*>(p)); return u.template bit_cast_view<half>(); }
enum class After { None, Gelu, Erf };  // Gelu: the tanh approximation. Erf: the exact function
// y[t][n] = after(W[n] . x[t] + bias[n]). x is fp16 [t][K]; w is packed as [n / 8][k / 16][k pair][n % 8][2], as the instruction reads it.
// Gelu results are written as fp16 for the next matrix, others as float. n and t are multiples of 16.
template <After F> void matmul(sycl::queue& q, const half* w, const float* bias, const half* x, int K, int N, int T, void* y) {
    const int GN = N / 16, GT = T / TB;
    q.parallel_for(sycl::nd_range<1>(size_t(GN) * GT, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const int id = int(it.get_group_linear_id()), n0 = id / GT * 16, t0 = id % GT * TB; es::simd<float, 256> acc = 0.0f;  // [group of 8 n][token][n]
        const half* W = w + size_t(n0) * K; const half* X = x + size_t(t0) * K;
        for (int k = 0; k < K; k += 16) {
            es::simd<half, 256> b;
#pragma unroll
            for (int t = 0; t < TB; t++) b.template select<16, 1>(t * 16) = row16(X + size_t(t) * K + k);
#pragma unroll
            for (int g = 0; g < 2; g++) { es::simd<uint32_t, 64> raw = es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(W + size_t(g) * 8 * K + size_t(k) * 8)); es::simd<half, 128> a = raw.template bit_cast_view<half>();
#pragma unroll
                for (int h = 0; h < 2; h++) { es::simd<float, 64> old = acc.template select<64, 1>(g * 128 + h * 64); acc.template select<64, 1>(g * 128 + h * 64) = es::xmx::dpas<8, 8, float>(old, a, es::simd<half, 128>(b.template select<128, 1>(h * 128))); } }
        }
        es::simd<float, 16> bi = es::block_load<float, 16>(bias + n0);
#pragma unroll
        for (int t = 0; t < TB; t++) { es::simd<float, 16> v; v.template select<8, 1>(0) = acc.template select<8, 1>(t * 8); v.template select<8, 1>(8) = acc.template select<8, 1>(128 + t * 8); v += bi; const size_t at = size_t(t0 + t) * N + n0;
            if constexpr (F == After::Erf) { es::simd<float, 16> z = es::abs(v) * 0.70710678f, u = es::inv(z * 0.3275911f + 1.0f), e = es::exp(es::max(es::simd<float, 16>(-z * z), es::simd<float, 16>(-86.0f)));  // Abramowitz and Stegun 7.1.26: right to 1.5e-7
                z = ((((u * 1.061405429f - 1.453152027f) * u + 1.421413741f) * u - 0.284496736f) * u + 0.254829592f) * u * e * v * 0.5f; es::simd<float, 16> up = v - z; z.merge(up, v > 0.0f);
                es::simd<half, 16> o = es::convert<half>(z); es::block_store<uint32_t, 8>(reinterpret_cast<uint32_t*>(static_cast<half*>(y) + at), es::simd<uint32_t, 8>(o.template bit_cast_view<uint32_t>())); }
            else if constexpr (F == After::Gelu) { es::simd<float, 16> z = v * (v * v * 0.044715f + 1.0f) * -1.5957691216f; z = es::min(z, es::simd<float, 16>(80.0f)); v = v * es::inv(es::exp(z) + 1.0f);
                es::simd<half, 16> o = es::convert<half>(v); es::block_store<uint32_t, 8>(reinterpret_cast<uint32_t*>(static_cast<half*>(y) + at), es::simd<uint32_t, 8>(o.template bit_cast_view<uint32_t>())); }
            else es::block_store<float, 16>(static_cast<float*>(y) + at, v); }
    });
}

// Attention: one head, 8 queries and half of the channels per thread, over all keys. HD: a head's 72 values, filled up to 80 with zeros.
// The scores of a head stay far below 80, and bf16 reaches as far as float does, so the weights exp(score - 20) need no second pass.
constexpr int HD = 80;
void attention(sycl::queue& q, const half* qs, const half* ks, const bf16* vs, int n, int T, float scale, float* out) {
    const int E = HEADS * 72, B = T / 8;
    q.parallel_for(sycl::nd_range<1>(size_t(B) * HEADS * 2, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const int id = int(it.get_group_linear_id()), second = id & 1, h = (id >> 1) % HEADS, b = (id >> 1) / HEADS, c0 = second ? 40 : 0;  // The loops around dpas are unrolled: with registers picked at run time the results were wrong. The second half's fifth group is padding.
        const size_t plane = size_t(T) * HD; const half *Q = qs + h * plane + size_t(b) * 8 * HD, *K = ks + h * plane; const bf16* V = vs + h * plane;
        es::simd<float, 320> acc = 0.0f; es::simd<float, 8> S = 0.0f;
        es::simd<half, 640> qq;  // [5 steps][token][16]
#pragma unroll
        for (int k = 0; k < 5; k++)
#pragma unroll
            for (int t = 0; t < 8; t++) qq.template select<16, 1>(k * 128 + t * 16) = row16(Q + t * HD + k * 16);
        for (int j = 0; j < n; j += 16) {
            es::simd<bf16, 128> w;  // [token][key]
#pragma unroll
            for (int g = 0; g < 2; g++) { es::simd<float, 64> s = 0.0f;  // [token][key of 8]
#pragma unroll
                for (int k = 0; k < 5; k++) { es::simd<uint32_t, 64> raw = es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(K + size_t(j + g * 8) * HD + k * 128)); s = es::xmx::dpas<8, 8, float>(s, es::simd<half, 128>(raw.template bit_cast_view<half>()), es::simd<half, 128>(qq.template select<128, 1>(k * 128))); }
                s = s * scale - 20.0f; s = es::min(s, es::simd<float, 64>(60.0f)); es::simd_mask<64> low = s < -85.0f; s = es::exp(es::max(s, es::simd<float, 64>(-86.0f))); s.merge(0.0f, low);
                if (j + g * 8 + 8 > n) { es::simd<int, 8> at(j + g * 8, 1); es::simd_mask<8> past = at >= n;
#pragma unroll
                    for (int t = 0; t < 8; t++) s.template select<8, 1>(t * 8).merge(0.0f, past); }
                es::simd<bf16, 64> sb = es::convert<bf16>(s);
#pragma unroll
                for (int t = 0; t < 8; t++) { w.template select<8, 1>(t * 16 + g * 8) = sb.template select<8, 1>(t * 8); S[t] += es::reduce<float>(es::simd<float, 8>(s.template select<8, 1>(t * 8)), std::plus<>()); } }
#pragma unroll
            for (int c = 0; c < 5; c++) { es::simd<uint32_t, 64> raw = es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(V + size_t(j) * HD + (c0 / 8 + c) * 128)); es::simd<float, 64> old = acc.template select<64, 1>(c * 64); acc.template select<64, 1>(c * 64) = es::xmx::dpas<8, 8, float>(old, es::simd<bf16, 128>(raw.template bit_cast_view<bf16>()), w); }
        }
        es::simd<float, 8> one = es::inv(S);
#pragma unroll
        for (int t = 0; t < 8; t++) { const float f = one[t]; const size_t o = (size_t(b) * 8 + t) * E + h * 72 + c0;
#pragma unroll
            for (int c = 0; c < 5; c++) { if (c == 4 && second) break; es::simd<float, 8> v = acc.template select<8, 1>(c * 64 + t * 8); es::block_store<float, 8>(out + o + c * 8, v * f, es::properties{es::alignment<4>}); } }
    });
}

// The same for heads of 64 (Inkling) or 96 values (Muse-Glimmer). Tq: the rows asked for, when these are a window of the T. Its scores reach 125, so the weights are exp(score - best so far), and what was summed up before is scaled down when a better score turns up.
template <int D> void attention_wide(sycl::queue& q, const half* qs, const half* ks, const bf16* vs, int n, int T, float scale, float* out, int Tq) {
    constexpr int WIDE = D == 64 ? 32 : 16, PARTS = D / WIDE, STEPS = D / 16;  // WIDE: the channels a thread sums, as many as the registers allow
    const int E = HEADS * D, B = Tq / 8;
    q.parallel_for(sycl::nd_range<1>(size_t(B) * HEADS * PARTS, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const int id = int(it.get_group_linear_id()), c0 = id % PARTS * WIDE, h = id / PARTS % HEADS, b = id / PARTS / HEADS;
        const size_t plane = size_t(T) * D; const half *Q = qs + h * plane + size_t(b) * 8 * D, *K = ks + h * plane; const bf16* V = vs + h * plane;
        es::simd<float, WIDE * 8> acc = 0.0f; es::simd<float, 8> S = 0.0f, best = -1e30f; es::simd<half, 128 * STEPS> qq;  // [steps][token][16]
#pragma unroll
        for (int k = 0; k < STEPS; k++)
#pragma unroll
            for (int t = 0; t < 8; t++) qq.template select<16, 1>(k * 128 + t * 16) = row16(Q + t * D + k * 16);
        for (int j = 0; j < n; j += 16) {
            es::simd<float, 128> s = 0.0f;  // [8 keys][token][key]
#pragma unroll
            for (int k = 0; k < STEPS; k++) 
#pragma unroll
                for (int g = 0; g < 2; g++) { es::simd<uint32_t, 64> raw = es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(K + size_t(j + g * 8) * D + k * 128)); es::simd<float, 64> old = s.template select<64, 1>(g * 64); s.template select<64, 1>(g * 64) = es::xmx::dpas<8, 8, float>(old, es::simd<half, 128>(raw.template bit_cast_view<half>()), es::simd<half, 128>(qq.template select<128, 1>(k * 128))); }
            s *= scale;
            if (j + 16 > n) {
#pragma unroll
                for (int g = 0; g < 2; g++) { es::simd<int, 8> at(j + g * 8, 1); es::simd_mask<8> past = at >= n;
#pragma unroll
                    for (int t = 0; t < 8; t++) s.template select<8, 1>(g * 64 + t * 8).merge(-1e30f, past); } }
            es::simd<float, 8> top;
#pragma unroll
            for (int t = 0; t < 8; t++) top[t] = es::hmax<float>(es::max(es::simd<float, 8>(s.template select<8, 1>(t * 8)), es::simd<float, 8>(s.template select<8, 1>(64 + t * 8))));
            top = es::max(top, best);
            if ((top > best).any()) { es::simd<float, 8> less = es::exp(es::max(es::simd<float, 8>(best - top), es::simd<float, 8>(-86.0f))); S *= less; es::simd<float, 64> f = less.template replicate_vs_w_hs<8, 1, 8, 0>(0);
#pragma unroll
                for (int c = 0; c < WIDE / 8; c++) acc.template select<64, 1>(c * 64) *= f; best = top; }
            es::simd<bf16, 128> w;  // [token][key]
#pragma unroll
            for (int g = 0; g < 2; g++) { es::simd<float, 64> e = s.template select<64, 1>(g * 64); e -= best.template replicate_vs_w_hs<8, 1, 8, 0>(0); es::simd_mask<64> low = e < -85.0f; e = es::exp(es::max(e, es::simd<float, 64>(-86.0f))); e.merge(0.0f, low); es::simd<bf16, 64> eb = es::convert<bf16>(e);
#pragma unroll
                for (int t = 0; t < 8; t++) { w.template select<8, 1>(t * 16 + g * 8) = eb.template select<8, 1>(t * 8); S[t] += es::reduce<float>(es::simd<float, 8>(e.template select<8, 1>(t * 8)), std::plus<>()); } }
#pragma unroll
            for (int c = 0; c < WIDE / 8; c++) { es::simd<uint32_t, 64> raw = es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(V + size_t(j) * D + (c0 / 8 + c) * 128)); es::simd<float, 64> old = acc.template select<64, 1>(c * 64); acc.template select<64, 1>(c * 64) = es::xmx::dpas<8, 8, float>(old, es::simd<bf16, 128>(raw.template bit_cast_view<bf16>()), w); }
        }
        es::simd<float, 8> one = es::inv(S);
#pragma unroll
        for (int t = 0; t < 8; t++) { const float f = one[t]; const size_t o = (size_t(b) * 8 + t) * E + h * D + c0;
#pragma unroll
            for (int c = 0; c < WIDE / 8; c++) { es::simd<float, 8> v = acc.template select<8, 1>(c * 64 + t * 8); es::block_store<float, 8>(out + o + c * 8, v * f, es::properties{es::alignment<4>}); } }
    });
}

struct Vision {
    sycl::queue q; std::unique_ptr<Gguf> g;
    int E, FF, layers, side, most, row, mid; enum { Qwen, Ling, Hy4, Ink, Muse } kind = Qwen; int px = 16, one = 768, hd = 72, wide = HD, turn = 72; std::vector<float> summary;  /* a patch: px x px pixels, one values. hd: values per head, filled up to wide. turn: cosines and sines per patch */ std::vector<float> line; float mean[3] = {0.5f, 0.5f, 0.5f}, spread[3] = {0.5f, 0.5f, 0.5f}; float eps; struct Mat { half* w = nullptr; float* b = nullptr; int K = 0, N = 0; }; struct Norm { float *w, *b; }; struct Layer { Mat qkv, out, up, down; Norm a, b; float *by = nullptr, *by2 = nullptr; };
    std::vector<Layer> L; Mat m0, m1, m2; Norm post, before; std::vector<float> patch, patch_bias, table; std::vector<void*> host; std::mutex mu; uint8_t* vram = nullptr; uint64_t vram_bytes = 0;
    float *X, *QKV, *O, *BIAS, *NB, *PW; half *A, *QQ, *KK, *F, *STAGE, *BIG; bf16* VV; float *pin_x, *pin_rope, *ROPE;

    template <class T> T* keep(size_t n) { T* p = sycl::malloc_host<T>(n, q); if (!p) throw std::runtime_error("no system RAM for the vision weights"); std::lock_guard<std::mutex> l(mu); host.push_back(p); return p; }
    std::vector<float> floats(const std::string& name, uint64_t n) {
        const auto& t = g->at(name); uint64_t k = 1; for (auto d : t.dims) k *= d; if (k != n) throw std::runtime_error(name + " has an unexpected size"); std::vector<float> f(n);
        if (t.type == 0) g->read(t.offset, f.data(), n * 4); else if (t.type == 1 || t.type == 30) { std::vector<uint16_t> h(n); g->read(t.offset, h.data(), n * 2); for (uint64_t i = 0; i < n; i++) if (t.type == 1) f[i] = from_half(h[i]); else { const uint32_t u = uint32_t(h[i]) << 16; std::memcpy(&f[i], &u, 4); } } else if (t.type == 8 && n % 32 == 0) { std::vector<uint8_t> b(n / 32 * 34); g->read(t.offset, b.data(), b.size()); for (uint64_t i = 0; i < n / 32; i++) { uint16_t h; std::memcpy(&h, &b[i * 34], 2); const float d = from_half(h); for (int j = 0; j < 32; j++) f[i * 32 + j] = d * int8_t(b[i * 34 + 2 + j]); } }
        else throw std::runtime_error(name + ": the vision file must be Q8_0, BF16, F16 or F32"); return f;
    }
    float* vec(const std::string& name, int n) { auto f = floats(name, n); float* p = keep<float>(n); std::copy(f.begin(), f.end(), p); return p; }
    Norm norm(const std::string& s) { return {vec(s + ".weight", E), vec(s + ".bias", E)}; }
    Mat mat(const std::string& s, int K, int N) { return pack(floats(s + ".weight", uint64_t(K) * N), vec(s + ".bias", N), K, N); }
    Mat pack(const std::vector<float>& f, float* bias, int K, int N) {
        half* p = keep<half>(size_t(K) * N);
        for (int n = 0; n < N; n++) for (int k = 0; k < K; k++) p[size_t(n / 8) * 8 * K + size_t(k / 16) * 128 + (k % 16 / 2) * 16 + n % 8 * 2 + k % 2] = f[size_t(n) * K + k]; return {p, bias, K, N};
    }

    Vision(const char* path, int most_tokens) : g(new Gguf(path)), most((most_tokens + 3) / 4 * 4) {
        sycl::device dev; bool found = false; for (auto& p : sycl::platform::get_platforms()) if (p.get_backend() == sycl::backend::ext_oneapi_level_zero) for (auto& d : p.get_devices()) if (!found && d.has(sycl::aspect::ext_intel_matrix)) { dev = d; found = true; } if (!found) throw std::runtime_error("no Arc GPU found");
        q = sycl::queue(dev, [](sycl::exception_list l) { for (auto& e : l) std::rethrow_exception(e); }, sycl::property::queue::in_order{});
        if (!g->strata.o.empty()) {
            const auto& c = g->strata.at("vision_config"); const std::string t = c.at("model_type").s; kind = t == "qwen3_moe_vit" ? Ling : t == "hy_v4_flash" ? Hy4 : Qwen; if (kind == Qwen) throw std::runtime_error("this vision file is for another kind of model"); auto num = [&](const char* k) { return int(c.at(k).num()); };
            E = num("hidden_size"); FF = num("intermediate_size"); layers = num(kind == Ling ? "depth" : "num_hidden_layers"); if (E != HEADS * 72 || num(kind == Ling ? "num_heads" : "num_attention_heads") != HEADS || num("patch_size") != 16 || num("spatial_merge_size") != 2 || FF % 16) throw std::runtime_error("this vision encoder has another shape");
            if (kind == Ling) { if (!c.at("deepstack_visual_indexes").a.empty()) throw std::runtime_error("this vision encoder feeds several layers (deepstack), which is not supported"); eps = 1e-6f; row = mid = int(g->at("linear_proj.2.bias").dims.at(0)); const float m[3] = {0.48145466f, 0.4578275f, 0.40821073f}, d[3] = {0.26862954f, 0.26130258f, 0.27577711f}; std::copy(m, m + 3, mean); std::copy(d, d + 3, spread); }
            else { eps = float(c.at("rms_norm_eps").num()); row = num("out_hidden_size"); mid = 4 * E; }
        } else {
            auto num = [&](const char* k) { auto it = g->ints.find(std::string("clip.vision.") + k); if (it == g->ints.end()) throw std::runtime_error(std::string("the vision file has no ") + k); return int(it->second); };
            auto type = g->strs.find("clip.projector_type"); if (type == g->strs.end()) type = g->strs.find("clip.vision.projector_type"); if (type == g->strs.end() || (type->second != "qwen3vl_merger" && type->second != "inkling2v" && type->second != "muse-glimmer-1.5")) throw std::runtime_error("this vision file is for another kind of model");
            if (type->second == "inkling2v") { kind = Ink; px = 20; one = 1200; hd = wide = 64; } if (type->second == "muse-glimmer-1.5") { kind = Muse; px = 14; one = 588; hd = wide = turn = 96; }
            E = num("embedding_length"); FF = num("feed_forward_length"); layers = num("block_count"); row = num("projection_dim"); if (E != HEADS * hd || num("attention.head_count") != HEADS || num("patch_size") != px || num("spatial_merge_size") != 2 || FF % 16 || row % 16) throw std::runtime_error("this vision encoder has another shape");
            for (auto& [n, t] : g->tensors) if (n.rfind("v.deepstack", 0) == 0) throw std::runtime_error("this vision encoder feeds several layers (deepstack), which is not supported"); auto ep = g->floats.find("clip.vision.attention.layer_norm_epsilon"); eps = ep == g->floats.end() ? 1e-6f : ep->second; mid = kind == Muse ? 4096 : 4 * E;
        }
        if (row % 16 || mid % 16) throw std::runtime_error("this vision encoder has another shape");
        L.resize(layers); std::atomic<int> next{0}; std::exception_ptr bad; std::vector<std::thread> ts;
        auto work = [&] { try { for (int l; (l = next++) < layers;) { L[l] = kind == Ling ? ling_layer(l) : kind == Hy4 ? hy4_layer(l) : kind >= Ink ? ink_layer(l) : Layer{}; if (kind != Qwen) continue; const std::string s = "v.blk." + std::to_string(l) + "."; L[l] = {mat(s + "attn_qkv", E, 3 * E), mat(s + "attn_out", E, E), mat(s + "ffn_up", E, FF), mat(s + "ffn_down", FF, E), norm(s + "ln1"), norm(s + "ln2")}; } } catch (...) { std::lock_guard<std::mutex> l(mu); bad = std::current_exception(); next = layers; } };
        for (int i = 0; i < 6; i++) ts.emplace_back(work); for (auto& t : ts) t.join(); if (bad) std::rethrow_exception(bad);
        const char *pw, *pb, *pt; uint64_t skip = 0;
        if (kind == Qwen) { m0 = mat("mm.0", 4 * E, mid); m2 = mat("mm.2", mid, row); post = norm("v.post_ln"); pw = "v.patch_embd.weight"; pb = "v.patch_embd.bias"; pt = "v.position_embd.weight"; }
        else if (kind == Ling) { m0 = mat("linear_proj.0", 4 * E, mid); m2 = mat("linear_proj.2", mid, row); post = norm("model.visual.merger.norm"); pw = "model.visual.patch_embed.proj.weight"; pb = "model.visual.patch_embed.proj.bias"; pt = "model.visual.pos_embed.weight"; }
        else if (kind == Ink) { const auto none = [&](int n) { float* b = keep<float>(n); std::fill(b, b + n, 0.0f); return b; }; m0 = pack(floats("mm.1.weight", uint64_t(4) * E * mid), none(mid), 4 * E, mid); m2 = pack(floats("mm.2.weight", uint64_t(mid) * row), none(row), mid, row); post = norm("v.pre_ln");  // it comes before the layers here
            summary = floats("v.class_embd", E); const auto at = floats("v.class_position_embd.weight", E); for (int e = 0; e < E; e++) summary[e] += at[e]; pw = "v.patch_embd.weight"; pb = nullptr; pt = "v.position_embd.weight"; }
        else if (kind == Muse) { const auto none = [&](int n) { float* b = keep<float>(n); std::fill(b, b + n, 0.0f); return b; }; m0 = pack(beside(floats("mm.0.weight", uint64_t(4) * E * mid)), none(mid), 4 * E, mid); m1 = pack(floats("mm.1.weight", uint64_t(mid) * mid), none(mid), mid, mid); m2 = pack(floats("mm.2.weight", uint64_t(mid) * row), none(row), mid, row);
            post = norm("v.post_ln"); before = norm("v.pre_ln"); pw = "v.patch_embd.weight"; pb = nullptr; pt = "v.position_embd.weight"; }
        else { const std::string s = "vit.perceive.proj."; m0 = pack(beside(floats(s + "0.weight", uint64_t(4) * E * mid)), vec(s + "0.bias", mid), 4 * E, mid); m2 = mat(s + "2", mid, row); post = {vec("vit.perceive.norm.weight", E), nullptr}; line = floats("vit.perceive.image_newline", row); pw = "vit.embeddings.patch_embedding.weight"; pb = "vit.embeddings.patch_embedding.bias"; pt = "vit.embeddings.position_embedding.weight"; skip = 1; }
        if (kind == Ling) { auto f = floats(pw, 1536ull * E); patch.resize(768ull * E); for (int e = 0; e < E; e++) for (int c = 0; c < 3; c++) for (int i = 0; i < 256; i++) patch[(size_t(e) * 3 + c) * 256 + i] = f[((size_t(e) * 3 + c) * 2) * 256 + i] + f[((size_t(e) * 3 + c) * 2 + 1) * 256 + i]; }  // two equal frames
        else { patch = floats(pw, uint64_t(one) * E); if (kind == Qwen || kind == Muse) { auto second = floats("v.patch_embd.weight.1", uint64_t(one) * E); for (size_t i = 0; i < patch.size(); i++) patch[i] += second[i]; } } if (pb) patch_bias = floats(pb, E); else patch_bias.assign(E, 0.0f);
        const uint64_t np = g->at(pt).dims.at(1) - skip; side = int(std::lround(std::sqrt(double(np)))); if (uint64_t(side) * side != np) throw std::runtime_error("bad position table"); table = floats(pt, (np + skip) * E); table.erase(table.begin(), table.begin() + ptrdiff_t(skip * E));
        const size_t P = (size_t(most) * 4 + !summary.empty() + 15) / 16 * 16, last = std::max(size_t(4 * E) * mid, size_t(mid) * row) * 2; const size_t front = P * std::max(E, (std::max(row, mid) + 3) / 4); size_t used = 0; auto lay = [&](bool real) { used = 0; auto take = [&]<class T>(T*& p, size_t n) { if (real) p = reinterpret_cast<T*>(vram + used); used = (used + n * sizeof(T) + 4095) & ~size_t(4095); };
            // F lies behind the first third of QKV, or behind the room for the result where that is wider (the 27B models): when one is filled, only that part or nothing of the other is in use. The last step's matrices (BIG) go over what only the layers need.
            take(QQ, P * wide * HEADS); take(KK, P * wide * HEADS); take(VV, P * wide * HEADS); take(X, P * E); take(O, P * E); used = std::max(used, (last + 4095) & ~size_t(4095)); BIG = real ? reinterpret_cast<half*>(vram) : nullptr;
            take(QKV, front + P * std::max(2 * E, FF / 2)); F = reinterpret_cast<half*>(QKV + front); take(A, P * E); take(STAGE, std::max(3 * E, FF) * size_t(E)); take(BIAS, std::max({3 * E, mid, FF, row})); take(NB, 2 * E); take(PW, size_t(one) * E); take(ROPE, P * turn); };
        lay(false); vram = sycl::malloc_device<uint8_t>(used, q); if (!vram) throw std::runtime_error("no VRAM for the vision encoder's work space"); vram_bytes = used; lay(true); q.memset(vram, 0, used);
        q.memcpy(PW, patch.data(), patch.size() * 4).wait_and_throw(); pin_x = keep<float>(std::max(P * std::max(E, one), P / 4 * row)); pin_rope = keep<float>(P * turn);
    }
    std::vector<float> beside(const std::vector<float>& f) { std::vector<float> o(f.size()); for (int n = 0; n < mid; n++) for (int c = 0; c < E; c++) for (int k = 0; k < 4; k++) o[(size_t(n) * 4 + k) * E + c] = f[(size_t(n) * E + c) * 4 + k]; return o; }  // some files have the 4 patches of a value side by side
    Layer ling_layer(int l) { const std::string s = "model.visual.blocks." + std::to_string(l) + "."; return {mat(s + "attn.qkv", E, 3 * E), mat(s + "attn.proj", E, E), mat(s + "mlp.linear_fc1", E, FF), mat(s + "mlp.linear_fc2", FF, E), norm(s + "norm1"), norm(s + "norm2")}; }
    Layer ink_layer(int l) {
        const std::string s = "v.blk." + std::to_string(l) + "."; std::vector<float> w; float* b = keep<float>(3 * E); int i = 0; for (const char* k : {"attn_q", "attn_k", "attn_v"}) { auto f = floats(s + k + ".weight", uint64_t(E) * E), z = floats(s + k + ".bias", E); w.insert(w.end(), f.begin(), f.end()); std::copy(z.begin(), z.end(), b + E * i++); }
        return {pack(w, b, E, 3 * E), mat(s + "attn_out", E, E), mat(s + "ffn_up", E, FF), mat(s + "ffn_down", FF, E), norm(s + "ln1"), norm(s + "ln2"), kind == Ink ? vec(s + "ls1.weight", E) : nullptr, kind == Ink ? vec(s + "ls2.weight", E) : nullptr}; }
    Layer hy4_layer(int l) {
        const std::string s = "vit.layers." + std::to_string(l) + ".", a = s + "self_attn."; std::vector<float> w; float* b = keep<float>(3 * E); int i = 0; for (const char* k : {"q_proj", "k_proj", "v_proj"}) { auto f = floats(a + k + ".weight", uint64_t(E) * E), z = floats(a + k + ".bias", E); w.insert(w.end(), f.begin(), f.end()); std::copy(z.begin(), z.end(), b + E * i++); }
        return {pack(w, b, E, 3 * E), mat(a + "o_proj", E, E), mat(s + "mlp.dense_h_to_4h", E, FF), mat(s + "mlp.dense_4h_to_h", FF, E), norm(s + "input_layernorm"), norm(s + "post_attention_layernorm")}; }
    ~Vision() { try { q.wait(); } catch (...) {} for (void* p : host) sycl::free(p, q); if (vram) sycl::free(vram, q); }

    template <After F_> void mul(const Mat& m, const half* x, int T, void* y, bool last = false) { half* at = last ? BIG : STAGE; q.memcpy(at, m.w, size_t(m.K) * m.N * 2); q.memcpy(BIAS, m.b, size_t(m.N) * 4); matmul<F_>(q, at, BIAS, x, m.K, m.N, T, y); }
    // out = layer norm of x, as fp16. Without a bias: only its size is taken out, not its mean
    template <class To> void ln(const Norm& n, const float* x, int T, To* out) {
        q.memcpy(NB, n.w, size_t(E) * 4); if (n.b) q.memcpy(NB + E, n.b, size_t(E) * 4); else q.memset(NB + E, 0, size_t(E) * 4); const bool centre = n.b != nullptr; const int E = this->E; const float e = eps; const float *w = NB, *b = NB + E;
        q.parallel_for(sycl::nd_range<1>(size_t(T) * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { auto sg = it.get_sub_group(); const int l = it.get_local_linear_id(); const size_t t = it.get_group_linear_id() * E; float m = 0, v = 0; for (int i = l; i < E; i += 16) m += x[t + i]; m = centre ? sycl::reduce_over_group(sg, m, sycl::plus<float>()) / E : 0.0f;
            for (int i = l; i < E; i += 16) { const float d = x[t + i] - m; v += d * d; } const float r = sycl::rsqrt(sycl::reduce_over_group(sg, v, sycl::plus<float>()) / E + e); for (int i = l; i < E; i += 16) out[t + i] = To((x[t + i] - m) * r * w[i] + b[i]); });
    }
    void add(float* x, const float* y, size_t n) { q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { x[i] += y[i]; }); }

    // x += y, for Inkling with a factor for each of the E values
    void grow(float* x, const float* y, int T, const float* by) { if (!by) return add(x, y, size_t(T) * E); q.memcpy(NB, by, size_t(E) * 4); const float* f = NB; const size_t e = E; q.parallel_for(sycl::range<1>(size_t(T) * e), [=](sycl::id<1> i) { x[i] += y[i] * f[i % e]; }); }

    void encode(const uint8_t* rgb, int w, int h, float* out) {
        const int cell = 2 * this->px, S = this->px, one = this->one; if (w < cell || h < cell || w % cell || h % cell || w > 65536 || h > 65536 || int64_t(w / cell) * (h / cell) > most) throw std::runtime_error("the image has a bad size, or is larger than --image-tokens allows");
        const int px = w / S, py = h / S, n = px * py, all = n + !summary.empty(), T = (all + 15) / 16 * 16, E = this->E; size_t i = 0; float* R = pin_rope; std::memset(R, 0, size_t(T) * turn * 4);
        // Patches in groups of 2 x 2. Each is 3 planes of 16 x 16 (Inkling: 20 x 20) values from -1 to 1. Inkling's summary token comes after them, at position 0; theirs start at 1.
        // Muse-Glimmer: window by window. Only the last window can hold a number of patches that is no multiple of 16.
        struct At { int y, x; }; std::vector<At> cells; std::vector<int> windows; const int side_ = kind == Muse ? 32 : std::max(px, py); for (int wy = 0; wy < py; wy += side_) for (int wx = 0; wx < px; wx += side_) { const size_t had = cells.size(); for (int ty = wy; ty < std::min(py, wy + side_); ty += 2) for (int tx = wx; tx < std::min(px, wx + side_); tx += 2) cells.push_back({ty, tx}); windows.push_back(int(cells.size() - had) * 4); }
        for (const auto [ty, tx] : cells) for (int dy = 0; dy < 2; dy++) for (int dx = 0; dx < 2; dx++, i++) { const int Y = ty + dy, Z = tx + dx; float* p = pin_x + i * one;
            for (int c = 0; c < 3; c++) for (int y = 0; y < S; y++) for (int x = 0; x < S; x++) p[(c * S + y) * S + x] = rgb[(size_t(Y * S + y) * w + Z * S + x) * 3 + c] * (1.0f / 255.0f / spread[c]) - mean[c] / spread[c];
            if (kind == Muse) for (int k = 0; k < 48; k++) { const double a = ((k < 24 ? Z : Y) + 1) * std::pow(10000.0, -(k % 24) / 24.0); R[i * 96 + k] = float(std::cos(a)); R[i * 96 + 48 + k] = float(std::sin(a)); }
            else if (kind == Ink) for (int k = 0; k < 32; k++) { const double a = ((k < 16 ? Z : Y) + 1) * std::pow(10000.0, -(k % 16) / 16.0); R[i * 72 + k] = float(std::cos(a)); R[i * 72 + 36 + k] = float(std::sin(a)); }
            else for (int k = 0; k < 36; k++) { const double a = kind == Hy4 ? 0 : (k < 18 ? Y : Z) * std::pow(10000.0, -2.0 * (k % 18) / 36); R[i * 72 + k] = float(std::cos(a)); R[i * 72 + 36 + k] = float(std::sin(a)); } }
        if (all > n) std::fill(R + size_t(n) * 72, R + size_t(n) * 72 + 36, 1.0f);
        std::memset(pin_x + size_t(n) * one, 0, size_t(T - n) * one * 4); q.memcpy(QKV, pin_x, size_t(T) * one * 4); q.memcpy(ROPE, R, size_t(T) * turn * 4);
        { const float *in = QKV, *pw = PW; float* x = X; q.parallel_for(sycl::nd_range<1>(size_t(T) * E * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { auto sg = it.get_sub_group(); const size_t g = it.get_group_linear_id(), t = g / E, e = g % E; float a = 0; for (int k = it.get_local_linear_id(); k < one; k += 16) a = sycl::mad(in[t * one + k], pw[e * one + k], a); a = sycl::reduce_over_group(sg, a, sycl::plus<float>()); if (sg.get_local_linear_id() == 0) x[g] = a; }).wait_and_throw(); }
        // Learned positions, stretched from the table's square to the image's shape (corners aligned, for Inkling pixel centres aligned, for Hy4 as PyTorch does that for a scale of (n + 0.1) / side), plus the patch bias.
        i = 0; const double more = kind == Hy4 ? 0.1 : 0, sx = px > 1 ? double(side - 1) / (px - 1) : 0, sy = py > 1 ? double(side - 1) / (py - 1) : 0;
        for (const auto [ty, tx] : cells) for (int dy = 0; dy < 2; dy++) for (int dx = 0; dx < 2; dx++, i++) { const double fy = kind >= Hy4 ? std::max(0.0, (ty + dy + 0.5) * side / (py + more) - 0.5) : (ty + dy) * sy, fx = kind >= Hy4 ? std::max(0.0, (tx + dx + 0.5) * side / (px + more) - 0.5) : (tx + dx) * sx; const int y0 = std::min(int(fy), side - 1), x0 = std::min(int(fx), side - 1), y1 = std::min(y0 + 1, side - 1), x1 = std::min(x0 + 1, side - 1); const float by = float(fy - y0), bx = float(fx - x0);
            const float *a = &table[(size_t(y0) * side + x0) * E], *b = &table[(size_t(y0) * side + x1) * E], *c = &table[(size_t(y1) * side + x0) * E], *d = &table[(size_t(y1) * side + x1) * E]; float* o = pin_x + i * E; for (int e = 0; e < E; e++) o[e] = (a[e] * (1 - bx) + b[e] * bx) * (1 - by) + (c[e] * (1 - bx) + d[e] * bx) * by + patch_bias[e]; }
        std::memset(pin_x + size_t(n) * E, 0, size_t(T - n) * E * 4); std::copy(summary.begin(), summary.end(), pin_x + size_t(n) * E); q.memcpy(O, pin_x, size_t(T) * E * 4); add(X, O, size_t(T) * E); if (kind == Ink) ln(post, X, T, X); if (kind == Muse) ln(before, X, T, X);
        int at = 0; const auto shift = [&](auto&& f) { if (hd == 64) f.template operator()<64>(); else f.template operator()<96>(); };
        for (auto& l : L) {
            ln(l.a, X, T, A); mul<After::None>(l.qkv, A, T, QKV);
            if (kind >= Ink) shift([&]<int D>() { const float *in = QKV, *rope = ROPE; half *qq = QQ, *kk = KK; bf16* vv = VV; q.parallel_for(sycl::range<2>(size_t(T), size_t(HEADS)), [=](sycl::id<2> id) { const size_t t = id[0], h = id[1]; const float* r = rope + t * (D == 64 ? 72 : D); half *Q = qq + (h * T + t) * D, *K = kk + (h * T + t / 8 * 8) * D; bf16* V = vv + (h * T + t / 16 * 16) * D;
                for (int c = 0; c < D; c++) { const int k = c / 2; const float C = r[k], S = r[(D == 64 ? 36 : D / 2) + k]; float v[2]; for (int m = 0; m < 2; m++) { const float* s = in + t * 3 * E + m * E + h * D; v[m] = c % 2 ? s[c - 1] * S + s[c] * C : s[c] * C - s[c + 1] * S; }  // neighbours turn together
                    Q[c] = half(v[0]); K[c / 16 * 128 + c % 16 / 2 * 16 + t % 8 * 2 + c % 2] = half(v[1]); V[c / 8 * 128 + t % 16 / 2 * 16 + c % 8 * 2 + t % 2] = bf16(in[t * 3 * E + 2 * E + h * D + c]); } }); 
                const float scale = 1.0f / std::sqrt(float(D)); if (kind == Ink || at == layers - 1 || at % 4 == 3) attention_wide<D>(q, QQ, KK, VV, all, T, scale, O, T);
                else for (size_t w = 0, from = 0; w < windows.size(); from += windows[w++]) attention_wide<D>(q, QQ + from * D, KK + from * D, VV + from * D, windows[w], T, scale, O + from * E, (windows[w] + 15) / 16 * 16); });
            else { const float *in = QKV, *rope = ROPE; half *qq = QQ, *kk = KK; bf16* vv = VV; q.parallel_for(sycl::range<2>(size_t(T), size_t(HEADS)), [=](sycl::id<2> id) { const size_t t = id[0], h = id[1]; const float* r = rope + t * 72; half *Q = qq + (h * T + t) * HD, *K = kk + (h * T + t / 8 * 8) * HD; bf16* V = vv + (h * T + t / 16 * 16) * HD;
                for (int c = 0; c < 72; c++) { const int k = c % 36; const float C = r[k], S = r[36 + k]; float v[2]; for (int m = 0; m < 2; m++) { const float* s = in + t * 3 * E + m * E + h * 72; v[m] = c < 36 ? s[k] * C - s[k + 36] * S : s[k] * S + s[k + 36] * C; }
                    Q[c] = half(v[0]); K[c / 16 * 128 + c % 16 / 2 * 16 + t % 8 * 2 + c % 2] = half(v[1]); V[c / 8 * 128 + t % 16 / 2 * 16 + c % 8 * 2 + t % 2] = bf16(in[t * 3 * E + 2 * E + h * 72 + c]); } }); attention(q, QQ, KK, VV, n, T, 1.0f / std::sqrt(72.0f), O); }
            { const float* o = O; half* a = A; q.parallel_for(sycl::range<1>(size_t(T) * E), [=](sycl::id<1> i) { a[i] = half(o[i]); }); }
            mul<After::None>(l.out, A, T, O); grow(X, O, T, l.by); ln(l.b, X, T, A); if (kind >= Ink) mul<After::Erf>(l.up, A, T, F); else mul<After::Gelu>(l.up, A, T, F); mul<After::None>(l.down, F, T, O); grow(X, O, T, l.by2); at++;
        }
        const int rows = n / 4, TR = (rows + 15) / 16 * 16; q.memset(A, 0, size_t(TR) * 4 * E * 2); if (kind == Ink) { const float* x = X; half* a = A; q.parallel_for(sycl::range<1>(size_t(n) * E), [=](sycl::id<1> i) { a[i] = half(x[i]); }); } else ln(post, X, n, A); if (kind == Qwen) mul<After::Gelu>(m0, A, TR, F, true);
        else for (int step = 0; step < (m1.w ? 2 : 1); step++) { mul<After::None>(step ? m1 : m0, step ? F : A, TR, QKV, true); const float* y = QKV; half* f = F; q.parallel_for(sycl::range<1>(size_t(TR) * mid), [=](sycl::id<1> i) { const float v = y[i]; f[i] = half(0.5f * v * (1.0f + sycl::erf(v * 0.70710678f))); }); }  // the others use the exact function here
        mul<After::None>(m2, F, TR, QKV, true); float* pin = pin_x; q.memcpy(pin, QKV, size_t(rows) * row * 4).wait_and_throw(); const int cols = w / cell; if (windows.size() > 1) for (int r = 0; r < rows; r++) std::memcpy(out + size_t(cells[r].y / 2 * cols + cells[r].x / 2) * row, pin + size_t(r) * row, size_t(row) * 4); else if (line.empty()) std::memcpy(out, pin, size_t(rows) * row * 4); else for (int y = 0; y < h / cell; y++) { float* o = out + size_t(y) * (cols + 1) * row; std::memcpy(o, pin + size_t(y) * cols * row, size_t(cols) * row * 4); std::copy(line.begin(), line.end(), o + size_t(cols) * row); }
    }
};
template <class Fn> int guard(char* err, int n, Fn&& f) { try { f(); return 0; } catch (std::exception& x) { if (err && n > 0) snprintf(err, size_t(n), "%s", x.what()); return 1; } }
} // namespace

struct B4aVision { Vision v; };
static B4aVision* open(const char* p, int most, char* err, int n) { B4aVision* r = nullptr; guard(err, n, [&] { r = new B4aVision{{p, most}}; }); return r; }
static void about(B4aVision* v, int* row, int* cell, int* extra, uint64_t* vram) { *row = v->v.row; *cell = 2 * v->v.px; *extra = !v->v.line.empty(); *vram = v->v.vram_bytes; }
static int encode(B4aVision* v, const uint8_t* rgb, int w, int h, float* out, char* err, int n) { return guard(err, n, [&] { v->v.encode(rgb, w, h, out); }); }
static void close(B4aVision* v) { delete v; }
extern "C" B4A_EXPORT const B4aVisionModule* b4a_vision(void) { static const B4aVisionModule m = {B4A_VISION_VERSION, open, about, encode, close}; return &m; }
