// Qwen4 35B "Compact" by Strata: its experts, and how the rest of the file becomes the matrices strata_qwen4.hpp promises. The experts stay as they are, for
// kernels_compact.hpp. References: Strata's terminal/tools/qwen4_strata_reader.py and engine/src/q4lite (MIT).
#pragma once
#include <cmath>
#include "gguf.hpp"
#include "mixed_format.hpp"

namespace b4a::compact {
constexpr int SCALES = 1024;  // an expert begins with 512 scales as 16-bit floats
struct Kind { uint8_t gu, dn; };
inline constexpr Kind KINDS[4] = {{1, 1}, {7, 7}, {3, 4}, {4, 4}};  // the formats of an expert's two matrices, as numbered in the file
inline int kind_of(const StrataExpert& x) { for (int k = 0; k < 4; k++) if (KINDS[k].gu == x.gu && KINDS[k].dn == x.dn) return k; throw std::runtime_error("an expert in an unknown pair of formats"); }
// Calls f.operator()<gate and up, down>() with an expert's formats.
template <class Fn> void with_kind(int k, Fn&& f) {
    switch (k) { case 0: f.template operator()<MFmt::S1_K, MFmt::S1_K>(); break; case 1: f.template operator()<MFmt::S2_E, MFmt::S2_E>(); break; case 2: f.template operator()<MFmt::S3_K, MFmt::S4_K>(); break; default: f.template operator()<MFmt::S4_K, MFmt::S4_K>(); }
}
template <MFmt A> constexpr size_t down_at() { return SCALES + 64 * 8 * size_t(m_unit<A>()); }  // gate and up: 1024 rows of 2048
template <MFmt A, MFmt B> constexpr size_t expert_bytes() { return (down_at<A>() + 128 * 2 * size_t(m_unit<B>()) + 63) & ~size_t(63); }
inline size_t expert_size(int kind) { size_t n = 0; with_kind(kind, [&]<MFmt A, MFmt B> { n = expert_bytes<A, B>(); }); return n; }
// One expert from the file, in the layout the card reads.
inline void pack_expert(int kind, const uint8_t* src, size_t down, uint8_t* dst) {
    with_kind(kind, [&]<MFmt A, MFmt B> { std::memset(dst + expert_bytes<A, B>() - 64, 0, 64); std::memcpy(dst, src, SCALES); const uint8_t* p = src + SCALES;
        for (int r = 0; r < 1024; r++) for (int u = 0; u < 8; u++, p += MTr<A>::src) m_pack<A>(p, dst + SCALES + (size_t(r / 16) * 8 + u) * m_unit<A>(), r % 16);
        p = src + down; for (int r = 0; r < 2048; r++) for (int u = 0; u < 2; u++, p += MTr<B>::src) m_pack<B>(p, dst + down_at<A>() + (size_t(r / 16) * 2 + u) * m_unit<B>(), r % 16); });
}
inline void turn128(float* x, int K) { for (; K > 0; K -= 128, x += 128) { for (int h = 1; h < 128; h *= 2) for (int i = 0; i < 128; i += 2 * h) for (int j = i; j < i + h; j++) { const float a = x[j], b = x[j + h]; x[j] = a + b; x[j + h] = a - b; } for (int i = 0; i < 128; i++) x[i] *= 0.08838834764831845f; } }

// The recurrent layers have two value heads per key head. The file keeps such a pair together; a GGUF has all first ones, then all second ones.
constexpr int head(int h) { return h < 16 ? 2 * h : 2 * (h - 16) + 1; }
inline uint64_t source_row(int order, uint64_t r) { switch (order) { case 1: return head(int(r)); case 2: return uint64_t(head(int(r / 128))) * 128 + r % 128; case 3: return r < 4096 ? r : 4096 + source_row(2, r - 4096); default: return r; } }  // 1: a row per value head, 2: 128, 3: 128 after the queries and keys

// Rows row0 .. row0 + n - 1 of a tensor that present() described, in the format it promised. par: runs f(i) for i < n on several threads.
template <class Par> void make_rows(const Gguf& f, const std::string& name, uint64_t row0, uint64_t n, uint8_t* out, Par&& par) {
    const Made& m = f.made.at(name); const uint64_t K = m.width; const bool q8 = f.at(name).type == 8; const size_t row = q8 ? K / 32 * 34 : K * 4; uint64_t start = 0; std::vector<uint8_t> raw;
    for (auto& p : m.parts) { const uint64_t a = std::max(row0, start), b = std::min(row0 + n, start + p.rows), first = start; start += p.rows; if (a >= b) continue; const Tensor& t = f.own.at(p.from); const uint64_t rows = t.bytes / (K / block_info(t.type).weights * block_info(t.type).bytes), rb = t.bytes / rows, C = 8 << 20; const uint64_t from = t.offset + p.first * rb, len = p.rows * rb; raw.resize(len);
        par(int((len + C - 1) / C), [&](int i) { const uint64_t o = uint64_t(i) * C; f.read(from + o, raw.data() + o, std::min(C, len - o)); }, 8);
        par(int((b - a + 63) / 64), [&](int g) { std::vector<float> x(K), y; for (uint64_t r = a + uint64_t(g) * 64; r < std::min(b, a + uint64_t(g) * 64 + 64); r++) { any_row(t.type, raw.data() + source_row(p.order, r - first) * rb, int(K), x.data()); if (t.type >= 1000) turn128(x.data(), int(K));
                if (m.op == 1) for (float& v : x) v += 1.0f; else if (m.op == 2) for (float& v : x) v = -std::exp(v); else if (m.op == 3) { y = x; for (int h = 0; h < 32; h++) std::memcpy(&x[h * 128], &y[head(h) * 128], 512); }
                uint8_t* to = out + (r - row0) * row; if (q8) to_q8(x.data(), int(K), to); else std::memcpy(to, x.data(), row); } }, 64); }
}
} // namespace b4a::compact
