// Dense-layer formats: scalar CPU reference, and the packed layout the Arc kernels read.
#pragma once
#include "iq_formats.hpp"

namespace b4a {

// Numbered apart from Fmt on purpose: Windows symbol names drop the enum type, so f<Fmt(2)> and f<DFmt(2)> would silently merge.
enum class DFmt { Q8_0 = 100, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_XS };

// words: u32 of weight bits per 32 weights.  sc: scale bytes per 32 weights.  mn: "minimum" bytes per 32 weights.
template <DFmt F> struct DTr;
template <> struct DTr<DFmt::Q8_0>   { static constexpr int src = 34,  src_w = 32,  words = 8, sc = 0, mn = 0; static constexpr const char* name = "Q8_0"; };
template <> struct DTr<DFmt::Q3_K>   { static constexpr int src = 110, src_w = 256, words = 3, sc = 2, mn = 0; static constexpr const char* name = "Q3_K"; };
template <> struct DTr<DFmt::Q4_K>   { static constexpr int src = 144, src_w = 256, words = 4, sc = 1, mn = 1; static constexpr const char* name = "Q4_K"; };
template <> struct DTr<DFmt::Q5_K>   { static constexpr int src = 176, src_w = 256, words = 5, sc = 1, mn = 1; static constexpr const char* name = "Q5_K"; };
template <> struct DTr<DFmt::Q6_K>   { static constexpr int src = 210, src_w = 256, words = 6, sc = 2, mn = 0; static constexpr const char* name = "Q6_K"; };
template <> struct DTr<DFmt::IQ4_XS> { static constexpr int src = 136, src_w = 256, words = 4, sc = 1, mn = 0; static constexpr const char* name = "IQ4_XS"; };

inline constexpr int8_t kIQ4[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

template <DFmt F> constexpr size_t src_row_bytes(int K) { return size_t(K) / DTr<F>::src_w * DTr<F>::src; }

// Packed row, for I = K/512 sub-blocks (of 32 weights) per lane and 16 lanes. Lane l owns sub-blocks l*I .. l*I+I-1.
//   [weight planes: word w of sub-block i at (i*words + w)*16 + lane]
//   Q8_0:   [fp16 scale at i*16 + lane]
//   others: [scale bytes][min bytes], four sub-blocks per u32 at (i/4)*16 + lane
//           (K = 512 has one sub-block per lane: plain bytes at lane); then fp16 d (and dmin) per 256 weights
// The weights match ggml exactly. Scales are widened to whole bytes, so Q3_K grows by 4% and Q4_K and Q5_K by 2-3%.
// K = 256 packs two rows together, one in lanes 0-7 and one in lanes 8-15.
template <DFmt F> constexpr int rows_per_unit(int K) { return K == 256 ? 2 : 1; }
constexpr int sub_per_lane(int K) { return K == 256 ? 1 : K / 512; }
template <DFmt F> constexpr size_t off_scale(int K) { return size_t(sub_per_lane(K)) * 16 * 4 * DTr<F>::words; }
template <DFmt F> constexpr size_t off_min(int K) { return off_scale<F>(K) + size_t(sub_per_lane(K)) * 16 * DTr<F>::sc; }
template <DFmt F> constexpr size_t off_dd(int K) { return off_min<F>(K) + size_t(sub_per_lane(K)) * 16 * DTr<F>::mn; }
template <DFmt F> constexpr size_t unit_bytes(int K) {
    if (F == DFmt::Q8_0) return off_scale<F>(K) + size_t(sub_per_lane(K)) * 32;
    return (off_dd<F>(K) + size_t(K) / 256 * (DTr<F>::mn ? 4 : 2) + 3) & ~size_t(3);
}
template <DFmt F> constexpr size_t packed_bytes(size_t N, int K) { return (N / rows_per_unit<F>(K) * unit_bytes<F>(K) + 63) & ~size_t(63); }

inline int q3_scale(const uint8_t* c, int j) { return ((j < 8 ? c[j] & 15 : c[j - 8] >> 4) | (c[8 + j % 4] >> (2 * (j / 4)) & 3) << 4) - 32; }

// Plain decode of one row straight from GGUF bytes: value = scale[i/16] * w[i] - minimum[i/16].
template <DFmt F> void decode_row(const uint8_t* p, int K, int* w, double* scale, double* minimum) {
    for (int b = 0; b < K / DTr<F>::src_w; b++, p += DTr<F>::src) {
        int* q = w + b * DTr<F>::src_w; double *s = scale + b * DTr<F>::src_w / 16, *m = minimum + b * DTr<F>::src_w / 16;
        if constexpr (F == DFmt::Q8_0) { double d = half_to_float(rd16(p)); for (int i = 0; i < 32; i++) q[i] = int8_t(p[2 + i]); s[0] = s[1] = d; m[0] = m[1] = 0; }
        else if constexpr (F == DFmt::Q4_K || F == DFmt::Q5_K) {
            double d = half_to_float(rd16(p)), dm = half_to_float(rd16(p + 2)); const uint8_t *c = p + 4, *h = p + 16, *l = F == DFmt::Q5_K ? p + 48 : p + 16;
            for (int j = 0; j < 8; j++) {
                int sc = j < 4 ? c[j] & 63 : (c[j + 4] & 15) | (c[j - 4] >> 6) << 4, mn = j < 4 ? c[j + 4] & 63 : (c[j + 4] >> 4) | (c[j] >> 6) << 4;
                s[2 * j] = s[2 * j + 1] = d * sc; m[2 * j] = m[2 * j + 1] = dm * mn;
                for (int i = 0; i < 32; i++) { int v = l[j / 2 * 32 + i] >> (4 * (j & 1)) & 15; if (F == DFmt::Q5_K) v |= (h[i] >> j & 1) << 4; q[j * 32 + i] = v; }
            }
        } else if constexpr (F == DFmt::Q6_K) {
            double d = half_to_float(rd16(p + 208));
            for (int i = 0; i < 256; i++) { int g = i / 128, j = i % 128, r = j / 32, k = j % 32; q[i] = (((p[g * 64 + (r & 1) * 32 + k] >> (r < 2 ? 0 : 4)) & 15) | ((p[128 + g * 32 + k] >> (2 * r)) & 3) << 4) - 32; }
            for (int j = 0; j < 16; j++) { s[j] = d * int8_t(p[192 + j]); m[j] = 0; }
        } else if constexpr (F == DFmt::Q3_K) {
            double d = half_to_float(rd16(p + 108)); const uint8_t *l = p + 32, *c = p + 96;
            for (int i = 0; i < 256; i++) { int g = i / 128, r = i % 128 / 32, k = i % 32; q[i] = ((l[g * 32 + k] >> (2 * r) & 3) | (p[k] >> (i / 32) & 1) << 2) - 4; }
            for (int j = 0; j < 16; j++) { s[j] = d * q3_scale(c, j); m[j] = 0; }
        } else {
            double d = half_to_float(rd16(p)); uint16_t sh = rd16(p + 2);
            for (int j = 0; j < 8; j++) { int ls = ((p[4 + j / 2] >> (4 * (j & 1)) & 15) | (sh >> (2 * j) & 3) << 4) - 32; s[2 * j] = s[2 * j + 1] = d * ls; m[2 * j] = m[2 * j + 1] = 0;
                for (int i = 0; i < 32; i++) q[j * 32 + i] = kIQ4[p[8 + j * 16 + i % 16] >> (i < 16 ? 0 : 4) & 15]; }
        }
    }
}

// Packs rows_per_unit rows into one unit.
template <DFmt F> void pack_unit(const uint8_t* src, uint8_t* dst, int K) {
    const int I = sub_per_lane(K), W = DTr<F>::words; std::memset(dst, 0, unit_bytes<F>(K));
    auto* pl = reinterpret_cast<uint32_t*>(dst); uint8_t *sc = dst + off_scale<F>(K), *mn = dst + off_min<F>(K), *dd = dst + off_dd<F>(K);
    for (int row = 0; row < rows_per_unit<F>(K); row++, src += src_row_bytes<F>(K)) for (int sb = 0; sb < K / 32; sb++) {
        const int lane = row * 8 + sb / I, i = sb % I; uint8_t v[32]; uint32_t w[8] = {};
        const uint8_t* p = src + size_t(sb * 32 / DTr<F>::src_w) * DTr<F>::src; const int j = sb & 7, at = I < 4 ? i * 16 + lane : (i / 4 * 16 + lane) * 4 + (i & 3);
        if constexpr (F == DFmt::Q8_0) { std::memcpy(w, p + 2, 32); std::memcpy(sc + (i * 16 + lane) * 2, p, 2); }
        else {
            if constexpr (F == DFmt::Q4_K || F == DFmt::Q5_K) {
                const uint8_t *c = p + 4, *h = p + 16, *l = F == DFmt::Q5_K ? p + 48 : p + 16;
                sc[at] = j < 4 ? c[j] & 63 : (c[j + 4] & 15) | (c[j - 4] >> 6) << 4; mn[at] = j < 4 ? c[j + 4] & 63 : (c[j + 4] >> 4) | (c[j] >> 6) << 4;
                for (int k = 0; k < 32; k++) { v[k] = l[j / 2 * 32 + k] >> (4 * (j & 1)) & 15; if (F == DFmt::Q5_K) v[k] |= (h[k] >> j & 1) << 4; }
                if (j == 0) std::memcpy(dd + sb / 8 * 4, p, 4);
            } else if constexpr (F == DFmt::Q6_K) {
                const int g = j / 4, r = j % 4; for (int k = 0; k < 32; k++) v[k] = ((p[g * 64 + (r & 1) * 32 + k] >> (r < 2 ? 0 : 4)) & 15) | ((p[128 + g * 32 + k] >> (2 * r)) & 3) << 4;
                sc[at] = p[192 + 2 * j]; sc[I * 16 + at] = p[192 + 2 * j + 1]; if (j == 0) std::memcpy(dd + sb / 8 * 2, p + 208, 2);
            } else if constexpr (F == DFmt::Q3_K) {
                const int g = j / 4, r = j % 4; for (int k = 0; k < 32; k++) v[k] = (p[32 + g * 32 + k] >> (2 * r) & 3) | (p[k] >> j & 1) << 2;
                sc[at] = uint8_t(q3_scale(p + 96, 2 * j)); sc[I * 16 + at] = uint8_t(q3_scale(p + 96, 2 * j + 1)); if (j == 0) std::memcpy(dd + sb / 8 * 2, p + 108, 2);
            } else {
                sc[at] = uint8_t(int8_t(((p[4 + j / 2] >> (4 * (j & 1)) & 15) | (rd16(p + 2) >> (2 * j) & 3) << 4) - 32)); if (j == 0) std::memcpy(dd + sb / 8 * 2, p, 2);
                const uint8_t* l = p + 8 + j * 16; auto nib = [&](int k) { return uint32_t(l[k & 15] >> (k < 16 ? 0 : 4) & 15); };
                for (int k = 0; k < 16; k++) w[k / 4] |= (nib(2 * k) | nib(2 * k + 1) << 4) << (8 * (k & 3));  // each byte indexes a table of neighbouring weight pairs
            }
            if constexpr (F == DFmt::Q3_K) for (int k = 0; k < 32; k++) { w[k / 16] |= uint32_t(v[k] & 3) << (8 * (k & 3) + 2 * ((k / 4) & 3)); w[2] |= uint32_t(v[k] >> 2) << (8 * (k & 3) + k / 4); }
            else if constexpr (F != DFmt::IQ4_XS) for (int k = 0; k < 32; k++) {  // word k/4: low nibble pairs with x word k/4, high nibble with k/4 + 4
                w[(k / 4) & 3] |= uint32_t(v[k] & 15) << (8 * (k & 3) + (k < 16 ? 0 : 4));
                if constexpr (F == DFmt::Q5_K) w[4] |= uint32_t(v[k] >> 4) << (8 * (k & 3) + k / 4);
                if constexpr (F == DFmt::Q6_K) w[4 + k / 16] |= uint32_t(v[k] >> 4) << (8 * (k & 3) + 2 * ((k / 4) & 3));
            }
        }
        for (int k = 0; k < W; k++) pl[(i * W + k) * 16 + lane] = w[k];
    }
}
template <DFmt F> void pack_matrix(const uint8_t* src, uint8_t* dst, size_t unit0, size_t unit1, int K) {
    for (size_t u = unit0; u < unit1; u++) pack_unit<F>(src + u * rows_per_unit<F>(K) * src_row_bytes<F>(K), dst + u * unit_bytes<F>(K), K);
}

// Calls f.template operator()<DFmt>() for the formats above. Returns false for anything else.
template <class Fn> bool with_dfmt(uint32_t ggml_type, Fn&& f) {
    switch (ggml_type) {
        case 8: f.template operator()<DFmt::Q8_0>(); return true;  case 11: f.template operator()<DFmt::Q3_K>(); return true; case 12: f.template operator()<DFmt::Q4_K>(); return true;
        case 13: f.template operator()<DFmt::Q5_K>(); return true; case 14: f.template operator()<DFmt::Q6_K>(); return true; case 23: f.template operator()<DFmt::IQ4_XS>(); return true;
        default: return false;
    }
}
// Is there a dense kernel for an N x K matrix in this format?
inline bool dense_supported(uint32_t ggml_type, uint64_t K, uint64_t N) {
    bool ok = false; with_dfmt(ggml_type, [&]<DFmt F> { ok = K == 512 || K == 2048 || K == 4096 || (F == DFmt::Q8_0 && (K == 8192 || (K == 256 && N % 2 == 0))); }); return ok;
}

// Weight pairs for each IQ4_XS byte.
inline std::vector<uint16_t> iq4_pair_table() { std::vector<uint16_t> t(256); for (int i = 0; i < 256; i++) t[i] = uint16_t(uint8_t(kIQ4[i & 15]) | uint8_t(kIQ4[i >> 4]) << 8); return t; }
} // namespace b4a
