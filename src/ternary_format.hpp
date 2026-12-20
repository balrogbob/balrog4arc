// Ternary weights as stored in the files (PrismML's PTQ1_0 and PQ2_0) and as we keep them in VRAM.
#pragma once
#include "gguf.hpp"
#include "dense_formats.hpp"

namespace b4a {
enum class TFmt { PTQ1_0 = 143, PQ2_0 = 142 };  // ggml type numbers
constexpr size_t tern_src_block(TFmt F) { return F == TFmt::PTQ1_0 ? 28 : 34; }
constexpr bool tern_width(uint64_t K) { return K == 5120 || K == 6144 || K == 17408; }

// 16 rows are packed together. Block b (128 columns) is 512 bytes at b*512: rows 0-7, then rows 8-15, each as 8 groups of 16 columns with
// one 32-bit word per row. After all blocks: fp16 scales, b*16 + row.
constexpr size_t tern_group(int K) { return size_t(K) / 128 * 544; }
constexpr size_t tern_bytes(size_t N, int K) { return N / 16 * tern_group(K); }

// Codes 0, 1, 2 for -1, 0, 1, and the scale, of one 128-weight block in the file.
template <TFmt F> uint16_t tern_decode(const uint8_t* p, uint8_t* v) {
    if constexpr (F == TFmt::PQ2_0) { for (int i = 0; i < 128; i++) v[i] = p[2 + i / 4] >> (2 * (i & 3)) & 3; return rd16(p); }
    else {
        static constexpr int pw[5] = {1, 3, 9, 27, 81}; int at = 0, first = 0;
        for (auto [n, digits] : {std::pair{16, 5}, {8, 5}, {2, 4}}) { for (int d = 0; d < digits; d++) for (int b = 0; b < n; b++) v[at++] = uint8_t(((p[first + b] * pw[d]) & 255) * 3 >> 8); first += n; }
        return rd16(p + 26);
    }
}
// Packs 16 rows.
template <TFmt F> void tern_pack(const uint8_t* src, uint8_t* dst, int K) {
    const int B = K / 128; std::memset(dst, 0, tern_group(K)); auto* w = reinterpret_cast<uint32_t*>(dst); auto* sc = reinterpret_cast<uint16_t*>(dst + size_t(B) * 512);
    for (int r = 0; r < 16; r++) for (int b = 0; b < B; b++, src += tern_src_block(F)) {
        uint8_t v[128]; sc[b * 16 + r] = tern_decode<F>(src, v); for (int k = 0; k < 128; k++) w[b * 128 + r / 8 * 64 + k / 16 * 8 + r % 8] |= uint32_t(v[k]) << (2 * (k % 16));
    }
}
constexpr bool tern_type(uint32_t t) { return t == 142 || t == 143; }
template <class Fn> bool with_tfmt(uint32_t t, Fn&& f) { if (t == 143) f.template operator()<TFmt::PTQ1_0>(); else if (t == 142) f.template operator()<TFmt::PQ2_0>(); else return false; return true; }
// One row as floats.
template <TFmt F> void tern_row(const uint8_t* p, int K, float* out) {
    for (int b = 0; b < K / 128; b++, p += tern_src_block(F)) { uint8_t v[128]; const float s = float(half_to_float(tern_decode<F>(p, v))); for (int i = 0; i < 128; i++) out[b * 128 + i] = s * float(int(v[i]) - 1); }
}
// Normalized Walsh-Hadamard transform of every 1024 values, its own inverse.
inline void hadamard1024(float* x, int K) {
    for (; K > 0; K -= 1024, x += 1024) { for (int h = 1; h < 1024; h *= 2) for (int i = 0; i < 1024; i += 2 * h) for (int j = i; j < i + h; j++) { const float a = x[j], b = x[j + h]; x[j] = a + b; x[j + h] = a - b; } for (int i = 0; i < 1024; i++) x[i] *= 1.0f / 32; }
}
} // namespace b4a
