// Matrix products, attention and small functions for MOSS-Image on the CPU. AVX2, and VNNI where the CPU has it. The int8 matrices lie as moss_weights.hpp packs
// them for the card: 8 rows together, 4 columns of each at a time, which is also what VNNI wants. The code is our own.
#pragma once
#include <condition_variable>
#include <functional>
#include <mutex>
#include "cpu_kernels.hpp"
#include "moss_weights.hpp"

namespace b4a::moss::cpu {
// Threads on all cores, fast and slow. Work here comes in pieces of many milliseconds, so the threads sleep in between; whoever is free takes the next piece.
class Threads {
    std::vector<std::thread> t_; std::mutex m_; std::condition_variable go_, back_; const std::function<void(size_t)>* f_ = nullptr; std::atomic<size_t> next_{0}; size_t n_ = 0, at_work_ = 0; uint64_t round_ = 0; bool end_ = false; std::exception_ptr bad_;
    void help() { try { for (size_t i; (i = next_++) < n_;) (*f_)(i); } catch (...) { std::lock_guard<std::mutex> l(m_); if (!bad_) bad_ = std::current_exception(); next_ = n_; } }
public:
    explicit Threads(int n = 0) { if (n < 1) n = std::max(1, int(std::thread::hardware_concurrency())); for (int i = 1; i < n; i++) t_.emplace_back([this] { uint64_t seen = 0; std::unique_lock<std::mutex> l(m_); while (true) { go_.wait(l, [&] { return end_ || round_ != seen; }); if (end_) return; seen = round_; l.unlock(); help(); l.lock(); if (!--at_work_) back_.notify_one(); } }); }
    ~Threads() { { std::lock_guard<std::mutex> l(m_); end_ = true; } go_.notify_all(); for (auto& x : t_) x.join(); }
    int size() const { return int(t_.size()) + 1; }
    void run(size_t n, const std::function<void(size_t)>& f) { if (!n) return; { std::lock_guard<std::mutex> l(m_); f_ = &f; n_ = n; next_ = 0; at_work_ = t_.size(); round_++; } go_.notify_all(); help(); std::unique_lock<std::mutex> l(m_); back_.wait(l, [&] { return !at_work_; }); if (bad_) { auto e = bad_; bad_ = nullptr; std::rethrow_exception(e); } }
};
// Memory that is not cleared first, on a cache line's border.
template <class T> struct Block { T* p = nullptr; size_t n = 0; Block() = default; explicit Block(size_t k) : p(static_cast<T*>(_mm_malloc(k * sizeof(T) + 64, 64))), n(k) { if (!p) throw std::runtime_error("out of system RAM"); } Block(Block&& o) noexcept : p(o.p), n(o.n) { o.p = nullptr; o.n = 0; } Block& operator=(Block&& o) noexcept { std::swap(p, o.p); std::swap(n, o.n); return *this; } ~Block() { if (p) _mm_free(p); } operator T*() const { return p; } T* get() const { return p; } };

#pragma clang attribute push(__attribute__((target("avx2,fma,f16c,avxvnni"))), apply_to = function)
// T tokens (bytes + 128) by G groups of 8 rows. sum: 128 times the sum of each row.
template <int T, int G> inline void bytes_vnni(const int8_t* w, size_t K, const uint8_t* x, const float* scale, const int32_t* sum, const float* xs, float* out, size_t ld, bool add) {
    __m256i a[T][G]; for (int t = 0; t < T; t++) for (int g = 0; g < G; g++) a[t][g] = _mm256_setzero_si256();
    for (size_t k = 0; k < K; k += 4) { __m256i v[G]; for (int g = 0; g < G; g++) v[g] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + (size_t(g) * K + k) * 8));
        for (int t = 0; t < T; t++) { int four; std::memcpy(&four, x + size_t(t) * K + k, 4); const __m256i u = _mm256_set1_epi32(four); for (int g = 0; g < G; g++) a[t][g] = _mm256_dpbusd_avx_epi32(a[t][g], u, v[g]); } }
    for (int t = 0; t < T; t++) for (int g = 0; g < G; g++) { float* o = out + size_t(t) * ld + g * 8; const __m256 v = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(a[t][g], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sum + g * 8)))), _mm256_mul_ps(_mm256_loadu_ps(scale + g * 8), _mm256_set1_ps(xs[t]))); _mm256_storeu_ps(o, add ? _mm256_add_ps(_mm256_loadu_ps(o), v) : v); }
}
#pragma clang attribute pop
#pragma clang attribute push(__attribute__((target("avx2,fma,f16c"))), apply_to = function)
template <int T, int G> inline void bytes_avx2(const int8_t* w, size_t K, const uint8_t* x, const float* scale, const int32_t*, const float* xs, float* out, size_t ld, bool add) {
    __m256i a[T][G]; for (int t = 0; t < T; t++) for (int g = 0; g < G; g++) a[t][g] = _mm256_setzero_si256(); const __m256i one = _mm256_set1_epi16(1), half = _mm256_set1_epi8(char(-128));
    for (size_t k = 0; k < K; k += 4) for (int t = 0; t < T; t++) { int four; std::memcpy(&four, x + size_t(t) * K + k, 4); const __m256i s = _mm256_xor_si256(_mm256_set1_epi32(four), half), u = _mm256_abs_epi8(s);
        for (int g = 0; g < G; g++) a[t][g] = _mm256_add_epi32(a[t][g], _mm256_madd_epi16(_mm256_maddubs_epi16(u, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + (size_t(g) * K + k) * 8)), s)), one)); }
    for (int t = 0; t < T; t++) for (int g = 0; g < G; g++) { float* o = out + size_t(t) * ld + g * 8; const __m256 v = _mm256_mul_ps(_mm256_cvtepi32_ps(a[t][g]), _mm256_mul_ps(_mm256_loadu_ps(scale + g * 8), _mm256_set1_ps(xs[t]))); _mm256_storeu_ps(o, add ? _mm256_add_ps(_mm256_loadu_ps(o), v) : v); }
}
// M rows of a (K wide) by a panel of 16 columns: c = a b, or c += a b.
template <int M> inline void floats(size_t K, const float* a, size_t lda, const float* b, float* c, size_t ldc, bool add) {
    __m256 s[M][2]; for (int m = 0; m < M; m++) s[m][0] = s[m][1] = _mm256_setzero_ps();
    for (size_t k = 0; k < K; k++) { const __m256 x = _mm256_loadu_ps(b + k * 16), y = _mm256_loadu_ps(b + k * 16 + 8); for (int m = 0; m < M; m++) { const __m256 v = _mm256_broadcast_ss(a + size_t(m) * lda + k); s[m][0] = _mm256_fmadd_ps(v, x, s[m][0]); s[m][1] = _mm256_fmadd_ps(v, y, s[m][1]); } }
    for (int m = 0; m < M; m++) for (int i = 0; i < 2; i++) { float* o = c + size_t(m) * ldc + i * 8; _mm256_storeu_ps(o, add ? _mm256_add_ps(_mm256_loadu_ps(o), s[m][i]) : s[m][i]); }
}
inline __m256 exp8(__m256 x) {
    x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.0f)), _mm256_set1_ps(88.0f)); const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC); x = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), x); x = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4f), x);
    __m256 y = _mm256_set1_ps(1.9875691500e-4f); for (float c : {1.3981999507e-3f, 8.3334519073e-3f, 4.1665795894e-2f, 1.6666665459e-1f, 5.0000001201e-1f, 1.0f, 1.0f}) y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(c));
    return _mm256_mul_ps(y, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23)));
}
inline __m256 tanh8(__m256 x) { const __m256 one = _mm256_set1_ps(1.0f); return _mm256_sub_ps(one, _mm256_div_ps(_mm256_set1_ps(2.0f), _mm256_add_ps(exp8(_mm256_add_ps(x, x)), one))); }
inline __m256 sigmoid8(__m256 x) { const __m256 one = _mm256_set1_ps(1.0f); return _mm256_div_ps(one, _mm256_add_ps(one, exp8(_mm256_sub_ps(_mm256_setzero_ps(), x)))); }
// All lengths below are multiples of 8.
inline void situ(const float* h, const float* g, float* o, size_t n) { const __m256 k = _mm256_set1_ps(100.0f); for (size_t i = 0; i < n; i += 8) { const __m256 x = _mm256_loadu_ps(g + i); _mm256_storeu_ps(o + i, _mm256_mul_ps(_mm256_mul_ps(k, tanh8(_mm256_mul_ps(x, _mm256_set1_ps(0.25f)))), _mm256_mul_ps(sigmoid8(x), tanh8(_mm256_mul_ps(_mm256_loadu_ps(h + i), _mm256_set1_ps(0.04f)))))); } }
inline void silu(float* x, size_t n) { for (size_t i = 0; i < n; i += 8) { const __m256 v = _mm256_loadu_ps(x + i); _mm256_storeu_ps(x + i, _mm256_mul_ps(v, sigmoid8(v))); } }
inline void sigmoid(float* x, size_t n) { for (size_t i = 0; i < n; i += 8) _mm256_storeu_ps(x + i, sigmoid8(_mm256_loadu_ps(x + i))); }
inline float dot(const float* a, const float* b, size_t n) { __m256 s = _mm256_setzero_ps(); for (size_t i = 0; i < n; i += 8) s = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s); alignas(32) float v[8]; _mm256_store_ps(v, s); return v[0] + v[1] + v[2] + v[3] + v[4] + v[5] + v[6] + v[7]; }
inline void scale_add(float* y, float a, const float* x, float b, size_t n) { const __m256 p = _mm256_set1_ps(a), q = _mm256_set1_ps(b); for (size_t i = 0; i < n; i += 8) _mm256_storeu_ps(y + i, _mm256_fmadd_ps(_mm256_loadu_ps(y + i), p, _mm256_mul_ps(_mm256_loadu_ps(x + i), q))); }
inline void add_times(float* y, const float* x, const float* f, size_t n) { for (size_t i = 0; i < n; i += 8) _mm256_storeu_ps(y + i, _mm256_fmadd_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(f + i), _mm256_loadu_ps(y + i))); }
inline void times(float* y, const float* x, size_t n) { for (size_t i = 0; i < n; i += 8) _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_loadu_ps(y + i), _mm256_loadu_ps(x + i))); }
// o = x / rms(x) * mul + add. add may be missing.
inline void unit(const float* x, const float* mul, const float* add, float* o, size_t n, float eps = 1e-6f) { const __m256 r = _mm256_set1_ps(1.0f / std::sqrt(dot(x, x, n) / float(n) + eps)); for (size_t i = 0; i < n; i += 8) { __m256 v = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x + i), r), _mm256_loadu_ps(mul + i)); if (add) v = _mm256_add_ps(v, _mm256_loadu_ps(add + i)); _mm256_storeu_ps(o + i, v); } }
inline void turn(float* x, const float* co, const float* si, int half) { for (int i = 0; i < half; i++) { const float a = x[i], b = x[half + i]; x[i] = a * co[i] - b * si[i]; x[half + i] = b * co[i] + a * si[i]; } }
// The softmax of a row, up to n; the rest up to `all` becomes 0.
inline void soft(float* x, size_t n, size_t all) { for (size_t i = n; i < all; i++) x[i] = -1e30f; __m256 m = _mm256_set1_ps(-1e30f); for (size_t i = 0; i < all; i += 8) m = _mm256_max_ps(m, _mm256_loadu_ps(x + i)); alignas(32) float v[8]; _mm256_store_ps(v, m); float top = v[0]; for (float f : v) top = std::max(top, f);
    const __m256 t = _mm256_set1_ps(top); __m256 s = _mm256_setzero_ps(); for (size_t i = 0; i < all; i += 8) { const __m256 e = exp8(_mm256_sub_ps(_mm256_loadu_ps(x + i), t)); _mm256_storeu_ps(x + i, e); s = _mm256_add_ps(s, e); } _mm256_store_ps(v, s); float sum = 0; for (float f : v) sum += f; const __m256 r = _mm256_set1_ps(1 / sum); for (size_t i = 0; i < all; i += 8) _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), r)); }
inline void rotate(float* x, size_t K) {
    for (size_t i = 0; i < K; i += 4) { const float a = x[i], b = x[i + 1], c = x[i + 2], d = x[i + 3], h = (a + b + c + d) * 0.5f; x[i] = h - d; x[i + 1] = h - c; x[i + 2] = h - b; x[i + 3] = h - a; }
    for (size_t s = 4; s < 256; s *= 4) for (size_t g = 0; g < K; g += 4 * s) { float *p = x + g, *q = p + s, *u = q + s, *v = u + s; for (size_t i = 0; i < s; i += 4) { const __m128 a = _mm_loadu_ps(p + i), b = _mm_loadu_ps(q + i), c = _mm_loadu_ps(u + i), d = _mm_loadu_ps(v + i), h = _mm_mul_ps(_mm_add_ps(_mm_add_ps(a, b), _mm_add_ps(c, d)), _mm_set1_ps(0.5f)); _mm_storeu_ps(p + i, _mm_sub_ps(h, d)); _mm_storeu_ps(q + i, _mm_sub_ps(h, c)); _mm_storeu_ps(u + i, _mm_sub_ps(h, b)); _mm_storeu_ps(v + i, _mm_sub_ps(h, a)); } }
}
inline float to_bytes(float* x, size_t K, uint8_t* o, bool turned = true) {  // rotates x where it is, unless told not to. K: a multiple of 32. Returns what one step is worth
    if (turned) rotate(x, K); const __m256 sign = _mm256_set1_ps(-0.0f); __m256 m = _mm256_setzero_ps(); for (size_t i = 0; i < K; i += 8) m = _mm256_max_ps(m, _mm256_andnot_ps(sign, _mm256_loadu_ps(x + i))); alignas(32) float v[8]; _mm256_store_ps(v, m); float top = 0; for (float f : v) top = std::max(top, f); if (!(top > 1e-30f)) top = 1e-30f;
    const __m256 r = _mm256_set1_ps(127.0f / top); const __m256i order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7), half = _mm256_set1_epi8(char(-128)); auto at = [&](size_t i) __attribute__((target("avx2,fma"))) { return _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + i), r)); };
    for (size_t i = 0; i < K; i += 32) { const __m256i b = _mm256_packs_epi16(_mm256_packs_epi32(at(i), at(i + 8)), _mm256_packs_epi32(at(i + 16), at(i + 24))); _mm256_storeu_si256(reinterpret_cast<__m256i*>(o + i), _mm256_xor_si256(_mm256_permutevar8x32_epi32(b, order), half)); }
    return top / 127.0f;
}
#pragma clang attribute pop

// ---- int8 matrices
struct Bytes { std::vector<int8_t> w; std::vector<float> scale; std::vector<int32_t> sum; size_t N = 0, K = 0; size_t size() const { return w.size(); } };
inline Bytes with_sums(Bytes b) {
    spread(b.N / 8, [&](size_t g) { int32_t s[8] = {}; const int8_t* w = &b.w[g * 8 * b.K]; for (size_t k = 0; k < b.K; k += 4) for (int r = 0; r < 8; r++) for (int j = 0; j < 4; j++) s[r] += w[k * 8 + r * 4 + j]; for (int r = 0; r < 8; r++) b.sum[g * 8 + r] = s[r] * 128; }); return b;
}
template <class File> Bytes load_bytes(const File& f, const std::string& name, size_t N, size_t K) {
    auto p = load_matrix(f, name, N, K); return with_sums({std::move(p.w), std::move(p.scale), std::vector<int32_t>(N), N, K});
}
// Floats [N][K] to int8 with a scale per row. turned: for inputs that are rotated.
inline Bytes round_bytes(std::vector<float> w, size_t N, size_t K, bool turned) {
    std::vector<int8_t> o(N * K); std::vector<float> s(N); spread(N, [&](size_t r) { float* x = &w[r * K]; if (turned) rotate(x, K); float top = 1e-30f; for (size_t k = 0; k < K; k++) top = std::max(top, std::fabs(x[k])); s[r] = top / 127; for (size_t k = 0; k < K; k++) o[r * K + k] = int8_t(std::lround(x[k] * (127 / top))); });
    auto p = pack(o.data(), s.data(), N, K, false); return with_sums({std::move(p.w), std::move(p.scale), std::vector<int32_t>(N), N, K});
}
// out[t][n] for S tokens; x: [S][K] bytes + 128, xs: their scales.
inline void product(Threads& th, const Bytes& m, const uint8_t* x, const float* xs, size_t S, float* out, bool add = false) {
    using Fn = void (*)(const int8_t*, size_t, const uint8_t*, const float*, const int32_t*, const float*, float*, size_t, bool);
    static const bool vnni = b4a::cpu::isa() == b4a::cpu::Isa::Vnni;
#define B4A_ROW(f, T) {f<T, 1>, f<T, 2>, f<T, 3>}
    static const Fn fast[4][3] = {B4A_ROW(bytes_vnni, 1), B4A_ROW(bytes_vnni, 2), B4A_ROW(bytes_vnni, 3), B4A_ROW(bytes_vnni, 4)}, plain[4][3] = {B4A_ROW(bytes_avx2, 1), B4A_ROW(bytes_avx2, 2), B4A_ROW(bytes_avx2, 3), B4A_ROW(bytes_avx2, 4)};
#undef B4A_ROW
    const size_t TOKENS = 192, ROWS = 768, a = (S + TOKENS - 1) / TOKENS, b = (m.N + ROWS - 1) / ROWS; const auto& f = vnni ? fast : plain;
    th.run(a * b, [&](size_t j) { const size_t t0 = j / b * TOKENS, t1 = std::min(S, t0 + TOKENS), r0 = j % b * ROWS, r1 = std::min(m.N, r0 + ROWS);
        for (size_t r = r0; r < r1; r += 24) { const size_t g = std::min<size_t>(3, (r1 - r) / 8); for (size_t t = t0; t < t1; t += 4) { const size_t n = std::min<size_t>(4, t1 - t); f[n - 1][g - 1](&m.w[r * m.K], m.K, x + t * m.K, &m.scale[r], &m.sum[r], xs + t, out + t * m.N + r, m.N, add); } } });
}

// ---- float matrices: panels of 16 rows, [n / 16][k][n % 16]
struct Floats { std::vector<float> w; size_t N = 0, K = 0; };
inline Floats pack_floats(const float* w, size_t N, size_t K) { if (N % 16) throw std::runtime_error("rows must come in sixteens"); Floats f{std::vector<float>(N * K), N, K}; spread(N / 16, [&](size_t p) { for (size_t k = 0; k < K; k++) for (size_t r = 0; r < 16; r++) f.w[(p * K + k) * 16 + r] = w[(p * 16 + r) * K + k]; }); return f; }
inline void multiply(size_t M, size_t K, const float* a, size_t lda, const float* b, size_t N, float* c, size_t ldc, bool add) {  // on this thread
    using Fn = void (*)(size_t, const float*, size_t, const float*, float*, size_t, bool); static const Fn f[6] = {floats<1>, floats<2>, floats<3>, floats<4>, floats<5>, floats<6>};
    for (size_t p = 0; p < N / 16; p++) for (size_t m = 0; m < M; m += 6) f[std::min<size_t>(6, M - m) - 1](K, a + m * lda, lda, b + p * K * 16, c + m * ldc + p * 16, ldc, add);
}
inline void multiply(Threads& th, const Floats& w, const float* x, size_t S, float* out, const float* bias = nullptr) { th.run((S + 23) / 24, [&](size_t j) { const size_t t = j * 24, n = std::min<size_t>(24, S - t); multiply(n, w.K, x + t * w.K, w.K, w.w.data(), w.N, out + t * w.N, w.N, false); if (bias) for (size_t i = 0; i < n; i++) for (size_t k = 0; k < w.N; k++) out[(t + i) * w.N + k] += bias[k]; }); }

// q: [S][heads][hd], already with the factor 1 / sqrt(hd); k, v: [S][few][hd], each of their heads serves heads / few queries' heads. causal: a token sees only those before it and itself.
inline void attention(Threads& th, const float* q, const float* k, const float* v, size_t S, size_t heads, size_t few, size_t hd, bool causal, float* out) {
    const size_t P = (S + 15) / 16 * 16; Block<float> kp(few * P * hd), vp(few * P * hd);
    th.run(few, [&](size_t h) { float *a = kp + h * P * hd, *b = vp + h * P * hd; for (size_t s = 0; s < P; s++) for (size_t i = 0; i < hd; i++) { a[(s / 16 * hd + i) * 16 + s % 16] = s < S ? k[(s * few + h) * hd + i] : 0.0f; b[(i / 16 * P + s) * 16 + i % 16] = s < S ? v[(s * few + h) * hd + i] : 0.0f; } });
    const size_t M = std::clamp<size_t>(200000 / P / 6 * 6, 6, 48), parts = (S + M - 1) / M;
    th.run(heads * parts, [&](size_t j) { static thread_local Block<float> s; if (s.n < M * P) s = Block<float>(M * P); const size_t h = j / parts, t = j % parts * M, n = std::min(M, S - t), f = h * few / heads;
        multiply(n, hd, q + (t * heads + h) * hd, heads * hd, kp + f * P * hd, P, s, P, false); for (size_t i = 0; i < n; i++) soft(s + i * P, causal ? t + i + 1 : S, P); multiply(n, P, s, P, vp + f * P * hd, hd, out + (t * heads + h) * hd, heads * hd, false); });
}
} // namespace b4a::moss::cpu
