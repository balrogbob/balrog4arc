// Attention over an int8 cache, compiled twice by cpu_attend.hpp: with VNNI and without.
B4A_CPU_FN float sum8(__m256 v) { __m128 h = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1)); h = _mm_add_ps(h, _mm_movehl_ps(h, h)); return _mm_cvtss_f32(_mm_add_ss(h, _mm_shuffle_ps(h, h, 1))); }
B4A_CPU_FN __m256 exp8(__m256 x) {  // for x from -87 to 0
    x = _mm256_max_ps(x, _mm256_set1_ps(-87.0f)); const __m256 k = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC), r = _mm256_fnmadd_ps(k, _mm256_set1_ps(0.693147181f), x);
    __m256 e = _mm256_set1_ps(1.0f / 720); for (const float c : {1.0f / 120, 1.0f / 24, 1.0f / 6, 0.5f, 1.0f, 1.0f}) e = _mm256_fmadd_ps(e, r, _mm256_set1_ps(c));
    return _mm256_mul_ps(e, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(k), _mm256_set1_epi32(127)), 23)));
}
// y = x * w / root mean square of x. w may be null.
B4A_CPU_FN void rms_norm(const float* x, const float* w, float eps, int n, float* y) {
    __m256 s = _mm256_setzero_ps(); for (int i = 0; i < n; i += 8) { const __m256 v = _mm256_loadu_ps(x + i); s = _mm256_fmadd_ps(v, v, s); }
    const __m256 f = _mm256_set1_ps(1.0f / std::sqrt(sum8(s) / float(n) + eps)); for (int i = 0; i < n; i += 8) { __m256 v = _mm256_mul_ps(f, _mm256_loadu_ps(x + i)); if (w) v = _mm256_mul_ps(v, _mm256_loadu_ps(w + i)); _mm256_storeu_ps(y + i, v); }
}
// Turns the pairs (x[i], x[n / 2 + i]). t: n / 2 cosines, then as many sines.
B4A_CPU_FN void turn(float* x, const float* t, int n) {
    for (int i = 0, h = n / 2; i < h; i += 8) { const __m256 a = _mm256_loadu_ps(x + i), b = _mm256_loadu_ps(x + h + i), c = _mm256_loadu_ps(t + i), s = _mm256_loadu_ps(t + h + i); _mm256_storeu_ps(x + i, _mm256_fmsub_ps(a, c, _mm256_mul_ps(b, s))); _mm256_storeu_ps(x + h + i, _mm256_fmadd_ps(a, s, _mm256_mul_ps(b, c))); }
}
// One head of one token: o = sum over n cached rows of softmax(q * k * scale) * v. A row has D int8 values, and a scale for every 32 of them.
template <int D> B4A_CPU_FN void attend(const int8_t* q, const float* qs, const int8_t* k, const float* ks, const int8_t* v, const float* vs, int n, float scale, float* score, float* o) {
    constexpr int P = D / 32; __m256i a[P], s[P]; for (int p = 0; p < P; p++) { s[p] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + 32 * p)); a[p] = _mm256_abs_epi8(s[p]); }
    float top = -1e30f; for (int r = 0; r < n; r++) { __m256 sum = _mm256_setzero_ps(); for (int p = 0; p < P; p++) { const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(k + size_t(r) * D + 32 * p)); sum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot4(_mm256_setzero_si256(), a[p], _mm256_sign_epi8(x, s[p]))), _mm256_set1_ps(qs[p] * ks[size_t(r) * P + p]), sum); }
        score[r] = sum8(sum) * scale; top = std::max(top, score[r]); }
    for (int r = n; r % 8; r++) score[r] = -1e30f;  // there is room for them
    __m256 all = _mm256_setzero_ps(); const __m256 t = _mm256_set1_ps(top); for (int r = 0; r < n; r += 8) { const __m256 e = exp8(_mm256_sub_ps(_mm256_loadu_ps(score + r), t)); _mm256_storeu_ps(score + r, e); all = _mm256_add_ps(all, e); }
    const float f = 1.0f / sum8(all); __m256 y[D / 8]; for (auto& x : y) x = _mm256_setzero_ps();
    for (int r = 0; r < n; r++) if (const float w = score[r] * f; w > 1e-7f) for (int p = 0; p < P; p++) { const __m256 g = _mm256_set1_ps(w * vs[size_t(r) * P + p]); const int8_t* x = v + size_t(r) * D + 32 * p; for (int i = 0; i < 4; i++) y[4 * p + i] = _mm256_fmadd_ps(g, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(x + 8 * i)))), y[4 * p + i]); }
    for (int i = 0; i < D / 8; i++) _mm256_storeu_ps(o + 8 * i, y[i]);
}
// Where the largest of n values is. n: a multiple of 8.
B4A_CPU_FN int largest(const float* x, int n) { __m256 m = _mm256_loadu_ps(x); for (int i = 8; i < n; i += 8) m = _mm256_max_ps(m, _mm256_loadu_ps(x + i)); float v[8]; _mm256_storeu_ps(v, m); const float t = *std::max_element(v, v + 8); for (int i = 0; i < n; i++) if (x[i] == t) return i; return 0; }
