// MOSS-Image's kernels against plain arithmetic on the CPU, with real weights, then their speed at 1024 x 1024.
// Usage: bench_moss model.safetensors [check | speed]
#include <chrono>
#include <cstdio>
#include <functional>
#include <random>
#include "kernels_moss.hpp"
#include "moss_weights.hpp"
using namespace b4a; using namespace b4a::moss;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static int fails = 0;
static void check(const char* what, double err, double limit) { const bool ok = err <= limit; printf("  %-58s %.2e (limit %.0e) %s\n", what, err, limit, ok ? "ok" : "WRONG"); fflush(stdout); fails += !ok; }
// The largest difference, divided by the reference's root mean square.
static double apart(const std::vector<float>& a, const std::vector<double>& b) { double m = 0, s = 0; for (size_t i = 0; i < b.size(); i++) { const double d = std::fabs(a[i] - b[i]); if (!(d <= m)) m = d; s += b[i] * b[i]; } return m / std::sqrt(s / b.size() + 1e-300); }
struct Rig {
    sycl::queue q = open_unit(); std::vector<void*> all;
    template <class T> T* dev(size_t n) { T* p = sycl::aligned_alloc_device<T>(256, n, q); if (!p) throw std::runtime_error("out of video memory"); all.push_back(p); return p; }
    template <class T> T* put(const std::vector<T>& v) { T* p = dev<T>(v.size()); q.memcpy(p, v.data(), v.size() * sizeof(T)).wait_and_throw(); return p; }
    template <class T> std::vector<T> get(const T* p, size_t n) { std::vector<T> v(n); q.memcpy(v.data(), p, n * sizeof(T)).wait_and_throw(); return v; }
    std::vector<float> floats(const half* p, size_t n) { auto h = get(p, n); std::vector<float> v(n); for (size_t i = 0; i < n; i++) v[i] = h[i]; return v; }
    ~Rig() { for (auto* p : all) sycl::free(p, q); }
};
static std::vector<float> noise(size_t n, float s, int seed) { std::mt19937 r(seed); std::normal_distribution<float> d(0, s); std::vector<float> v(n); for (auto& x : v) x = d(r); return v; }
static void turn(double* v, int n) { for (int s = 1; s < 256; s *= 4) for (int g = 0; g < n; g += 256) for (int i = 0; i < 256; i++) if (!(i / s % 4)) { double *p = v + g + i, a = p[0], b = p[s], c = p[2 * s], d = p[3 * s], t = (a + b + c + d) / 2; p[0] = t - d; p[s] = t - c; p[2 * s] = t - b; p[3 * s] = t - a; } }

struct Layer { int8_t *qkv, *o, *up, *down; float *sqkv, *so, *sup, *sdown; std::vector<float> n1, n2, qn, kn; double bound; };
static Layer load(Rig& R, const SafeTensors& f, int i) {
    const std::string p = "layers." + std::to_string(i) + "."; Layer l; auto mat = [&](const char* n, size_t N, size_t K, bool pairs, int8_t*& w, float*& s) { auto m = load_matrix(f, p + "proj." + n, N, K, pairs); w = R.put(m.w); s = R.put(m.scale); };
    mat("qkv", 3 * DIM, DIM, false, l.qkv, l.sqkv); mat("o", DIM, DIM, false, l.o, l.so); mat("ffn_up_gate", 2 * FF, DIM, true, l.up, l.sup); mat("ffn_down", DIM, FF, false, l.down, l.sdown);
    l.n1 = f.floats(p + "norm1.weight"); l.n2 = f.floats(p + "norm2.weight"); l.qn = f.floats(p + "q_norm.weight"); l.kn = f.floats(p + "k_norm.weight");
    float a = 0, b = 0; for (float x : l.qn) a = std::max(a, std::fabs(x)); for (float x : l.kn) b = std::max(b, std::fabs(x)); l.bound = double(a) * b * std::sqrt(128.0); for (auto& x : l.qn) x *= 0.08838834764831845f; return l;
}
static std::vector<float> rope(int hh, int ww, int text, int PS) {
    std::vector<float> r(size_t(PS) * 128, 0.0f); for (int t = 0; t < PS; t++) { double c[4] = {0, 0, 0, 0}; if (t < hh * ww) { c[1] = text; c[2] = t / ww - (hh - 1) / 2.0; c[3] = t % ww - (ww - 1) / 2.0; } else c[1] = t - hh * ww;
        for (int a = 0; a < 4; a++) for (int b = 0; b < 16; b++) { const double x = c[a] * std::pow(10000.0, -b / 16.0); r[t * 128 + a * 16 + b] = float(std::cos(x)); r[t * 128 + 64 + a * 16 + b] = float(std::sin(x)); } }
    return r;
}

template <int K, bool NORM, class In> static void check_quant(Rig& R, const char* name, const std::vector<float>& x, const std::vector<float>& mul, const std::vector<float>& add, int PS) {
    std::vector<In> xi(x.begin(), x.end()); In* xd = R.put(xi); float *m = NORM ? R.put(mul) : nullptr, *a = NORM ? R.put(add) : nullptr; auto* z = R.dev<int8_t>(size_t(PS) * K); auto* s = R.dev<float>(PS);
    quantize<K, NORM, In>(R.q, xd, m, a, PS, z, s); R.q.wait_and_throw(); auto zz = R.get(z, size_t(PS) * K); auto ss = R.get(s, PS); double es = 0; size_t off = 0, far = 0;
    for (int t = 0; t < PS; t++) { std::vector<double> v(K); double sum = 0, mx = 0; for (int k = 0; k < K; k++) { v[k] = double(float(xi[size_t(t) * K + k])); sum += v[k] * v[k]; } if (NORM) { const double r = 1 / std::sqrt(sum / K + 1e-6); for (int k = 0; k < K; k++) v[k] = v[k] * r * mul[k] + add[k]; }
        turn(v.data(), K); for (double y : v) mx = std::max(mx, std::fabs(y)); es = std::max(es, std::fabs(ss[t] - mx / 127) / (mx / 127));
        for (int k = 0; k < K; k++) { const int got = zz[size_t(t / 8) * K * 8 + k / 32 * 256 + t % 8 * 32 + k % 32]; const double want = v[k] * 127 / mx, d = std::fabs(got - want); off += d > 0.501; far += d > 0.6; } }
    char b[99]; snprintf(b, sizeof b, "%s: scales", name); check(b, es, 1e-5); snprintf(b, sizeof b, "%s: bytes rounded the wrong way, share", name); check(b, double(off) / (double(PS) * K), 1e-4); snprintf(b, sizeof b, "%s: bytes that are wrong", name); check(b, double(far), 0);
}
// Against the bytes of the file, in the file's own order: this also checks the packing.
template <int K, Tail F> static void check_matrix(Rig& R, const SafeTensors& f, const char* name, int N, int8_t* w, float* sc, int PS) {
    const std::string at = std::string("layers.0.proj.") + name; auto raw = f.bytes(at + ".weight"); auto rs = f.floats(at + ".weight_scale"); auto x = noise(size_t(PS) * K, 1.3f, N + K); auto* xd = R.put(x); auto* z = R.dev<int8_t>(size_t(PS) * K); auto* s = R.dev<float>(PS);
    quantize<K, false, float>(R.q, xd, nullptr, nullptr, PS, z, s); R.q.wait_and_throw(); auto zz = R.get(z, size_t(PS) * K); auto ss = R.get(s, PS); std::vector<double> y(size_t(PS) * N);
    spread(PS, [&](size_t t) { std::vector<int> v(K); for (int k = 0; k < K; k++) v[k] = zz[t / 8 * K * 8 + k / 32 * 256 + t % 8 * 32 + k % 32]; for (int n = 0; n < N; n++) { int64_t a = 0; const int8_t* r = &raw[size_t(n) * K]; for (int k = 0; k < K; k++) a += v[k] * r[k]; y[t * N + n] = double(a) * ss[t] * rs[n]; } });
    char b[99]; snprintf(b, sizeof b, "%s, %d x %d, %d tokens", name, N, K, PS);
    if constexpr (F == Tail::Store) { auto* o = R.dev<half>(size_t(PS) * N); matrix<K, F>(R.q, w, sc, N, z, s, PS, o); R.q.wait_and_throw(); check(b, apart(R.floats(o, size_t(PS) * N), y), 5e-3); }
    else if constexpr (F == Tail::Add) { auto old = noise(size_t(PS) * N, 1, 5), g = noise(N, 0.5f, 6); auto *o = R.put(old), *gd = R.put(g); matrix<K, F>(R.q, w, sc, N, z, s, PS, o, gd); R.q.wait_and_throw(); for (size_t i = 0; i < y.size(); i++) y[i] = old[i] + y[i] * g[i % N]; check(b, apart(R.get(o, size_t(PS) * N), y), 1e-4); }
    else { auto* o = R.dev<half>(size_t(PS) * N / 2); matrix<K, F>(R.q, w, sc, N, z, s, PS, o); R.q.wait_and_throw(); std::vector<double> u(size_t(PS) * N / 2); for (int t = 0; t < PS; t++) for (int n = 0; n < N / 2; n++) { const double h = y[size_t(t) * N + n], g = y[size_t(t) * N + N / 2 + n]; u[size_t(t) * (N / 2) + n] = 4 * std::tanh(g / 4) / (1 + std::exp(-g)) * 25 * std::tanh(h / 25); }
        check(b, apart(R.floats(o, u.size()), u), 5e-3); }
}
template <bool BOUND> static void check_attention(Rig& R, const char* name, const Layer& l, int n, int PS) {
    auto x = noise(size_t(PS) * 3 * DIM, 2, 9); for (int t = 1; t < PS; t++) for (int k = 0; k < 2 * DIM; k++) x[size_t(t) * 3 * DIM + k] = 0.6f * x[size_t(t) * 3 * DIM + k] + 0.8f * x[size_t(t - 1) * 3 * DIM + (k + DIM) % (2 * DIM)];  // keys resemble the queries before them, so that some scores are large
    std::vector<half> xh(x.begin(), x.end()); auto r = rope(8, 8, PS - 64, PS); auto *xd = R.put(xh); auto *qw = R.put(l.qn), *kw = R.put(l.kn), *rd = R.put(r); const size_t m = size_t(PS) * DIM; auto *qs = R.dev<half>(m), *ks = R.dev<half>(m), *out = R.dev<half>(m); auto* vs = R.dev<bf16>(m);
    heads(R.q, xd, qw, kw, rd, PS, qs, ks, vs); attention<BOUND && XMX>(R.q, qs, ks, vs, n, PS, out, XMX ? nullptr : R.dev<half>(attention_room(PS))); R.q.wait_and_throw(); auto got = R.floats(out, size_t(n) * DIM); std::vector<double> want(size_t(n) * DIM); double worst = 0; std::mutex mu;
    spread(HEADS, [&](size_t h) { std::vector<double> Q(size_t(PS) * HD), K(size_t(PS) * HD), e(PS); double top = 0;
        for (int w = 0; w < 2; w++) for (int t = 0; t < PS; t++) { double* d = (w ? K : Q).data() + size_t(t) * HD; double s = 0; for (int c = 0; c < HD; c++) { d[c] = double(float(xh[size_t(t) * 3 * DIM + w * DIM + h * HD + c])); s += d[c] * d[c]; } s = 1 / std::sqrt(s / HD + 1e-6); for (int c = 0; c < HD; c++) d[c] *= s * (w ? l.kn : l.qn)[c];
            for (int c = 0; c < 64; c++) { const double a = d[c], b = d[c + 64], co = r[size_t(t) * 128 + c], si = r[size_t(t) * 128 + 64 + c]; d[c] = a * co - b * si; d[c + 64] = b * co + a * si; } }
        for (int t = 0; t < n; t++) { double mx = -1e300, sum = 0; for (int k = 0; k < n; k++) { double s = 0; for (int c = 0; c < HD; c++) s += Q[size_t(t) * HD + c] * K[size_t(k) * HD + c]; e[k] = s; mx = std::max(mx, s); top = std::max(top, std::fabs(s)); } double* o = &want[size_t(t) * DIM + h * HD];
            for (int k = 0; k < n; k++) { e[k] = std::exp(e[k] - mx); sum += e[k]; } for (int k = 0; k < n; k++) for (int c = 0; c < HD; c++) o[c] += e[k] / sum * double(float(xh[size_t(k) * 3 * DIM + 2 * DIM + h * HD + c])); }
        std::lock_guard<std::mutex> g(mu); worst = std::max(worst, top); });
    double d = 0, s = 0; for (size_t i = 0; i < want.size(); i++) { const double e = got[i] - want[i]; d += e * e; s += want[i] * want[i]; } char b[99]; snprintf(b, sizeof b, "attention %s, %d of %d tokens, scores to %.0f: rms", name, n, PS, worst); check(b, std::sqrt(d / s), 1e-2); check("   largest difference", apart(got, want), 0.15);
}

int main(int argc, char** argv) try {
    if (argc < 2) { puts("bench_moss model.safetensors [check | speed]"); return 2; }
    const std::string mode = argc > 2 ? argv[2] : "all"; SafeTensors f(argv[1]); Rig R; auto d = R.q.get_device(); printf("%s\n", d.get_info<sycl::info::device::name>().c_str()); fflush(stdout);
    if (d.get_info<sycl::info::device::max_work_group_size>() < 64 || d.get_info<sycl::info::device::local_mem_size>() < 65536) throw std::runtime_error("this GPU allows too little local memory");
    std::thread([] { std::this_thread::sleep_for(std::chrono::seconds(100)); fputs("stopped: longer than 100 s\n", stderr); std::_Exit(3); }).detach();
    Layer l = load(R, f, 0); printf("layer 0 loaded, scores bounded by %.0f\n", l.bound); fflush(stdout);
    if (mode != "speed") {
        const int PS = 128; std::vector<float> mul = l.n1, add = noise(DIM, 0.3f, 3); auto sc = noise(DIM, 0.4f, 4); for (int k = 0; k < DIM; k++) mul[k] *= 1 + sc[k];
        check_quant<DIM, true, float>(R, "normalize, rotate, round", noise(size_t(PS) * DIM, 3, 1), mul, add, PS); check_quant<FF, false, half>(R, "rotate, round, 8192 wide", noise(size_t(PS) * FF, 2, 2), {}, {}, PS);
        check_matrix<DIM, Tail::Store>(R, f, "qkv", 3 * DIM, l.qkv, l.sqkv, 384); check_matrix<DIM, Tail::Add>(R, f, "o", DIM, l.o, l.so, PS); check_matrix<DIM, Tail::Situ>(R, f, "ffn_up_gate", 2 * FF, l.up, l.sup, PS); check_matrix<FF, Tail::Add>(R, f, "ffn_down", DIM, l.down, l.sdown, PS);
        check_attention<true>(R, "bounded", l, 100, 128); check_attention<true>(R, "bounded", l, 300, 384); Layer last = load(R, f, 41); check_attention<false>(R, "unbounded", l, 300, 384); check_attention<false>(R, "unbounded, layer 41", last, 300, 384);
        printf("%s\n", fails ? "SOME CHECKS FAILED" : "all checks passed"); fflush(stdout);
    }
    if (mode != "check") {
        const int n = 4096 + 120, PS = 4224; const size_t S = PS; auto x = R.put(noise(S * DIM, 1, 1)); auto *mul = R.put(l.n1), *add = R.put(std::vector<float>(DIM, 0.1f)), *gate = R.put(std::vector<float>(DIM, 1e-3f)), *qw = R.put(l.qn), *kw = R.put(l.kn), *rd = R.put(rope(64, 64, 120, PS));
        auto* z = R.dev<int8_t>(S * FF); auto* s = R.dev<float>(S); auto *y = R.dev<half>(S * 3 * DIM), *qs = R.dev<half>(S * DIM), *ks = R.dev<half>(S * DIM), *a = R.dev<half>(S * DIM); auto* vs = R.dev<bf16>(S * DIM); double sum = 0; half* room = XMX ? nullptr : R.dev<half>(attention_room(PS));
        auto time = [&](const char* what, double tmac, const std::function<void()>& run) { run(); R.q.wait_and_throw(); double best = 1e9; for (int i = 0; i < 5; i++) { const double t = now(); run(); R.q.wait_and_throw(); best = std::min(best, now() - t); } printf("  %-32s %8.3f ms", what, best * 1e3); if (tmac > 0) printf("  %6.1f T multiplications/s", tmac * 1e-12 / best); puts(""); fflush(stdout); sum += best; };
        const double T = double(S); printf("one block, %d tokens:\n", PS);
        time("normalize, round (attention)", 0, [&] { quantize<DIM, true, float>(R.q, x, mul, add, PS, z, s); }); time("qkv", T * DIM * 3 * DIM, [&] { matrix<DIM, Tail::Store>(R.q, l.qkv, l.sqkv, 3 * DIM, z, s, PS, y); });
        time("heads", 0, [&] { heads(R.q, y, qw, kw, rd, PS, qs, ks, vs); }); time("attention", 2 * T * T * DIM, [&] { attention<XMX>(R.q, qs, ks, vs, n, PS, a, room); });
        time("round", 0, [&] { quantize<DIM, false, half>(R.q, a, nullptr, nullptr, PS, z, s); }); time("o", T * DIM * DIM, [&] { matrix<DIM, Tail::Add>(R.q, l.o, l.so, DIM, z, s, PS, x, gate); });
        time("normalize, round (feed-forward)", 0, [&] { quantize<DIM, true, float>(R.q, x, mul, add, PS, z, s); }); time("up and gate", T * DIM * 2 * FF, [&] { matrix<DIM, Tail::Situ>(R.q, l.up, l.sup, 2 * FF, z, s, PS, y); });
        time("round, 8192 wide", 0, [&] { quantize<FF, false, half>(R.q, y, nullptr, nullptr, PS, z, s); }); time("down", T * DIM * FF, [&] { matrix<FF, Tail::Add>(R.q, l.down, l.sdown, DIM, z, s, PS, x, gate); });
        printf("  one block %.2f ms, 42 blocks %.2f s\n", sum * 1e3, sum * 42);
        const double b0 = sum; sum = 0; time("attention, unbounded", 2 * T * T * DIM, [&] { attention<false>(R.q, qs, ks, vs, n, PS, a, room); }); (void)b0;
    }
    return fails ? 1 : 0;
} catch (const std::exception& e) { fprintf(stderr, "error: %s\n", e.what()); return 1; }
