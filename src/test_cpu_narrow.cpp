// Checks the CPU kernels for experts of 2048 x 512 in the card's layout (lane_rows and LaneExperts) against plain arithmetic, and times them. Needs no GPU.
#include "cpu_experts.hpp"
#include <cstdio>
#include <random>
using namespace b4a;
static double secs() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static std::mt19937 rng(5); static constexpr int K = 2048, FF = 512;
struct Input { std::vector<float> x; std::vector<int8_t> q; std::vector<float> d, s, ld; std::vector<uint32_t> lq, ls; cpu::Lanes at() const { return {reinterpret_cast<const uint8_t*>(lq.data()), ld.data(), ls.data()}; } };
template <int N> static Input input() { Input a; std::normal_distribution<float> nd; a.x.resize(N); for (int i = 0; i < N; i++) a.x[i] = nd(rng) * float(1 + i / 32 % 5); a.q.resize(N); a.d.resize(N / 32); a.s = a.ld = a.d; a.lq.resize(N / 4); a.ls.resize(N / 32); cpu::to_int8(a.x.data(), N, 32, a.q.data(), a.d.data(), a.s.data()); cpu::LaneExperts::to_lanes<N>(a.q.data(), a.d.data(), a.lq.data(), a.ld.data(), a.ls.data()); return a; }
// Random bytes as a matrix in the file's layout, with small scales.
template <DFmt F> static std::vector<uint8_t> matrix(int rows, int k) { std::vector<uint8_t> v(rows * src_row_bytes<F>(k)); for (auto& b : v) b = uint8_t(rng()); auto scale = [&](uint8_t* p) { const uint16_t h = uint16_t(0x1000 + rng() % 0x0800); std::memcpy(p, &h, 2); };
    for (size_t i = 0; i < v.size(); i += DTr<F>::src) { if (F == DFmt::Q6_K) scale(&v[i + 208]); else { scale(&v[i]); if (F != DFmt::IQ4_XS) scale(&v[i + 2]); } } return v; }
template <DFmt F> static void plain(const uint8_t* file, int rows, int k, const Input& x, double* y) { std::vector<int> w(k); std::vector<double> sc(k / 16), mn(k / 16); for (int r = 0; r < rows; r++) { decode_row<F>(file + r * src_row_bytes<F>(k), k, w.data(), sc.data(), mn.data()); double z = 0; for (int i = 0; i < k; i++) z += (sc[i / 16] * w[i] - mn[i / 16]) * x.q[i] * x.d[i / 32]; y[r] = z; } }
static int bad = 0;
template <DFmt F, int COLS> static void rows(uint32_t type) {
    constexpr int N = COLS == K ? FF : K; const auto file = matrix<F>(N, COLS); std::vector<uint8_t> card(packed_bytes<F>(N, COLS)); pack_matrix<F>(file.data(), card.data(), 0, N, COLS); std::vector<Input> in; for (int t = 0; t < 3; t++) in.push_back(input<COLS>());
    std::vector<double> want(3 * N); double top = 0; for (int t = 0; t < 3; t++) plain<F>(file.data(), N, COLS, in[t], &want[t * N]); for (double v : want) top = std::max(top, std::fabs(v));
    for (cpu::Isa on : {cpu::Isa::Avx2, cpu::Isa::Vnni}) if (on <= cpu::isa()) for (int T = 1; T <= 3; T++) { cpu::Lanes x[3]; std::vector<float> y(T * N); float* to[3]; for (int t = 0; t < T; t++) { x[t] = in[t].at(); to[t] = &y[t * N]; } bool ok = cpu::lane_rows<COLS>(type, card.data(), 0, N, x, T, to, on); double e = 0; for (int i = 0; i < T * N; i++) e = std::max(e, std::fabs(y[i] - want[i])); ok = ok && e / top < 1e-5; bad += !ok;
        const double t0 = secs(); int n = 0; while (secs() - t0 < 0.05) cpu::lane_rows<COLS>(type, card.data(), 0, N, x, T, to, on), n++; printf("%-6s %d columns, %s, %d inputs: %s (error %.1e), %.0f us, %.1f GB/s\n", DTr<F>::name, COLS, on == cpu::Isa::Vnni ? "VNNI" : "AVX2", T, ok ? "ok" : "WRONG", e / top, (secs() - t0) / n * 1e6, card.size() * double(n) / (secs() - t0) * 1e-9); }
}
template <DFmt G, DFmt D> static void whole(uint32_t gu, uint32_t dn, int threads, int count) {
    constexpr int T = 3; const size_t g = packed_bytes<G>(FF, K), db = packed_bytes<D>(K, FF), blob = 2 * g + db; const int made = std::min(count, 4); std::vector<std::vector<uint8_t>> fg, fu, fd; std::vector<uint8_t> card(size_t(count) * blob);
    for (int e = 0; e < made; e++) { fg.push_back(matrix<G>(FF, K)); fu.push_back(matrix<G>(FF, K)); fd.push_back(matrix<D>(K, FF)); uint8_t* p = &card[e * blob]; pack_matrix<G>(fg[e].data(), p, 0, FF, K); pack_matrix<G>(fu[e].data(), p + g, 0, FF, K); pack_matrix<D>(fd[e].data(), p + 2 * g, 0, K, FF); }
    for (int e = made; e < count; e++) std::memcpy(&card[e * blob], &card[(e % made) * blob], blob);
    std::vector<Input> in; for (int t = 0; t < T; t++) in.push_back(input<K>()); cpu::Lanes x[T]; for (int t = 0; t < T; t++) x[t] = in[t].at(); std::vector<cpu::Expert> ex; std::vector<cpu::Use> uses; for (int e = 0; e < count; e++) { const uint8_t* p = &card[e * blob]; ex.push_back({p, p + g, p + 2 * g, 0, 0, gu, dn}); uses.push_back({e, e % T, 0.2f + 0.1f * float(e % 4)}); if (e % 4 == 0) uses.push_back({e, (e + 1) % T, 0.15f}); }
    cpu::Pool pool(threads); cpu::use_fast_cores(); pool.awake(true); cpu::LaneExperts run; std::vector<float> y(T * K, 0.0f); bool ok = run.run(pool, ex, uses, x, T, y.data()); double e = 0, top = 0;
    if (count <= 4) { std::vector<double> want(T * K, 0.0), a(FF), b(FF), o(K); for (auto& v : uses) { plain<G>(fg[v.expert].data(), FF, K, in[v.token], a.data()); plain<G>(fu[v.expert].data(), FF, K, in[v.token], b.data()); Input h; h.x.resize(FF); h.q.resize(FF); h.d.resize(FF / 32); h.s = h.d; for (int i = 0; i < FF; i++) h.x[i] = float(a[i] / (1 + std::exp(-a[i])) * b[i]); cpu::to_int8(h.x.data(), FF, 32, h.q.data(), h.d.data(), h.s.data()); plain<D>(fd[v.expert].data(), K, FF, h, o.data()); for (int i = 0; i < K; i++) want[v.token * K + i] += v.share * o[i]; }
        for (size_t i = 0; i < y.size(); i++) { top = std::max(top, std::fabs(want[i])); e = std::max(e, std::fabs(y[i] - want[i])); } ok = ok && e / top < 2e-2; }  // a value next to a rounding border may become its neighbour
    bad += !ok; const double t0 = secs(); int n = 0; while (secs() - t0 < 0.4) { std::fill(y.begin(), y.end(), 0.0f); run.run(pool, ex, uses, x, T, y.data()); n++; } const double each = (secs() - t0) / n / count; pool.awake(false);
    printf("whole experts, %s and %s, %d of them, %d threads: %s (error %.1e), %.0f us each, %.1f GB/s\n", DTr<G>::name, DTr<D>::name, count, pool.size(), ok ? "ok" : "WRONG", top ? e / top : 0.0, each * 1e6, blob / each * 1e-9);
}
int main(int argc, char** argv) { setvbuf(stdout, nullptr, _IONBF, 0); const int threads = argc > 1 ? std::atoi(argv[1]) : 6; if (cpu::isa() == cpu::Isa::None) { printf("this CPU has no AVX2: nothing to test\n"); return 0; }
    rows<DFmt::Q4_K, K>(12); rows<DFmt::Q5_K, K>(13); rows<DFmt::Q6_K, K>(14); rows<DFmt::IQ4_XS, K>(23); rows<DFmt::Q4_K, FF>(12); rows<DFmt::Q5_K, FF>(13); rows<DFmt::Q6_K, FF>(14); rows<DFmt::IQ4_XS, FF>(23);
    for (int n : {1, 2, 4, 200}) { whole<DFmt::Q6_K, DFmt::Q6_K>(14, 14, threads, n); whole<DFmt::Q5_K, DFmt::Q5_K>(13, 13, threads, n); whole<DFmt::IQ4_XS, DFmt::IQ4_XS>(23, 23, threads, n); }
    printf(bad ? "%d WRONG\n" : "all ok\n", bad); return bad; }
