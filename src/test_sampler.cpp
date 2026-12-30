// The sampler against a plain one that sorts every candidate: the same picks, and how long each takes. Needs no card. build: icpx -O2 -std=c++20 src/test_sampler.cpp
#include "sampler.hpp"
#include <chrono>
#include <cstdio>
struct Job { double temp = 1, top_p = 1, min_p = 0, presence = 0, frequency = 0; int top_k = 0; uint64_t seed = 1; };
static int plain(const Job& j, std::mt19937_64& rng, const float* l, int n) {
    std::vector<int> id; std::vector<double> p; const float best = *std::max_element(l, l + n), low = best - float(25 * j.temp); for (int i = 0; i < n; i++) if (l[i] >= low) id.push_back(i);
    const int k = std::min(int(id.size()), j.top_k > 0 ? j.top_k : INT32_MAX); std::partial_sort(id.begin(), id.begin() + k, id.end(), [&](int a, int b) { return l[a] != l[b] ? l[a] > l[b] : a < b; });
    p.resize(k); double s = 0; for (int i = 0; i < k; i++) s += p[i] = std::exp(double(l[id[i]] - l[id[0]]) / j.temp); double c = 0; int m = 0; while (m < k && (m == 0 || (c < j.top_p * s && p[m] >= j.min_p * p[0]))) c += p[m++];
    double r = std::uniform_real_distribution<double>(0, c)(rng); for (int i = 0; i < m; i++) if ((r -= p[i]) <= 0) return id[i]; return id[0];
}
int main() {
    const int N = 262144; using clock = std::chrono::steady_clock; std::mt19937_64 g(7); std::vector<float> l(N), own; int bad = 0, all = 0;
    for (double temp : {0.3, 1.0, 2.0}) for (int top_k : {0, 1, 20, 5000}) for (double top_p : {1.0, 0.95, 0.5}) for (double min_p : {0.0, 0.005, 0.2}) for (float spread : {1.0f, 4.0f}) {
        Job j{temp, top_p, min_p}; j.top_k = top_k; Sampler<Job> a(j); std::mt19937_64 b(j.seed); double ta = 0, tb = 0; int wrong = 0; const int R = 3;
        for (int r = 0; r < R; r++) { std::normal_distribution<float> d(0, spread); for (auto& x : l) x = std::round(d(g) * 64) / 64; for (int i = 0; i < 6; i++) l[g() % N] = spread * 4 + float(i); // rounded: with ties
            auto t0 = clock::now(); const int x = a.pick(l.data(), N, own); auto t1 = clock::now(); const int y = plain(j, b, l.data(), N); auto t2 = clock::now(); wrong += x != y; ta += std::chrono::duration<double>(t1 - t0).count(); tb += std::chrono::duration<double>(t2 - t1).count(); }
        all += R; bad += wrong; if (wrong || (temp == 1 && top_p != 0.5 && min_p < 0.1 && top_k < 21 && top_k != 1)) printf("temp %.1f top_k %4d top_p %.2f min_p %.3f spread %.0f: %5.2f ms, plain %6.2f ms%s\n", temp, top_k, top_p, min_p, spread, ta / R * 1e3, tb / R * 1e3, wrong ? "  DIFFERENT" : ""); }
    printf("%d picks, %d different\n", all, bad); return bad != 0;
}
