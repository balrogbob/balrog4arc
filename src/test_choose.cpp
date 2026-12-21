// Checks the choice of the TOP best positions (kernels_nemo.hpp) against a sort, for several lengths and score patterns.
#include "kernels_nemo.hpp"
#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>
int main() {
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}}; using namespace b4a; constexpr int TOP = nemo::TOP; int bad = 0; std::mt19937 rnd(1);
    for (int n : {1, 4, 64}) for (int have : {100, 2040, 2100, 3808, 9000, 65000}) for (int kind = 0; kind < 3; kind++) {
        const int stride = (have + n + 127) / 128 * 128; std::vector<float> s(size_t(n) * stride); std::normal_distribution<float> d(1, 1); for (auto& x : s) x = kind == 0 ? d(rnd) : kind == 1 ? float(int(rnd() % 5)) : d(rnd) * 1e-3f - 5;
        float* sc = sycl::malloc_device<float>(s.size(), q); int* ids = sycl::malloc_device<int>(size_t(n) * TOP, q); auto* w = sycl::malloc_device<nemo::Win>(1, q); nemo::Win win{}; win.pos = have; q.memcpy(w, &win, sizeof win); q.memcpy(sc, s.data(), s.size() * 4).wait(); q.fill(ids, -7, size_t(n) * TOP).wait();
        nemo::choose(q, n, stride, sc, ids, w, 0, false); std::vector<int> got(size_t(n) * TOP); q.memcpy(got.data(), ids, got.size() * 4).wait(); int wrong = 0;
        for (int t = 0; t < n; t++) { const int m = have + t + 1, k = std::min(m, TOP); std::vector<int> want(m); for (int i = 0; i < m; i++) want[i] = i; const float* r = &s[size_t(t) * stride]; std::stable_sort(want.begin(), want.end(), [&](int a, int b) { return r[a] > r[b]; }); want.resize(k); std::sort(want.begin(), want.end());
            std::vector<int> mine(got.begin() + size_t(t) * TOP, got.begin() + size_t(t + 1) * TOP); for (int i = k; i < TOP; i++) wrong += mine[i] != -1; mine.resize(k); std::sort(mine.begin(), mine.end()); bool good = std::adjacent_find(mine.begin(), mine.end()) == mine.end() && mine[0] >= 0 && mine[k - 1] < m;  // of equal scores, any may win
            if (good) { std::vector<float> a, b; for (int i = 0; i < k; i++) { a.push_back(r[mine[i]]); b.push_back(r[want[i]]); } std::sort(a.begin(), a.end()); std::sort(b.begin(), b.end()); good = a == b; } wrong += !good; }
        printf("%2d tokens, %5d positions, scores %d: %s\n", n, have, kind, wrong ? "WRONG" : "ok"); bad += wrong > 0; sycl::free(sc, q); sycl::free(ids, q); sycl::free(w, q); }
    return bad ? 1 : 0;
}
