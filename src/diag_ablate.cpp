// Ablation of the IQ3_S gate/up kernel. Variants run interleaved so clock drift hits all of them equally.
#include <cmath>
#include "kernels_moe.hpp"
#include "kernels_abl.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <functional>
#include <random>
using namespace b4a; static double now() { using c = std::chrono::steady_clock; return std::chrono::duration<double>(c::now().time_since_epoch()).count(); }
int main() {
    setvbuf(stdout, nullptr, _IONBF, 0); sycl::device dev; for (auto& p : sycl::platform::get_platforms()) if (p.get_backend() == sycl::backend::ext_oneapi_level_zero) for (auto& d : p.get_devices()) if (d.has(sycl::aspect::ext_intel_matrix)) dev = d;
    sycl::queue q(dev, sycl::property::queue::in_order{}); std::mt19937 rng(1); const size_t B = 1351680, n = 2048 * B; auto* pool = sycl::malloc_device<uint8_t>(n, q); if (!pool) return 1;
    { auto* w = (uint64_t*)pool; q.parallel_for(sycl::range<1>(n / 8), [=](sycl::id<1> i) { uint64_t v = (i[0] + 1) * 0x9E3779B97F4A7C15ull; v ^= v >> 31; v *= 0xBF58476D1CE4E5B9ull; w[i] = v ^ (v >> 29); }).wait(); }
    auto up = [&](auto& v) { auto* p = sycl::malloc_device<std::decay_t<decltype(v[0])>>(v.size(), q); q.copy(v.data(), p, v.size()).wait(); return p; };
    std::vector<const uint8_t*> pv(256 * 40); for (auto& p : pv) p = pool + (rng() % 2048) * B; std::vector<int> iv(320); for (auto& v : iv) v = rng() % 256;
    auto t0 = grid_table<Fmt::IQ3_S>(), t1 = signed_table<Fmt::IQ3_S>(); std::vector<uint32_t> xq(512, 0x01FF0302u); std::vector<float> xd(64, .01f);
    auto **P = up(pv); auto* I = up(iv); auto *T = up(t0), *TB = up(t1); auto* XQ = up(xq); auto* XD = up(xd); auto* HQ = sycl::malloc_device<uint32_t>(1024, q); auto* HD = sycl::malloc_device<float>(128, q);
    v1::ActQ8 X1{XQ, XD}, H1{HQ, HD}; constexpr auto G = Fmt::IQ3_S;
    struct V { const char* n; std::function<void(int)> f; std::vector<double> t; }; std::vector<V> vs{
        {"A  original kernel", [&](int l) { v1::moe_gate_up<G, 0>(q, P + 256 * l, I + 8 * l, X1, H1, T); }}, {"B  A, pre-signed codebook", [&](int l) { v1::moe_gate_up<G, 1>(q, P + 256 * l, I + 8 * l, X1, H1, TB); }},
        {"C  A without codebook lookup", [&](int l) { v1::moe_gate_up<G, 2>(q, P + 256 * l, I + 8 * l, X1, H1, T); }}, {"D  A without sign handling", [&](int l) { v1::moe_gate_up<G, 3>(q, P + 256 * l, I + 8 * l, X1, H1, T); }},
        {"E  A without either", [&](int l) { v1::moe_gate_up<G, 4>(q, P + 256 * l, I + 8 * l, X1, H1, T); }}, {"F  gate and up on separate threads", [&](int l) { v1::moe_gate_up_2t<G, 0>(q, P + 256 * l, I + 8 * l, X1, H1, T); }},
        {"G  F, pre-signed codebook", [&](int l) { v1::moe_gate_up_2t<G, 1>(q, P + 256 * l, I + 8 * l, X1, H1, TB); }}};
    for (int r = 0; r < 60; r++) for (auto& v : vs) { double a = now(); for (int l = 0; l < 40; l++) v.f(l); q.wait(); if (r > 4) v.t.push_back(now() - a); }
    for (auto& v : vs) { std::sort(v.t.begin(), v.t.end()); printf("%-38s median %5.1f us  best %5.1f us per kernel\n", v.n, v.t[v.t.size() / 2] / 40 * 1e6, v.t[0] / 40 * 1e6); }
}
