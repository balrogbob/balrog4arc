// The host's side of MOSS-Image's int8 matrices: the order in which kernels_moss.hpp wants the bytes.
#pragma once
#include <atomic>
#include <cmath>
#include <cstring>
#include <sycl/sycl.hpp>
#include <thread>
#include <vector>
#include "safetensors.hpp"

namespace b4a::moss {
template <class Fn> void spread(size_t n, Fn&& f) {
    std::atomic<size_t> next{0}; auto run = [&] { for (size_t i; (i = next++) < n;) f(i); }; std::vector<std::thread> t; const size_t k = std::min<size_t>(n, 8);
    for (size_t i = 1; i < k; i++) t.emplace_back(run);
    run(); for (auto& x : t) x.join();
}
// Which row of the file stands at place p. pairs: the first half are hidden values and the second their gates; 16 of each go side by side.
inline size_t source_row(size_t p, size_t N, bool pairs) { return !pairs ? p : p % 32 < 16 ? p / 32 * 16 + p % 32 : N / 2 + p / 32 * 16 + p % 32 - 16; }
// [n / 8][k / 32][4 columns][n % 8][4]
struct Packed { std::vector<int8_t> w; std::vector<float> scale; };
inline Packed pack(const int8_t* w, const float* scale, size_t N, size_t K, bool pairs) {
    Packed o{std::vector<int8_t>(N * K), std::vector<float>(N)};
    spread(N / 8, [&](size_t g) { for (size_t r = 0; r < 8; r++) { const size_t from = source_row(g * 8 + r, N, pairs); const int8_t* src = w + from * K; o.scale[g * 8 + r] = scale[from];
        for (size_t k = 0; k < K; k += 4) std::memcpy(&o.w[g * 8 * K + k / 32 * 256 + k % 32 / 4 * 32 + r * 4], src + k, 4); } });
    return o;
}
inline Packed read_matrix(const SafeTensors& f, const std::string& name, size_t N, size_t K) {  // as it stands in the file
    auto& t = f.at(name + ".weight"); if (t.type != "I8" || t.dims != std::vector<uint64_t>{N, K}) throw std::runtime_error(name + " is not int8 of " + std::to_string(N) + " x " + std::to_string(K));
    auto w = f.bytes(name + ".weight"); auto s = f.floats(name + ".weight_scale"); if (s.size() == 1) s.assign(N, s[0]); if (s.size() != N) throw std::runtime_error(name + " has an unexpected number of scales");
    return {std::move(w), std::move(s)};
}
inline Packed load_matrix(const SafeTensors& f, const std::string& name, size_t N, size_t K, bool pairs = false) { const auto m = read_matrix(f, name, N, K); return pack(m.w.data(), m.scale.data(), N, K, pairs); }
// fp16 matrices for dense(): [n / 8][k / 16][pair][n % 8][2]. The files hold bf16 or fp16; both fit, as no weight comes near fp16's limits (checked here).
inline std::vector<uint16_t> pack_half(const float* w, size_t N, size_t K, bool pairs) {
    std::vector<uint16_t> o(N * K); std::atomic<bool> big{false};
    spread(N / 8, [&](size_t g) { for (size_t r = 0; r < 8; r++) { const float* src = w + source_row(g * 8 + r, N, pairs) * K; for (size_t k = 0; k < K; k++) { if (!(std::fabs(src[k]) < 65000.0f)) big = true; const sycl::half h = src[k]; std::memcpy(&o[g * 8 * K + k / 16 * 128 + k % 16 / 2 * 16 + r * 2 + k % 2], &h, 2); } } });
    if (big) throw std::runtime_error("a weight is too large for fp16"); return o;
}
} // namespace b4a::moss
