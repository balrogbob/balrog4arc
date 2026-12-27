#pragma once
// Some models (the small Qwen3 ones) have a few key norm weights up to 40 times larger than the others, next to query norm weights near zero. One such number in a key takes the
// whole range of its 8-bit scale, and its neighbours are lost: Qwen3-0.6B then wrote nonsense after </think> and <tool_call>.
// So the keys are divided and the queries multiplied by the same numbers, chosen so that both have the same shape. Their products, all that attention sees, stay as they are.
// The two halves that the rotation mixes, i and i + n / 2, must share one number.
#include <algorithm>
#include <cmath>
#include <vector>

namespace b4a {
inline bool balance_keys(std::vector<float>& query, std::vector<float>& key) {
    const size_t n = key.size(), half = n / 2; std::vector<float> size(n); for (size_t i = 0; i < n; i++) size[i] = std::fabs(key[i]);
    std::nth_element(size.begin(), size.begin() + half, size.end()); const float middle = size[half], top = *std::max_element(size.begin(), size.end()); if (!(top > 2 * middle) || query.size() != n) return false;  // even enough
    std::vector<float> g(half); double mean = 0;
    for (size_t i = 0; i < half; i++) { const float k = std::max(std::fabs(key[i]), std::fabs(key[i + half])), a = std::max(std::fabs(query[i]), std::fabs(query[i + half])); g[i] = std::sqrt(std::max(k, 1e-4f) / std::max(a, 1e-4f)); mean += std::log(g[i]); }
    mean = std::exp(mean / double(half)); for (size_t i = 0; i < n; i++) { const float s = float(g[i % half] / mean); key[i] /= s; query[i] *= s; } return true;
}
// The same where the large numbers come from the biases (Qwen2). Those are added after the matrix, so here the finished keys and queries are to be multiplied by what lands in kt and qt.
inline void balance_biases(const std::vector<float>& qb, const std::vector<float>& kb, int heads, int kv_heads, int n, std::vector<float>& qt, std::vector<float>& kt) {
    auto middle = [](std::vector<float> v) { for (float& x : v) x = std::fabs(x); std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end()); return v[v.size() / 2]; };
    const float km = 5 * middle(kb), qm = 5 * middle(qb); /* 5: measured, 3 to 10 are as good */ const int half = n / 2, group = heads / kv_heads; qt.assign(qb.size(), 1); kt.assign(kb.size(), 1);
    for (int h = 0; h < kv_heads; h++) { std::vector<float> g(half); double mean = 0;
        for (int i = 0; i < half; i++) { auto big = [&](const std::vector<float>& b, int at) { return std::max(std::fabs(b[at + i]), std::fabs(b[at + i + half])); }; const float k = std::hypot(big(kb, h * n), km); float a = 0; for (int j = 0; j < group; j++) a = std::max(a, big(qb, (h * group + j) * n)); g[i] = std::sqrt(k / std::hypot(a, qm)); mean += std::log(g[i]); }
        mean = std::exp(mean / half); for (int i = 0; i < n; i++) { const float s = float(g[i % half] / mean); kt[h * n + i] = 1 / s; for (int j = 0; j < group; j++) qt[(h * group + j) * n + i] = s; } }
}
}
