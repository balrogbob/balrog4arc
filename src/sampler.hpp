// Picks a token from the scores after the context so reach. J: temp, top_k, top_p, min_p, presence, frequency, seed.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <unordered_map>
#include <vector>

template <class J> struct Sampler {
    const J& j; std::mt19937_64 rng; std::unordered_map<int, int> seen; std::vector<int> id;
    explicit Sampler(const J& job) : j(job), rng(job.seed) {}
    bool greedy() const { return j.temp <= 0 && j.presence == 0 && j.frequency == 0; }
    int pick(const float* l, int n, std::vector<float>& own) {
        if (j.presence != 0 || j.frequency != 0) { own.assign(l, l + n); for (auto& [t, c] : seen) own[t] -= float(j.presence + j.frequency * c); l = own.data(); }
        if (j.temp <= 0) return int(std::max_element(l, l + n) - l);
        const float best = *std::max_element(l, l + n); const bool sum = j.top_p < 1 || j.min_p <= 0;  // sum: the chances of all candidates together are needed
        double reach = 25 * j.temp; if (!sum) reach = std::min(reach, j.temp * (0.001 - std::log(std::min(1.0, double(j.min_p))))); const float low = best - float(reach);  // 25: below that a token has less than 1e-10 of the best one's chance
        // The best k in order, but only as many as get looked at: without a top_k nearly the whole vocabulary can be in the list, and sorting it took 60 ms for every token.
        const auto before = [&](int a, int b) { return l[a] != l[b] ? l[a] > l[b] : a < b; }; const auto chance = [&](int t) { return std::exp(double(l[t] - best) / j.temp); };
        int sorted = 0; id.clear();
        if (j.top_k > 0 && j.top_k <= 256) {  // one walk over the scores, with the best so reach in a heap whose top is the worst of them
            const size_t most = j.top_k; float bar = low; for (int i = 0; i < n; i++) if (l[i] >= bar) { if (id.size() == most) { if (!before(i, id.front())) continue; std::pop_heap(id.begin(), id.end(), before); id.back() = i; } else id.push_back(i); std::push_heap(id.begin(), id.end(), before); if (id.size() == most) bar = std::max(low, l[id.front()]); }
            std::sort_heap(id.begin(), id.end(), before); sorted = int(id.size());
        } else { for (int i = 0; i < n; i++) if (l[i] >= low) id.push_back(i); if (j.top_k > 0 && j.top_k < int(id.size())) { std::nth_element(id.begin(), id.begin() + j.top_k, id.end(), before); id.resize(j.top_k); } }
        const int k = int(id.size());
        const auto at = [&](int i) { if (i >= sorted) { const int to = sorted >= 1024 ? k : std::min(k, std::max(64, sorted * 4)); std::partial_sort(id.begin() + sorted, id.begin() + to, id.end(), before); sorted = to; } return id[i]; };
        double s = HUGE_VAL, c = 0; int m = 0; if (sum) { s = 0; for (int t : id) s += chance(t); }
        if (j.top_p >= 1 && j.min_p <= 0) { m = k; c = s; } else while (m < k) { const double p = chance(at(m)); if (m && !(c < j.top_p * s && p >= j.min_p)) break; c += p; m++; }  // the best one's chance is 1
        double r = std::uniform_real_distribution<double>(0, c)(rng); for (int i = 0; i < m; i++) { const int t = at(i); if ((r -= chance(t)) <= 0) return t; } return at(0);
    }
};
