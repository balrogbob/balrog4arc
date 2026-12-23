// Drafting from the conversation's own text, without a drafter model. Replies often repeat what is already there: a file with a small change, a name, a table
// as JSON. When the last few tokens have occurred before, the tokens that followed them then are the guesses, and the model checks them in one pass as it does
// a drafter's. A wrong guess costs time; the model still picks every token itself.
// Whether guesses pay is judged by how many were right lately, for each length of match, and never by the clock: the same request then runs the same passes
// again, and gives the same text.
#pragma once
#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace b4a {
class Echo {
    static constexpr int LEAST = 3, MOST = 32, KINDS = 4, REST = 24;  // tokens a match needs, how far one is followed back, and passes until a poor kind gets another try
    std::vector<int> t; std::unordered_map<uint64_t, std::pair<int, int>> ends; size_t known = 0;  // where the text after each three tokens begins: the last time and the time before
    double with[KINDS] = {}, without = 0; int skipped[KINDS] = {}, kind = -1;  // tokens a pass brings, on average
    static uint64_t key(const int* p) { uint64_t h = 0; for (int i = 0; i < LEAST; i++) { h = (h ^ uint64_t(uint32_t(p[i]))) * 0x9E3779B97F4A7C15ull; h ^= h >> 29; } return h; }
    int back(int at) const { int n = 0; const int end = int(t.size()); while (n < MOST && n < at && t[at - 1 - n] == t[end - 1 - n]) n++; return n; }
    static int kind_of(int n) { return n < 5 ? 0 : n < 9 ? 1 : n < 17 ? 2 : 3; }
public:
    double bar = 1.6;  // without a drafter: how many tokens a pass with guesses must bring, since it takes longer than one of a single token
    // A new request. drafted: how many tokens a drafter guesses. It is then the one to beat, so short matches first have to show that they are better.
    void begin(int most, int drafted = 0) { const double hope[KINDS] = {drafted ? 0.15 : 0.35, drafted ? 0.4 : 0.5, 0.7, 0.85}; for (int k = 0; k < KINDS; k++) { with[k] = 1 + most * hope[k]; skipped[k] = 0; } without = 1 + 0.6 * drafted; kind = -1; }
    // The conversation is `have`, then `next`, which is not in the context yet. Up to `most` guesses for what follows go to `out`.
    int guess(const std::vector<int>& have, int next, int most, int* out) {
        kind = -1; const size_t s = t.size(), tail = s > 64 ? s - 64 : 0; if (s > have.size() || !std::equal(t.begin() + tail, t.end(), have.begin() + tail)) { t.clear(); ends.clear(); known = 0; }  // the conversation went back, or is another one
        t.insert(t.end(), have.begin() + t.size(), have.end()); t.push_back(next); const int n = int(t.size()); if (n <= LEAST || most < 1) return 0;
        for (known = std::max<size_t>(known, LEAST); known < size_t(n); known++) { auto& e = ends[key(&t[known - LEAST])]; e = {int(known), e.first}; }
        const auto f = ends.find(key(&t[n - LEAST])); if (f == ends.end()) return 0; int at = 0, len = 0; for (int a : {f->second.first, f->second.second}) if (a > 0) if (const int l = back(a); l > len) { len = l; at = a; }
        if (len < LEAST) return 0; const int k = kind_of(len); if (with[k] < std::max(bar, without)) { if (++skipped[k] < REST) return 0; with[k] = std::max(bar, without); } skipped[k] = 0; kind = k;
        for (int g = 0; g < most; g++) out[g] = at + g < n ? t[at + g] : out[at + g - n]; return most;  // past the end: the repetition goes on
    }
    void took(int n) { if (n < 1) kind = -1; }  // how many of the guesses the engine can check
    void learn(int written) { double& a = kind >= 0 ? with[kind] : without; a += (written - a) * 0.2; }
};
} // namespace b4a
