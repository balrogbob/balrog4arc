// Notices when a reply goes in circles. A model can fall into repeating the same passage until its context is full, and at temperature 1 as well: the more
// often a passage is there, the surer the model is of it.
// A token counts as a repeat if it and the 11 before it have come together at least three times earlier in this reply. When nearly all of the last tokens
// are repeats, nothing new is coming. Passages that differ a little each time are caught too, and a file written twice or three times is not.
#pragma once
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace b4a {
class Circles {
    static constexpr int RUN = 12, TIMES = 3; std::vector<int> t; std::vector<char> old; std::unordered_map<uint64_t, int> count; int sum = 0;
public:
    static constexpr int THINKING = 1500, REPLY = 4000, RAISE = 500;  // tokens to look back on. An answer may have good reasons to repeat something, such as a table of zeros.
    // RAISE: for thinking, when more loops can still be tried: that loses nothing, so it need not wait as long
    void clear() { t.clear(); old.clear(); count.clear(); sum = 0; }
    void add(int token) {
        t.push_back(token); char o = 0;
        if (t.size() >= RUN) { uint64_t h = 0; for (size_t i = t.size() - RUN; i < t.size(); i++) { h = (h ^ uint64_t(uint32_t(t[i]))) * 0x9E3779B97F4A7C15ull; h ^= h >> 29; } o = count[h]++ >= TIMES; }
        old.push_back(o); sum += o; if (old.size() > REPLY) sum -= old[old.size() - 1 - REPLY];
    }
    bool stuck(int last) const { if (int(old.size()) < last) return false; int n = sum; if (last < REPLY) { n = 0; for (size_t i = old.size() - last; i < old.size(); i++) n += old[i]; } return n >= last * 0.95; }
};
} // namespace b4a
