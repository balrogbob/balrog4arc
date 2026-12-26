// Which feed-forward halves of a dense model stay in RAM (spill.hpp).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace b4a {
struct Away { int layer; uint8_t* home = nullptr; size_t size = 0, at[3] = {}; uint32_t type[3] = {}; };  // at: gate, up and down, in home and in the shared place in VRAM
// How many of the layers in RAM have a place in VRAM at the same time. A second one costs room for one more layer. B4A_SPILL_PLACES sets it.
inline int places_for(int k) { const char* s = std::getenv("B4A_SPILL_PLACES"); return std::max(1, std::min(k - 1, s && *s ? std::atoi(s) : 1)); }
// Which `k` of the layers to move out, as evenly as may be. ok(l): may this one.
template <class Ok> std::vector<int> spread_out(int k, int layers, Ok&& ok) {
    std::vector<int> o; std::vector<char> taken(layers, 0);
    for (int j = 0; j < k; j++) { const double at = (j + 0.5) * layers / k; int best = -1; for (int l = 0; l < layers; l++) if (!taken[l] && ok(l) && (best < 0 || std::fabs(l + 0.5 - at) < std::fabs(best + 0.5 - at))) best = l; if (best < 0) break; taken[best] = 1; o.push_back(best); }
    std::sort(o.begin(), o.end()); return o;
}
} // namespace b4a
