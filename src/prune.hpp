// An experiment, off unless B4A_DROP is set: leaves the least used experts out, by a bias that no score can make up for, so that the router takes the
// next best. The model file stays as it is. B4A_DROP=20: a fifth of all experts, by the usage counts in B4A_DROP_PROFILE (or the engine's own profile).
// B4A_DROP=file (Hy4, Ling): those that fit in neither VRAM nor RAM, so that a pass never waits for the drive.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
namespace b4a {
inline const char* drop_wish() { const char* s = std::getenv("B4A_DROP"); return s && *s && std::string(s) != "0" ? s : nullptr; }
// Goes through the experts in this order and leaves out up to `most`. Every group of `group` neighbours in a layer (some routers choose groups first) keeps at least `least`.
inline std::vector<uint8_t> drop_in_order(const std::vector<int>& order, size_t most, size_t all, int group, int least) {
    std::vector<uint8_t> out(all); std::vector<int> left(all / size_t(group), group); size_t n = 0;
    for (int id : order) { if (n == most) break; if (left[size_t(id / group)] > least) { left[size_t(id / group)]--; out[size_t(id)] = 1; n++; } } return out;
}
// Autoprune: the smallest `most` for drop_in_order() that leaves out every expert marked in `slow` that can be left out at all.
inline size_t enough_for(const std::vector<int>& order, const std::vector<uint8_t>& slow, int group, int least) {
    std::vector<int> left(slow.size() / size_t(group), group); size_t n = 0, last = 0;
    for (int id : order) if (left[size_t(id / group)] > least) { left[size_t(id / group)]--; n++; if (slow[size_t(id)]) last = n; } return last;
}
inline std::string auto_told(size_t n, size_t away, size_t all, size_t waits) {
    if (!n && !waits) return "autoprune: no expert waits on the drive, so nothing is left out";
    char s[320]; snprintf(s, sizeof s, "autoprune: %zu experts are left out, %.1f%% of those outside VRAM and %.1f%% of all; %zu that stay are only on the drive%s", n, 100.0 * double(n) / double(std::max<size_t>(away, 1)), 100.0 * double(n) / double(std::max<size_t>(all, 1)), waits, waits ? ", because each group of experts has to keep a quarter" : ""); return s;
}
inline std::vector<uint8_t> drop_least_used(const std::string& own, size_t all, int first, int group, int least, double percent = -1) {  // first: the id of the first expert whose layer chooses by score
    const char* other = std::getenv("B4A_DROP_PROFILE"); const std::string path = other ? other : own; std::vector<uint32_t> c(all); uint32_t magic = 0;
    std::unique_ptr<FILE, int (*)(FILE*)> f(fopen(path.c_str(), "rb"), [](FILE* p) { return p ? fclose(p) : 0; }); if (!f || fread(&magic, 4, 1, f.get()) != 1 || magic != 0x50453451u || fread(c.data(), 4, all, f.get()) != all) throw std::runtime_error("B4A_DROP needs an expert profile of this model");
    std::vector<int> order(all - size_t(first)); std::iota(order.begin(), order.end(), first); std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return c[size_t(a)] < c[size_t(b)]; });
    const double part = (percent >= 0 ? percent : std::atof(drop_wish())) / 100; if (part < 0 || part > 0.75) throw std::runtime_error("B4A_DROP must be 1 to 75 percent"); auto out = drop_in_order(order, size_t(part * double(order.size())), all, group, least);
    double lost = 0, sum = 0; size_t n = 0; for (size_t i = size_t(first); i < all; i++) { sum += c[i]; if (out[i]) lost += c[i], n++; } fprintf(stderr, "[experiment] %zu of %zu experts are left out; they had %.2f%% of the choices in the profile\n", n, all, 100 * lost / std::max(sum, 1.0)); return out;
}
}
