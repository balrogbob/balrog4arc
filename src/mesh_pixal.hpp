// From Pixal3D's voxels to a model that other programs can use: a closed surface facing outwards, with far fewer triangles, unwrapped, and its colours, metal, roughness and fine
// relief baked into pictures. All on the processor. How a voxel's 7 numbers describe a surface is microsoft/TRELLIS.2's (MIT, o-voxel's flexible dual grid). The rest is our own:
//  - Air is let in from outside along the grid's lines; the voxels' squares stop it. The skin between air and the rest is laid back onto the squares. So it has no holes, knows its outside, and most of what is hidden inside is left out.
//  - Edges are collapsed in the order of the quadric error (Garland and Heckbert), many at a time wherever they do not touch.
//  - Charts grow over neighbours that face about the same way and are laid flat by looking at them from there.
#pragma once
#include <array>
#include <atomic>
#include <numeric>
#include <queue>
#include "pipeline_pixal.hpp"

namespace b4a::pixal {
struct V3 { float x = 0, y = 0, z = 0; float operator[](int i) const { return i == 0 ? x : i == 1 ? y : z; } };
inline V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; } inline V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; } inline V3 operator*(V3 a, float f) { return {a.x * f, a.y * f, a.z * f}; }
inline float dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; } inline V3 cross(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline V3 unit(V3 a) { const float l = std::sqrt(dot(a, a)); return l > 1e-20f ? a * (1 / l) : V3{0, 0, 1}; }
using Tri = std::array<int, 3>;
// y up, the front towards +z, about 1 high; every corner of a chart has its own row. Pictures: size x size, colour RGB, metal and roughness, the fine normal in the charts' own axes, how much light from all around gets there (shade), 0 to 255.
// height: how far the fine surface lies above the triangles along the smooth normal, 0 to 65535 for -deep to +deep.
struct Model { std::vector<V3> at, normal; std::vector<std::array<float, 4>> tangent; std::vector<std::array<float, 2>> uv; std::vector<Tri> tri; int size = 0; std::vector<uint8_t> colour, metal_rough, relief, shade; std::vector<uint16_t> height; float deep = 0; size_t fine = 0; float filled = 0; int charts = 0; size_t lost = 0, none = 0; };

template <class Fn> void in_parts(size_t n, size_t part, Fn&& f) { spread((n + part - 1) / part, [&](size_t p) { f(p * part, std::min(n, (p + 1) * part)); }); }

// A set of cells of an R x R x R grid that also knows the how-manieth each one is, by x, then y, then z.
struct Cells { int R = 0; size_t W = 0; std::vector<uint64_t> bit; std::vector<uint32_t> before; explicit Cells(int r) : R(r), W((size_t(r) + 63) / 64), bit(size_t(r) * r * W, 0) {}
    uint64_t& word(int x, int y, int z) { return bit[(size_t(x) * R + y) * W + z / 64]; } void add(int x, int y, int z) { word(x, y, z) |= uint64_t(1) << (z & 63); }
    void count() { before.resize(bit.size()); uint32_t n = 0; for (size_t i = 0; i < bit.size(); i++) { before[i] = n; n += uint32_t(__builtin_popcountll(bit[i])); } }
    int find(int x, int y, int z) const { if (uint32_t(x) >= uint32_t(R) || uint32_t(y) >= uint32_t(R) || uint32_t(z) >= uint32_t(R)) return -1; const size_t i = (size_t(x) * R + y) * W + z / 64; const uint64_t m = uint64_t(1) << (z & 63); return bit[i] & m ? int(before[i] + uint32_t(__builtin_popcountll(bit[i] & (m - 1)))) : -1; } };

struct Shell { std::vector<V3> at; std::vector<Tri> tri; };

class Mesher {
public:
    Mesher(const Solid& s) : s_(s), R_(s.resolution), have_(s.resolution) { const float least = -0.8f;  // a tenth of full opacity: the model sometimes puts panes of nothing beside an object
        gone_.resize(s.at.size()); for (size_t i = 0; i < s.at.size(); i++) gone_[i] = s.colour[i * 6 + 5] < least; for (size_t i = 0; i < s.at.size(); i++) { const Spot p = s.at.at(i); have_.add(p.x, p.y, p.z); } have_.count(); }
    // The voxels describe squares that may leave gaps or hang free as single sheets. So: the grid's points next to a square are solid, air is let in from outside everywhere else, and the skin
    // between air and the rest is laid back onto the squares. `seal`: gaps of up to about twice as many steps of the grid count as closed.
    // Below 0 it is found out: the least that shuts nearly as much room in as closing gaps of 6 % of the grid would. A body with a few openings then becomes solid, and a cup stays a cup.
    // `narrow`: cracks and tunnels up to about twice as many steps wide are filled up, except for their first `deep` steps: grooves stay, but nothing folds over itself between two sheets.
    Shell surface(int seal, int narrow = 0, int deep = 0) {
        const int R = R_, N = R + 1; const size_t W = (size_t(N) + 63) / 64, P = size_t(N) * W; std::vector<uint64_t> solid(size_t(N) * P, 0); const auto put = [&](std::vector<uint64_t>& v, int x, int y, int z) { v[x * P + y * W + z / 64] |= uint64_t(1) << (z & 63); };
        // Voxel (x, y, z) marks the line from grid point (x, y + 1, z + 1) one step along x, and so on for y and z.
        for (size_t i = 0; i < s_.at.size(); i++) { if (gone_[i]) continue; const Spot p = s_.at.at(i); const float* h = &s_.shape[i * 7 + 3]; for (int a = 0; a < 3; a++) if (h[a] > 0) { const int x = p.x + (a != 0), y = p.y + (a != 1), z = p.z + (a != 2); put(solid, x, y, z); put(solid, x + (a == 0), y + (a == 1), z + (a == 2)); } }
        if (seal < 0) {  // found out on a grid of half the size, where gaps close a little early: so never less than 9 at 1024
            const int M = N / 2 + 1; const size_t U = (size_t(M) + 63) / 64; std::vector<uint64_t> half(size_t(M) * M * U, 0); for (int x = 0; x < N; x++) for (int y = 0; y < N; y++) for (size_t w = 0; w < W; w++) for (uint64_t b = solid[x * P + y * W + w]; b; b &= b - 1) { const int z = (int(w) * 64 + __builtin_ctzll(b)) / 2; half[(size_t(x / 2) * M + y / 2) * U + z / 64] |= uint64_t(1) << (z & 63); }
            const auto room = [&](int k) { size_t n = half.size() * 64; for (uint64_t a : outside(half, M, U, k)) n -= size_t(__builtin_popcountll(a)); return n; }; const auto step = [&](int k) { return k ? std::max(1, k * R / 1024) : 0; }; const size_t most = room(step(16)); seal = step(16); for (int k : {4, 6, 8, 12}) if (room(step(k)) > 0.9 * most) { seal = step(k); break; } seal = 2 * seal + 1; }
        sealed = seal; auto air = outside(solid, N, W, seal);
        if (narrow > 0) { std::vector<uint64_t> filled(air.size()); for (size_t i = 0; i < air.size(); i++) filled[i] = ~air[i]; const auto only_wide = [&](int k, int back) { std::vector<uint64_t> no = filled, open(air.size()); for (int r = 0; r < k; r++) no = wider(no, nullptr, N, W); for (size_t i = 0; i < no.size(); i++) open[i] = ~no[i]; for (int r = 0; r < back; r++) open = wider(open, &filled, N, W); for (size_t i = 0; i < no.size(); i++) filled[i] = ~open[i]; }; only_wide(narrow, narrow + deep); if (deep > 0) only_wide(1, 1); for (size_t i = 0; i < air.size(); i++) air[i] = ~filled[i]; }
        std::vector<std::array<int, 4>> quads; std::vector<uint8_t> along; std::vector<std::vector<std::array<int, 5>>> parts(N);
        spread(N, [&](size_t xs) { const int x = int(xs); auto& q = parts[x]; for (int a = 0; a < 3; a++) { if (a == 0 && x + 1 >= N) continue; for (int y = 0; y < N; y++) { if (a == 1 && y + 1 >= N) continue; for (size_t w = 0; w < W; w++) { const size_t k = x * P + y * W + w; const uint64_t here = air[k], there = a == 0 ? air[k + P] : a == 1 ? air[k + W] : here >> 1 | (w + 1 < W ? air[k + 1] << 63 : 0);
            uint64_t d = here ^ there; while (d) { const int b = __builtin_ctzll(d); d &= d - 1; const int z = int(w * 64) + b; if (z + (a == 2) >= N) continue; const bool out = here >> b & 1;  // air at the line's start: the surface faces back along it
                std::array<Spot, 4> c = a == 0 ? std::array<Spot, 4>{{{x, y - 1, z - 1}, {x, y, z - 1}, {x, y, z}, {x, y - 1, z}}} : a == 1 ? std::array<Spot, 4>{{{x - 1, y, z - 1}, {x - 1, y, z}, {x, y, z}, {x, y, z - 1}}} : std::array<Spot, 4>{{{x - 1, y - 1, z}, {x, y - 1, z}, {x, y, z}, {x - 1, y, z}}}; if (out) std::swap(c[1], c[3]);
                std::array<int, 5> o; bool in = true; for (int j = 0; j < 4; j++) { in = in && uint32_t(c[j].x) < uint32_t(R) && uint32_t(c[j].y) < uint32_t(R) && uint32_t(c[j].z) < uint32_t(R); o[j] = in ? int((uint32_t(c[j].x) * uint32_t(R) + c[j].y) * uint32_t(R) + c[j].z) : 0; } o[4] = a; if (in) q.push_back(o); } } } } });
        size_t n = 0; for (auto& p : parts) n += p.size(); quads.reserve(n); along.reserve(n); for (auto& p : parts) { for (auto& q : p) { quads.push_back({q[0], q[1], q[2], q[3]}); along.push_back(uint8_t(q[4])); } std::vector<std::array<int, 5>>().swap(p); } const auto place = [&](int c) { const uint32_t u = uint32_t(c); return Spot{int(u / (uint32_t(R) * R)), int(u / R % R), int(u % R)}; };
        Cells used(R); for (auto& q : quads) for (int c : q) { const Spot p = place(c); used.add(p.x, p.y, p.z); } used.count(); Shell m; const size_t V = used.before.back() + size_t(__builtin_popcountll(used.bit.back())); m.at.assign(V, {}); m.tri.resize(quads.size() * 2); std::vector<uint8_t> shares(V, 0); std::vector<Spot> cell(V); std::vector<uint8_t> loose(V, 0);
        // A corner starts in the middle of the lines it surrounds and that the skin crosses, and then goes to the nearest place on the squares.
        for (size_t i = 0; i < quads.size(); i++) { int v[4]; V3 mid{0, 0, 0}; const Spot far = place(std::max({quads[i][0], quads[i][1], quads[i][2], quads[i][3]})); mid = {float(far.x), float(far.y), float(far.z)}; (along[i] == 0 ? mid.x : along[i] == 1 ? mid.y : mid.z) += 0.5f; for (int j = 0; j < 4; j++) { const Spot p = place(quads[i][j]); v[j] = used.find(p.x, p.y, p.z); m.at[v[j]] = m.at[v[j]] + mid; shares[v[j]]++; cell[v[j]] = p; } m.tri[i * 2] = {v[0], v[1], v[2]}; m.tri[i * 2 + 1] = {v[0], v[2], v[3]}; }
        in_parts(V, 4096, [&](size_t a, size_t b) { for (size_t i = a; i < b; i++) { const V3 p = m.at[i] * (1.0f / shares[i]); const V3 w{p.x / R - 0.5f, p.y / R - 0.5f, p.z / R - 0.5f}; V3 best = w; const float far = 3.2f / (float(R) * R); float d = far; for (int x = -2; x <= 2; x++) for (int y = -2; y <= 2; y++) for (int z = -2; z <= 2; z++) nearest(cell[i].x + x, cell[i].y + y, cell[i].z + z, w, best, d); loose[i] = d >= far; m.at[i] = best + (w - best) * 0.05f; } });
        // Where a gap was closed there is nothing to lie on: there the skin is pulled smooth.
        std::vector<Tri> free; for (auto& q : m.tri) if (loose[q[0]] || loose[q[1]] || loose[q[2]]) free.push_back(q); std::vector<V3> sum(free.empty() ? 0 : V); std::vector<int> times(sum.size(), 0);
        for (int r = 0; r < 60 && !free.empty(); r++) { for (auto& q : free) for (int j = 0; j < 3; j++) if (loose[q[j]]) for (int k = 1; k < 3; k++) { sum[q[j]] = sum[q[j]] + m.at[q[(j + k) % 3]]; times[q[j]]++; } for (auto& q : free) for (int v : q) if (times[v]) { m.at[v] = sum[v] * (1.0f / times[v]); sum[v] = {}; times[v] = 0; } }
        skin_ = std::move(used); skin_at_ = m.at; skin_normal_ = normals(m);
        return m;
    }
    int sealed = 0;
    static std::vector<V3> normals(const Shell& m) { std::vector<V3> n(m.at.size()); for (auto& t : m.tri) { const V3 c = cross(m.at[t[1]] - m.at[t[0]], m.at[t[2]] - m.at[t[0]]); for (int v : t) n[v] = n[v] + c; } for (auto& v : n) v = unit(v); return n; }
    // Where the fine skin passes p and how it faces there; only the side that faces about like n counts. Needs surface().
    bool detail(V3 p, V3 n, V3& at, V3& facing) const { V3 a; if (!middle(p, n, a, facing)) return false; at = p + n * dot(a - p, n); return true; }
    // How far along n from p the fine skin is met, below 0 if behind p; looked for ever farther off, up to `reach` steps of the grid at 1024.
    bool height(V3 p, V3 n, float reach, float& h, V3& facing) const {
        const float unit_ = 1.0f / R_, most = reach * R_ / 1024; const auto meet = [&](float from, float& to) { V3 a; const V3 o = p + n * from; if (!middle(o, n, a, facing)) return false; to = from + std::clamp(dot(a - o, facing) / std::max(0.3f, dot(n, facing)), -6 * unit_, 6 * unit_); return true; };
        bool found = false; for (int k = 0; !found && k * 3 <= most; k++) for (int side : {1, -1}) if ((k || side > 0) && meet(side * k * 3 * unit_, h)) { found = true; break; } if (!found) return false; for (int again = 0; again < 2; again++) { float to; const V3 was = facing; if (!meet(h, to)) { facing = was; break; } h = to; } return std::fabs(h) <= (most + 6) * unit_;
    }
    float step() const { return 1.0f / R_; }
    // For open(): the skin's cells, and ever coarser ones that hold any of them.
    void light() {
        rough_.assign(6, {}); wide_.assign(6, 0); for (int l = 1; l < 6; l++) { wide_[l] = (R_ >> l) + 1; rough_[l].assign((size_t(wide_[l]) * wide_[l] * wide_[l] + 63) / 64, 0); }
        for (int x = 0; x < R_; x++) for (int y = 0; y < R_; y++) for (size_t w = 0; w < skin_.W; w++) for (uint64_t b = skin_.bit[(size_t(x) * R_ + y) * skin_.W + w]; b; b &= b - 1) { const int z = int(w * 64) + __builtin_ctzll(b); for (int l = 1; l < 6; l++) { const size_t i = (size_t(x >> l) * wide_[l] + (y >> l)) * wide_[l] + (z >> l); rough_[l][i / 64] |= uint64_t(1) << (i & 63); } }
        ways_.clear(); for (int i = 0; i < 128; i++) { const float z = 1 - (2 * i + 1) / 128.0f, a = 2.39996323f * i, r = std::sqrt(1 - z * z); ways_.push_back({r * std::cos(a), r * std::sin(a), z}); }
    }
    // The part of the light from all around that reaches a point of the skin: 1 in the open. What is in the way counts less the farther it is, and not at all from a quarter of the box on. Needs light().
    float open(V3 p, V3 n) const {
        const V3 g{(p.x + 0.5f) * R_ + n.x * 1.5f, (p.y + 0.5f) * R_ + n.y * 1.5f, (p.z + 0.5f) * R_ + n.z * 1.5f}; const float far = 0.25f * R_; float all = 0, dark = 0;
        for (const V3& d : ways_) { const float c = dot(d, n); if (c < 0.05f) continue; all += c; for (float t = 2; t < far;) { int l = 0; while (l < 5 && t >= float(16 << l)) l++; const int x = int(g.x + d.x * t), y = int(g.y + d.y * t), z = int(g.z + d.z * t); if (std::min({g.x + d.x * t, g.y + d.y * t, g.z + d.z * t}) < 0 || std::max({x, y, z}) >= R_) break;
            bool hit; if (!l) hit = skin_.bit[(size_t(x) * R_ + y) * skin_.W + z / 64] >> (z & 63) & 1; else { const size_t i = (size_t(x >> l) * wide_[l] + (y >> l)) * wide_[l] + (z >> l); hit = rough_[l][i / 64] >> (i & 63) & 1; } if (hit) { dark += c * (1 - t / far); break; } t += l ? float(1 << l) : 0.8f; } }
        return all > 0 ? 1 - dark / all : 1;
    }
    // What the voxels around p say: colour 0-2, metal 3, roughness 4.
    bool sample(V3 p, float* out) const {
        const float g[3] = {(p.x + 0.5f) * R_ - 0.5f, (p.y + 0.5f) * R_ - 0.5f, (p.z + 0.5f) * R_ - 0.5f}; int b[3]; float f[3]; for (int i = 0; i < 3; i++) { b[i] = int(std::floor(g[i])); f[i] = g[i] - b[i]; } float sum = 0; for (int k = 0; k < 5; k++) out[k] = 0;
        const auto add = [&](int x, int y, int z, float w) { const int i = have_.find(x, y, z); if (i < 0 || gone_[i] || w <= 0) return; sum += w; for (int k = 0; k < 5; k++) out[k] += w * std::clamp(s_.colour[size_t(i) * 6 + k] * 0.5f + 0.5f, 0.0f, 1.0f); };
        for (int c = 0; c < 8; c++) add(b[0] + (c & 1), b[1] + (c >> 1 & 1), b[2] + (c >> 2), (c & 1 ? f[0] : 1 - f[0]) * (c & 2 ? f[1] : 1 - f[1]) * (c & 4 ? f[2] : 1 - f[2]));
        for (int r = 1; r <= 6 && sum < 1e-3f; r++) for (int x = -r; x <= r; x++) for (int y = -r; y <= r; y++) for (int z = -r; z <= r; z++) if (std::max({std::abs(x), std::abs(y), std::abs(z)}) == r) add(b[0] + x, b[1] + y, b[2] + z, 1.0f / (x * x + y * y + z * z));
        if (sum < 1e-6f) return false; for (int k = 0; k < 5; k++) out[k] /= sum; return true;
    }
private:
    std::vector<std::vector<uint64_t>> rough_; std::vector<int> wide_; std::vector<V3> ways_;
    // The middle of the skin near p that faces about like n, and how it faces there.
    bool middle(V3 p, V3 n, V3& at, V3& facing) const {
        const V3 g{(p.x + 0.5f) * R_, (p.y + 0.5f) * R_, (p.z + 0.5f) * R_}; const int c[3] = {int(std::floor(g.x)), int(std::floor(g.y)), int(std::floor(g.z))}; float sum = 0; V3 a{}, f{};
        for (int r = 1; r <= 4 && sum < 1e-4f; r++) { const float narrow = r == 1 ? 1.6f : 0.8f / r; for (int x = -r; x <= r; x++) for (int y = -r; y <= r; y++) for (int z = -r; z <= r; z++) { const int i = skin_.find(c[0] + x, c[1] + y, c[2] + z); if (i < 0) continue; const float d = dot(skin_normal_[i], n); if (d < 0.1f) continue; const V3 e = (skin_at_[i] - p) * float(R_); const float w = std::exp(-narrow * dot(e, e)) * std::min(1.0f, d * 3); sum += w; a = a + skin_at_[i] * w; f = f + skin_normal_[i] * w; } }
        if (sum < 1e-12f) return false; at = a * (1 / sum); facing = unit(f); return true;
    }
    V3 corner(int i) const { const Spot p = s_.at.at(i); const float* h = &s_.shape[size_t(i) * 7]; const auto g = [&](int k) { return 2 / (1 + std::exp(-h[k])) - 0.5f; }; return {(p.x + g(0)) / R_ - 0.5f, (p.y + g(1)) / R_ - 0.5f, (p.z + g(2)) / R_ - 0.5f}; }
    static V3 on_triangle(V3 p, V3 a, V3 b, V3 c) {  // the nearest point of a triangle, by the region p lies in
        const V3 ab = b - a, ac = c - a, ap = p - a; const float d1 = dot(ab, ap), d2 = dot(ac, ap); if (d1 <= 0 && d2 <= 0) return a; const V3 bp = p - b; const float d3 = dot(ab, bp), d4 = dot(ac, bp); if (d3 >= 0 && d4 <= d3) return b; const V3 cp = p - c; const float d5 = dot(ab, cp), d6 = dot(ac, cp); if (d6 >= 0 && d5 <= d6) return c;
        const float vc = d1 * d4 - d3 * d2; if (vc <= 0 && d1 >= 0 && d3 <= 0) return a + ab * (d1 / (d1 - d3 + 1e-30f)); const float vb = d5 * d2 - d1 * d6; if (vb <= 0 && d2 >= 0 && d6 <= 0) return a + ac * (d2 / (d2 - d6 + 1e-30f)); const float va = d3 * d6 - d5 * d4; if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) return b + (c - b) * ((d4 - d3) / (d4 - d3 + d5 - d6 + 1e-30f)); const float n = 1 / (va + vb + vc + 1e-30f); return a + ab * (vb * n) + ac * (vc * n);
    }
    // The nearest point of the squares that voxel (x, y, z) marks, if nearer than d (squared) so far.
    void nearest(int x, int y, int z, V3 p, V3& best, float& d) const {
        static const int o[3][4][3] = {{{0, 0, 0}, {0, 0, 1}, {0, 1, 1}, {0, 1, 0}}, {{0, 0, 0}, {1, 0, 0}, {1, 0, 1}, {0, 0, 1}}, {{0, 0, 0}, {0, 1, 0}, {1, 1, 0}, {1, 0, 0}}}; const int i = have_.find(x, y, z); if (i < 0 || gone_[i]) return; const float* h = &s_.shape[size_t(i) * 7 + 3];
        for (int a = 0; a < 3; a++) { if (!(h[a] > 0)) continue; V3 v[4]; float w[4]; bool all = true; for (int j = 0; j < 4 && all; j++) { const int k = have_.find(x + o[a][j][0], y + o[a][j][1], z + o[a][j][2]); all = k >= 0 && !gone_[k]; if (all) { v[j] = corner(k); w[j] = std::log1p(std::exp(std::min(s_.shape[size_t(k) * 7 + 6], 30.0f))); } } if (!all) continue; const bool one = w[0] * w[2] > w[1] * w[3];
            for (const V3& q : {one ? on_triangle(p, v[0], v[1], v[2]) : on_triangle(p, v[0], v[1], v[3]), one ? on_triangle(p, v[0], v[2], v[3]) : on_triangle(p, v[3], v[1], v[2])}) { const V3 e = p - q; const float l = dot(e, e); if (l < d) { d = l; best = q; } } }
    }
    // Every set point also sets its six neighbours, but none of `none`.
    static std::vector<uint64_t> wider(const std::vector<uint64_t>& o, const std::vector<uint64_t>* none, int N, size_t W) { const size_t P = size_t(N) * W; std::vector<uint64_t> to(o.size()); spread(N, [&](size_t x) { for (size_t i = 0; i < P; i++) { const size_t k = x * P + i; uint64_t v = o[k] | o[k] << 1 | o[k] >> 1 | (i % W ? o[k - 1] >> 63 : 0) | ((i + 1) % W ? o[k + 1] << 63 : 0); if (x) v |= o[k - P]; if (x + 1 < size_t(N)) v |= o[k + P]; if (i >= W) v |= o[k - W]; if (i + W < P) v |= o[k + W]; to[k] = none ? v & ~(*none)[k] : v; } }); return to; }
    // The points that air reaches from the grid's rim, if gaps of about 2 * seal steps count as closed. Then air also flows into every narrow place, only not into the room that was shut off.
    static std::vector<uint64_t> outside(const std::vector<uint64_t>& solid, int N, size_t W, int seal) {
        const size_t P = size_t(N) * W; std::vector<uint64_t> air(size_t(N) * P, 0); for (int x = 0; x < N; x++) for (int y = 0; y < N; y++) { uint64_t* a = &air[x * P + y * W]; const bool rim = x == 0 || y == 0 || x == N - 1 || y == N - 1; for (int z = 0; z < N; z += rim || z == N - 1 ? 1 : N - 1) a[z / 64] |= uint64_t(1) << (z & 63); a[W - 1] |= N % 64 ? ~uint64_t(0) << N % 64 : 0; }
        if (!seal) { fill(air, solid, N, W); return air; } auto shut = solid; for (int r = 0; r < seal; r++) shut = wider(shut, nullptr, N, W); fill(air, shut, N, W);
        std::vector<uint64_t> in(air.size()); for (size_t i = 0; i < in.size(); i++) in[i] = ~air[i] & ~shut[i];
        for (int r = 0; r < seal; r++) air = wider(air, &solid, N, W);  // back to the walls, and as far into the closed gaps
        for (size_t i = 0; i < in.size(); i++) shut[i] = air[i] | solid[i]; for (int r = 0; r < 2 * seal; r++) in = wider(in, &shut, N, W); for (size_t i = 0; i < in.size(); i++) in[i] |= solid[i]; fill(air, in, N, W); return air;
    }
    // Lets air spread from point to point, but not into shut ones, a whole word of 64 points at a time.
    static void fill(std::vector<uint64_t>& air, const std::vector<uint64_t>& shut, int N, size_t W) {
        const size_t P = size_t(N) * W; const auto row = [&](size_t k) { bool any = false; uint64_t carry = 0; for (size_t w = 0; w < W; w++) { const uint64_t open = ~shut[k + w]; uint64_t v = air[k + w] | (carry & open); for (;;) { const uint64_t n = v | (v << 1 & open); if (n == v) break; v = n; } any |= v != air[k + w]; air[k + w] = v; carry = v >> 63; }
            carry = 0; for (size_t w = W; w-- > 0;) { const uint64_t open = ~shut[k + w]; uint64_t v = air[k + w] | (carry & open); for (;;) { const uint64_t n = v | (v >> 1 & open); if (n == v) break; v = n; } any |= v != air[k + w]; air[k + w] = v; carry = v << 63; } return any; };
        const auto step = [&](size_t to, size_t from) { bool any = false; for (size_t i = 0; i < W; i++) { const uint64_t v = air[from + i] & ~air[to + i] & ~shut[to + i]; if (v) { air[to + i] |= v; any = true; } } return any; };
        for (std::atomic<bool> any{true}; any;) { any = false; spread(N, [&](size_t x) { bool c = false; for (bool d = true; d; c |= d) { d = false; for (int y = 0; y < N; y++) { const size_t k = x * P + y * W; if (y) d |= step(k, k - W); d |= row(k); } for (int y = N - 2; y >= 0; y--) { const size_t k = x * P + y * W; if (step(k, k + W)) { d = true; row(k); } } } if (c) any = true; });
            spread(N, [&](size_t y) { bool c = false; for (int x = 1; x < N; x++) c |= step(x * P + y * W, (x - 1) * P + y * W); for (int x = N - 2; x >= 0; x--) c |= step(x * P + y * W, (x + 1) * P + y * W); if (c) any = true; }); }
    }
    std::vector<V3> skin_at_, skin_normal_; Cells skin_{1}; const Solid& s_; int R_; Cells have_; std::vector<uint8_t> gone_;
};

// ---- Fewer triangles.
// How far a point is from a set of planes, squared and weighted by their area: x'Ax + 2 b'x + c, with x counted from the corner it belongs to, so that floats are exact enough.
struct Quadric { float xx = 0, xy = 0, xz = 0, yy = 0, yz = 0, zz = 0, bx = 0, by = 0, bz = 0, c = 0;
    void plane(V3 n, float d, float w) { xx += w * n.x * n.x; xy += w * n.x * n.y; xz += w * n.x * n.z; yy += w * n.y * n.y; yz += w * n.y * n.z; zz += w * n.z * n.z; bx += w * n.x * d; by += w * n.y * d; bz += w * n.z * d; c += w * d * d; }
    V3 times(V3 v) const { return {xx * v.x + xy * v.y + xz * v.z, xy * v.x + yy * v.y + yz * v.z, xz * v.x + yz * v.y + zz * v.z}; }
    Quadric moved(V3 d) const { Quadric q = *this; const V3 a = times(d), b{bx, by, bz}; q.bx += a.x; q.by += a.y; q.bz += a.z; q.c += 2 * dot(b, d) + dot(d, a); return q; }  // the same, counted from a place that is d further
    void add(const Quadric& o) { xx += o.xx; xy += o.xy; xz += o.xz; yy += o.yy; yz += o.yz; zz += o.zz; bx += o.bx; by += o.by; bz += o.bz; c += o.c; }
    float at(V3 v) const { return std::max(0.0f, dot(v, times(v)) + 2 * (bx * v.x + by * v.y + bz * v.z) + c); } };

class Reducer {
public:
    // Collapses edges until `want` triangles are left, or nothing more can go. go(done) may say no.
    static bool run(Shell& m, size_t want, const std::function<bool(float)>& go = {}) {
        const size_t V = m.at.size(), first = m.tri.size(); std::vector<V3>& at = m.at; std::vector<Tri>& tri = m.tri; std::vector<Quadric> q(V); std::vector<int> start, list; const float tiny = 1e-3f;
        const auto around = [&] { start.assign(V + 1, 0); std::vector<std::atomic<int>> n(V); in_parts(tri.size(), 65536, [&](size_t a, size_t b) { for (size_t i = a; i < b; i++) for (int v : tri[i]) n[v].fetch_add(1, std::memory_order_relaxed); }); int sum = 0; for (size_t i = 0; i < V; i++) { start[i] = sum; sum += n[i].load(std::memory_order_relaxed); n[i].store(start[i], std::memory_order_relaxed); } start[V] = sum; list.resize(sum);
            in_parts(tri.size(), 65536, [&](size_t a, size_t b) { for (size_t i = a; i < b; i++) for (int v : tri[i]) list[n[v].fetch_add(1, std::memory_order_relaxed)] = int(i); }); in_parts(V, 65536, [&](size_t a, size_t b) { for (size_t i = a; i < b; i++) std::sort(list.begin() + start[i], list.begin() + start[i + 1]); }); }; around();
        in_parts(V, 16384, [&](size_t a, size_t b) { for (size_t v = a; v < b; v++) for (int k = start[v]; k < start[v + 1]; k++) { const Tri& t = tri[list[k]]; const V3 c = cross(at[t[1]] - at[t[0]], at[t[2]] - at[t[0]]); const float l = std::sqrt(dot(c, c)); if (l < 1e-20f) continue; const V3 n = c * (1 / l); q[v].plane(n, dot(n, at[v] - at[t[0]]), l); } });
        double all_area = 0; for (auto& t : tri) { const V3 c = cross(at[t[1]] - at[t[0]], at[t[2]] - at[t[0]]); all_area += 0.5 * std::sqrt(dot(c, c)); } const float small = float(2.3 * all_area / std::max<size_t>(want, 1));  // the squared side of a finished triangle: tunnels and bridges thinner than that may vanish
        struct Pick { float cost; int mate; V3 at; }; std::vector<Pick> pick(V, {INFINITY, -1, {}}); std::vector<uint8_t> stale(V, 1); std::vector<uint64_t> key(V), lock; bool all_of_them = false;
        const auto choose = [&](int v) { Pick best{INFINITY, -1, {}}; int near[64], n = 0; for (int k = start[v]; k < start[v + 1]; k++) for (int u : tri[list[k]]) if (u != v && n < 64) { bool have = false; for (int j = 0; j < n; j++) have |= near[j] == u; if (!have) near[n++] = u; } if (start[v + 1] - start[v] > 60) return best;
            Pick all[64]; for (int j = 0; j < n; j++) { const int a = std::min(v, near[j]), b = std::max(v, near[j]); const V3 mid = (at[a] + at[b]) * 0.5f, e = at[b] - at[a]; const float len = dot(e, e); Quadric s = q[a].moved(mid - at[a]); s.add(q[b].moved(mid - at[b])); const float w = tiny * (s.xx + s.yy + s.zz) + 1e-20f;  // pulls weakly to the middle, where the planes leave it open
                const float A = s.xx + w, D = s.yy + w, F = s.zz + w, c0 = D * F - s.yz * s.yz, c1 = s.xz * s.yz - s.xy * F, c2 = s.xy * s.yz - s.xz * D, det = A * c0 + s.xy * c1 + s.xz * c2; V3 x{0, 0, 0}; if (std::fabs(det) > 1e-30f) { const float i = -1 / det; x = {i * (c0 * s.bx + c1 * s.by + c2 * s.bz), i * (c1 * s.bx + (A * F - s.xz * s.xz) * s.by + (s.xy * s.xz - A * s.yz) * s.bz), i * (c2 * s.bx + (s.xy * s.xz - A * s.yz) * s.by + (A * D - s.xy * s.xy) * s.bz)}; }
                if (!(dot(x, x) < len)) { x = {0, 0, 0}; for (const V3 y : {e * -0.5f, e * 0.5f}) if (s.at(y) < s.at(x)) x = y; } all[j] = {std::max(0.0f, s.at(x)) + 1e-7f * len * (s.xx + s.yy + s.zz) + 1e-16f * len, near[j], mid + x}; }  // never below 0, as rounding would have it on flat walls: the keys sort by the bits
            for (;;) { int j = -1; for (int k = 0; k < n; k++) if (all[k].mate >= 0 && (j < 0 || order(v, all[k].mate, all[k].cost) < order(v, all[j].mate, all[j].cost))) j = k; if (j < 0) break; if (fits(v, all[j].mate, all[j].at, small, at, tri, start, list)) return all[j]; all[j].mate = -1; } return best; };
        while (tri.size() > want) {
            in_parts(V, 4096, [&](size_t a, size_t b) { for (size_t v = a; v < b; v++) { if (stale[v]) { pick[v] = start[v] == start[v + 1] ? Pick{INFINITY, -1, {}} : choose(int(v)); stale[v] = 0; } const Pick& p = pick[v]; if (p.mate < 0) { key[v] = ~uint64_t(0); continue; } key[v] = order(int(v), p.mate, p.cost); } });
            // Of the edges that could go, only the cheaper ones go now, so that the order stays about right.
            std::vector<float> some; for (size_t v = 0; v < V; v += 1 + V / 200000) if (pick[v].mate >= 0) some.push_back(pick[v].cost); if (some.empty()) break; const double left = double(tri.size() - want) / tri.size(); const size_t cut = size_t((some.size() - 1) * std::min(0.5, left * 4 + 0.02)); std::nth_element(some.begin(), some.begin() + cut, some.end()); const float most = all_of_them ? INFINITY : some[cut];
            lock.resize(tri.size()); in_parts(tri.size(), 65536, [&](size_t a, size_t b) { for (size_t i = a; i < b; i++) lock[i] = std::min({key[tri[i][0]], key[tri[i][1]], key[tri[i][2]]}); });
            std::vector<uint8_t> go_now(V, 0); std::atomic<size_t> count{0}; const size_t most_now = (tri.size() - want + 1) / 2;
            // A verdict can go out of date through changes two steps away. It shows when one wants the other, who has nothing better but does not want it back: then both look again.
            in_parts(V, 16384, [&](size_t a, size_t b) { for (size_t v = a; v < b; v++) { const int u = pick[v].mate; if (u >= 0 && key[u] > key[v]) for (int w : {int(v), u}) std::atomic_ref<uint8_t>(stale[w]).store(1, std::memory_order_relaxed); } });
            in_parts(V, 16384, [&](size_t a, size_t b) { for (size_t v = a; v < b; v++) { const int u = pick[v].mate; if (u <= int(v) || key[u] != key[v] || pick[u].mate != int(v) || pick[v].cost > most) continue; bool mine = true; for (int w : {int(v), u}) for (int k = start[w]; k < start[w + 1] && mine; k++) mine = lock[list[k]] == key[v]; if (mine && count.fetch_add(1, std::memory_order_relaxed) < most_now) go_now[v] = 1; } });
            in_parts(V, 16384, [&](size_t a, size_t b) { for (size_t s = a; s < b; s++) if (go_now[s]) { const int v = int(s), u = pick[v].mate; const V3 p = pick[v].at; Quadric n = q[v].moved(p - at[v]); n.add(q[u].moved(p - at[u])); q[v] = n; at[v] = p; for (int k = start[v]; k < start[v + 1]; k++) for (int w : tri[list[k]]) std::atomic_ref<uint8_t>(stale[w]).store(1, std::memory_order_relaxed); for (int k = start[u]; k < start[u + 1]; k++) { Tri& t = tri[list[k]]; for (int& w : t) { std::atomic_ref<uint8_t>(stale[w]).store(1, std::memory_order_relaxed); if (w == u) w = v; } } } });
            const size_t before = tri.size(); tri.erase(std::remove_if(tri.begin(), tri.end(), [](const Tri& t) { return t[0] == t[1] || t[1] == t[2] || t[0] == t[2]; }), tri.end()); around();
            // Where a tunnel or a bridge closed, two triangles lie back to back: both go.
            { std::atomic<bool> any{false}; std::vector<uint8_t> out(tri.size(), 0); const auto like = [](const Tri& a, const Tri& b) { for (int k = 0; k < 3; k++) if (a[0] == b[k]) { if (a[1] == b[(k + 1) % 3] && a[2] == b[(k + 2) % 3]) return 1; if (a[2] == b[(k + 1) % 3] && a[1] == b[(k + 2) % 3]) return -1; } return 0; };
                in_parts(tri.size(), 16384, [&](size_t a, size_t b) { for (size_t i = a; i < b; i++) { const Tri& t = tri[i]; const int v = t[0]; if (!stale[v]) continue; int before = 0, against = 0; for (int k = start[v]; k < start[v + 1]; k++) { const int o = list[k]; const int w = like(t, tri[o]); if (w > 0 && size_t(o) < i) before++; if (w < 0) against++; } if (before < against) { out[i] = 1; any = true; } } });
                if (any) { size_t n = 0; for (size_t i = 0; i < tri.size(); i++) { if (out[i]) { for (int w : tri[i]) stale[w] = 1; continue; } tri[n++] = tri[i]; } tri.resize(n); around(); } }
            if (go && !go(float(std::log(double(first) / tri.size()) / std::log(double(first) / std::max<size_t>(want, 1))))) return false; if (tri.size() == before) { if (all_of_them) break; all_of_them = true; } else all_of_them = false; }
        std::vector<int> to(V, -1); int n = 0; for (auto& t : tri) for (int& v : t) { if (to[v] < 0) to[v] = n++; } std::vector<V3> o(n); for (size_t v = 0; v < V; v++) if (to[v] >= 0) o[to[v]] = at[v]; for (auto& t : tri) for (int& v : t) v = to[v]; at = std::move(o); return true;
    }
private:
    // The order in which edges go: by cost, and by chance where costs are equal, as on flat walls. Both ends must see the same order, or they wait for each other for good.
    static uint64_t order(int v, int u, float cost) { uint32_t c; std::memcpy(&c, &cost, 4); const uint32_t lo = uint32_t(std::min(v, u)), hi = uint32_t(std::max(v, u)); return uint64_t(c) << 32 | uint32_t(lo * 2654435761u ^ hi * 40503u); }
    // Whether v and u may become one corner at p: they share exactly two neighbours, unless they are very near, and no triangle around them turns over or becomes a needle.
    static bool fits(int v, int u, V3 p, float small, const std::vector<V3>& at, const std::vector<Tri>& tri, const std::vector<int>& start, const std::vector<int>& list) {
        if (start[v + 1] - start[v] > 60 || start[u + 1] - start[u] > 60) return false; if (v > u) std::swap(v, u);  // both ask the same question, or a pair that only one of them wants blocks its surroundings for good
        int shared = 0, a[64], n = 0, both = 0; for (int k = start[v]; k < start[v + 1]; k++) for (int w : tri[list[k]]) { if (w == u) shared++; if (w != v && w != u && n < 64) { bool have = false; for (int j = 0; j < n; j++) have |= a[j] == w; if (!have) a[n++] = w; } } int seen[64], m = 0; for (int k = start[u]; k < start[u + 1]; k++) for (int w : tri[list[k]]) if (w != v && w != u && m < 64) { bool have = false; for (int j = 0; j < m; j++) have |= seen[j] == w; if (!have) { seen[m++] = w; for (int j = 0; j < n; j++) both += a[j] == w; } } if (n + m - both > 40) return false; if (both > shared || shared > 2) { const V3 e = at[v] - at[u]; if (dot(e, e) > small) return false; }
        // Slivers face anywhere; they are measured against how the whole neighbourhood faces.
        V3 whole{0, 0, 0}; for (int w : {v, u}) for (int k = start[w]; k < start[w + 1]; k++) { const Tri& t = tri[list[k]]; whole = whole + cross(at[t[1]] - at[t[0]], at[t[2]] - at[t[0]]); } const float size = dot(whole, whole);
        for (int w : {v, u}) for (int k = start[w]; k < start[w + 1]; k++) { const Tri& t = tri[list[k]]; const int other = w == v ? u : v; if (t[0] == other || t[1] == other || t[2] == other) continue; V3 c[3], o[3]; for (int j = 0; j < 3; j++) { o[j] = at[t[j]]; c[j] = t[j] == w ? p : o[j]; } const V3 x = cross(o[1] - o[0], o[2] - o[0]), y = cross(c[1] - c[0], c[2] - c[0]); const float lx = dot(x, x), ly = dot(y, y);
            const V3 e0 = c[1] - c[0], e1 = c[2] - c[1], e2 = c[0] - c[2]; const float longest = dot(e0, e0) + dot(e1, e1) + dot(e2, e2); const V3 f0 = o[1] - o[0], f1 = o[2] - o[1], f2 = o[0] - o[2]; const float was = std::sqrt(lx) / (dot(f0, f0) + dot(f1, f1) + dot(f2, f2) + 1e-30f); if (lx < 0.0004f * size || was < 0.05f) { if (ly > 4 * lx && dot(y, whole) < -0.3f * std::sqrt(ly * size)) return false; continue; } if (dot(x, y) < 0.25f * std::sqrt(lx * ly) || ly == 0) return false; if (std::sqrt(ly) / longest < std::min(0.02f, was * 0.5f)) return false; }
        return true;
    }
};
// Leaves out loose crumbs: parts with less than `least` of all triangles.
inline void drop_crumbs(Shell& m, double least) {
    std::vector<int> up(m.at.size()); std::iota(up.begin(), up.end(), 0); const auto root = [&](int v) { while (up[v] != v) v = up[v] = up[up[v]]; return v; }; for (auto& t : m.tri) { const int a = root(t[0]); up[root(t[1])] = a; up[root(t[2])] = a; } std::vector<int> n(m.at.size(), 0); for (auto& t : m.tri) n[root(t[0])]++; const double few = least * m.tri.size(); m.tri.erase(std::remove_if(m.tri.begin(), m.tri.end(), [&](const Tri& t) { return n[root(t[0])] < few; }), m.tri.end());
}

// ---- Laid flat, and painted.
class Painter3D {
public:
    // false from go() stops, with an empty model.
    static Model run(const Shell& m, Mesher& fine, int size, const std::function<bool(float)>& go = {}) {
        Painter3D p{m}; p.group(); if (go && !go(0.2f)) return {}; p.flatten(size); p.pack(size); if (go && !go(0.4f)) return {}; return p.bake(fine, size, go);
    }
private:
    struct Chart { V3 n, u, v; std::vector<int> face; float left = 0, top = 0; int w = 0, h = 0, x = 0, y = 0; std::vector<int> high, low; };  // v points down in the picture; high and low: the first and last row used in each column
    const Shell& m_; std::vector<Chart> charts_; float scale_ = 1;
    explicit Painter3D(const Shell& m) : m_(m) {}
    static constexpr float WIDEST = 1.13f;  // how far a chart's triangles may face away from its middle: 65 degrees
    static constexpr int GAP = 2;
    // Neighbours are joined, those first that face most alike, as long as all that a group holds can be seen from one side.
    void group() {
        const int F = int(m_.tri.size()); std::vector<V3> sum(F); std::vector<float> half(F); std::vector<int> up(F); std::iota(up.begin(), up.end(), 0); const auto root = [&](int f) { while (up[f] != f) f = up[f] = up[up[f]]; return f; };
        for (int f = 0; f < F; f++) { const Tri& t = m_.tri[f]; const V3 e = m_.at[t[1]] - m_.at[t[0]], g = m_.at[t[2]] - m_.at[t[0]]; sum[f] = cross(e, g); const float l = std::sqrt(dot(sum[f], sum[f])); half[f] = l < 1e-3f * (dot(e, e) + dot(g, g)) ? -1.0f : 0.0f; if (half[f] < 0) sum[f] = sum[f] * 1e-3f; }  // below 0: a sliver, which faces nowhere in particular
        const auto cost = [&](int a, int b) { if (half[a] < 0 || half[b] < 0) return std::max({half[a], half[b], 0.0f}); const V3 n = unit(sum[a] + sum[b]); const auto off = [&](int c) { return std::acos(std::clamp(dot(n, unit(sum[c])), -1.0f, 1.0f)) + half[c]; }; return std::max(off(a), off(b)); };
        struct Edge { uint64_t key; int face; }; std::vector<Edge> e; e.reserve(size_t(F) * 3); for (int f = 0; f < F; f++) for (int j = 0; j < 3; j++) { const uint64_t a = uint32_t(m_.tri[f][j]), b = uint32_t(m_.tri[f][(j + 1) % 3]); e.push_back({std::min(a, b) << 32 | std::max(a, b), f}); } std::sort(e.begin(), e.end(), [](const Edge& a, const Edge& b) { return a.key < b.key || (a.key == b.key && a.face < b.face); });
        struct Join { float cost; int a, b; bool operator<(const Join& o) const { return cost > o.cost; } }; std::vector<Join> all; for (size_t i = 0; i < e.size();) { size_t j = i; while (j < e.size() && e[j].key == e[i].key) j++; if (j - i == 2) { all.push_back({cost(e[i].face, e[i + 1].face), e[i].face, e[i + 1].face}); beside_.push_back({e[i].face, e[i + 1].face}); } i = j; }
        std::priority_queue<Join> q(std::less<Join>(), std::move(all)); while (!q.empty()) { Join j = q.top(); q.pop(); if (j.cost > WIDEST) break; j.a = root(j.a); j.b = root(j.b); if (j.a == j.b) continue; const float c = cost(j.a, j.b); if (c > j.cost + 1e-4f) { j.cost = c; q.push(j); continue; } up[j.b] = j.a; half[j.a] = half[j.a] < 0 && half[j.b] < 0 ? -1.0f : c; sum[j.a] = sum[j.a] + sum[j.b]; }
        std::vector<int> id(F, -1); for (int f = 0; f < F; f++) { const int a = root(f); if (id[a] < 0) { id[a] = int(charts_.size()); charts_.push_back({unit(sum[a])}); } charts_[id[a]].face.push_back(f); }
        near_.assign(F, {-1, -1, -1}); for (auto& b : beside_) for (int k = 0; k < 2; k++) for (int& n : near_[b[k]]) if (n < 0) { n = b[1 - k]; break; } std::vector<std::array<int, 2>>().swap(beside_);
    }
    std::vector<std::array<int, 2>> beside_; std::vector<std::array<int, 3>> near_;
    std::array<float, 2> flat(const Chart& c, int v) const { return {dot(m_.at[v], c.u) * scale_ - c.left, dot(m_.at[v], c.v) * scale_ - c.top}; }
    // Calls f(x, y, weights) for every point in the middle of a picture's dot that lies in the triangle; `more` widens it by about that many dots.
    template <class Fn> static void dots(const std::array<float, 2>* p, float more, Fn&& f) {
        float x0 = std::min({p[0][0], p[1][0], p[2][0]}) - more, x1 = std::max({p[0][0], p[1][0], p[2][0]}) + more, y0 = std::min({p[0][1], p[1][1], p[2][1]}) - more, y1 = std::max({p[0][1], p[1][1], p[2][1]}) + more; const float d = (p[1][0] - p[0][0]) * (p[2][1] - p[0][1]) - (p[1][1] - p[0][1]) * (p[2][0] - p[0][0]); if (std::fabs(d) < 1e-9f) return; float slack[3]; for (int k = 0; k < 3; k++) { const auto &a = p[(k + 1) % 3], &b = p[(k + 2) % 3]; slack[k] = more * std::hypot(b[0] - a[0], b[1] - a[1]) / std::fabs(d); }
        for (int y = int(std::ceil(y0 - 0.5f)); y + 0.5f <= y1; y++) for (int x = int(std::ceil(x0 - 0.5f)); x + 0.5f <= x1; x++) { const float X = x + 0.5f, Y = y + 0.5f; float w[3]; w[1] = ((X - p[0][0]) * (p[2][1] - p[0][1]) - (Y - p[0][1]) * (p[2][0] - p[0][0])) / d; w[2] = ((p[1][0] - p[0][0]) * (Y - p[0][1]) - (p[1][1] - p[0][1]) * (X - p[0][0])) / d; w[0] = 1 - w[1] - w[2]; if (w[0] >= -slack[0] && w[1] >= -slack[1] && w[2] >= -slack[2]) f(x, y, w); }
    }
    void frame(Chart& c) {  // turned so that it needs the least room, standing upright
        const V3 a = unit(cross(std::fabs(c.n.y) < 0.9f ? V3{0, 1, 0} : V3{1, 0, 0}, c.n)), b = cross(c.n, a); float least = 1e30f; for (int k = 0; k < 16; k++) { const float t = 1.5707963f * k / 16; const V3 u = a * std::cos(t) + b * std::sin(t), v = cross(u, c.n); float lo[2] = {1e30f, 1e30f}, hi[2] = {-1e30f, -1e30f}; for (int f : c.face) for (int i : m_.tri[f]) { const float x[2] = {dot(m_.at[i], u), dot(m_.at[i], v)}; for (int j = 0; j < 2; j++) { lo[j] = std::min(lo[j], x[j]); hi[j] = std::max(hi[j], x[j]); } } const float w = hi[0] - lo[0], h = hi[1] - lo[1], r = w * h; if (r < least) { least = r; if (h >= w) { c.u = u; c.v = v; } else { c.u = cross(c.n, u); c.v = u; } } } measure(c);
    }
    void measure(Chart& c) { float lo[2] = {1e30f, 1e30f}, hi[2] = {-1e30f, -1e30f}; for (int f : c.face) for (int i : m_.tri[f]) { const float x[2] = {dot(m_.at[i], c.u) * scale_, dot(m_.at[i], c.v) * scale_}; for (int j = 0; j < 2; j++) { lo[j] = std::min(lo[j], x[j]); hi[j] = std::max(hi[j], x[j]); } } c.left = lo[0] - GAP; c.top = lo[1] - GAP; c.w = int(std::ceil(hi[0] - lo[0])) + 2 * GAP; c.h = int(std::ceil(hi[1] - lo[1])) + 2 * GAP; }
    // Where a chart would lie over itself, what comes second becomes a chart of its own.
    void flatten(int size) {
        double area = 0; for (auto& c : charts_) for (int f : c.face) { const Tri& t = m_.tri[f]; area += 0.5 * std::max(0.0f, dot(c.n, cross(m_.at[t[1]] - m_.at[t[0]], m_.at[t[2]] - m_.at[t[0]]))); } scale_ = float(std::sqrt(0.8 * size * size / std::max(area, 1e-12)));
        std::vector<Chart> todo = std::move(charts_), done; std::vector<int> mine(m_.tri.size(), -1);
        while (!todo.empty()) { for (size_t i = 0; i < todo.size(); i++) for (int f : todo[i].face) mine[f] = int(i); std::vector<std::vector<Chart>> more(todo.size());
            spread(todo.size(), [&](size_t i) { Chart& c = todo[i]; frame(c); std::vector<int> owner(size_t(c.w) * c.h, -1), keep, out; std::vector<int> order{c.face[0]}; mine[c.face[0]] = -2; for (size_t k = 0; k < order.size(); k++) for (int n : near_[order[k]]) if (n >= 0 && mine[n] == int(i)) { mine[n] = -2; order.push_back(n); } for (int f : c.face) if (mine[f] == int(i)) { mine[f] = -2; order.push_back(f); }
                for (int f : order) { const Tri& t = m_.tri[f]; const std::array<float, 2> p[3] = {flat(c, t[0]), flat(c, t[1]), flat(c, t[2])}; bool over = false; dots(p, -0.02f, [&](int x, int y, const float*) { over |= owner[size_t(y) * c.w + x] >= 0; }); if (over) { out.push_back(f); continue; } keep.push_back(f); dots(p, -0.02f, [&](int x, int y, const float*) { owner[size_t(y) * c.w + x] = f; }); }
                if (out.empty()) return; c.face = keep; measure(c); for (int f : out) mine[f] = int(i); for (int f : out) if (mine[f] == int(i)) { Chart d{c.n}; d.face.push_back(f); mine[f] = -2; for (size_t k = 0; k < d.face.size(); k++) for (int n : near_[d.face[k]]) if (n >= 0 && mine[n] == int(i)) { mine[n] = -2; d.face.push_back(n); } more[i].push_back(std::move(d)); } });
            for (auto& c : todo) done.push_back(std::move(c)); todo.clear(); for (auto& m : more) for (auto& c : m) todo.push_back(std::move(c)); }
        charts_ = std::move(done);
    }
    // The tallest first, each let down from above where it leaves the least room under it.
    void pack(int size) {
        for (;; scale_ *= 0.96f) {
            spread(charts_.size(), [&](size_t i) { Chart& c = charts_[i]; measure(c); c.high.assign(c.w, c.h); c.low.assign(c.w, -1); for (int f : c.face) { const Tri& t = m_.tri[f]; std::array<float, 2> p[3] = {flat(c, t[0]), flat(c, t[1]), flat(c, t[2])}; for (int j = 0; j < 3; j++) { const auto &a = p[j], &b = p[(j + 1) % 3]; const int x0 = std::max(0, int(std::min(a[0], b[0])) - 1), x1 = std::min(c.w - 1, int(std::max(a[0], b[0])) + 1); for (int x = x0; x <= x1; x++) { float lo = std::min(a[1], b[1]), hi = std::max(a[1], b[1]); if (std::fabs(b[0] - a[0]) > 1e-6f) { const float g = (b[1] - a[1]) / (b[0] - a[0]), l = a[1] + g * (x - 1 - a[0]), r = a[1] + g * (x + 2 - a[0]); lo = std::max(lo, std::min(l, r)); hi = std::min(hi, std::max(l, r)); } c.high[x] = std::min(c.high[x], std::max(0, int(lo) - 1)); c.low[x] = std::max(c.low[x], std::min(c.h - 1, int(hi) + 1)); } } } });
            std::vector<int> order(charts_.size()); std::iota(order.begin(), order.end(), 0); std::sort(order.begin(), order.end(), [&](int a, int b) { return charts_[a].h != charts_[b].h ? charts_[a].h > charts_[b].h : a < b; }); std::vector<int> floor(size, 0); bool fits = true;
            for (int i : order) { Chart& c = charts_[i]; if (c.w > size || c.h > size) { fits = false; break; } int64_t best = INT64_MAX; for (int x = 0; x + c.w <= size; x++) { int y = 0; for (int k = 0; k < c.w; k++) if (c.low[k] >= 0) y = std::max(y, floor[x + k] - c.high[k]); if (y + c.h > size || int64_t(y + c.h) * 4 * c.w >= best) continue; int64_t waste = 0; for (int k = 0; k < c.w; k++) if (c.low[k] >= 0) waste += y + c.high[k] - floor[x + k]; const int64_t bad = waste + int64_t(y + c.h) * 4 * c.w; if (bad < best) { best = bad; c.x = x; c.y = y; } } if (best == INT64_MAX) { fits = false; break; } for (int k = 0; k < c.w; k++) if (c.low[k] >= 0) floor[c.x + k] = c.y + c.low[k] + 1; }
            if (fits) return; if (scale_ < 8) throw std::runtime_error("so many triangles do not fit on maps of this size: take larger maps or fewer triangles"); }
    }
    Model bake(Mesher& fine, int size, const std::function<bool(float)>& go) {
        Model o; o.size = size; o.charts = int(charts_.size()); const auto smooth = Mesher::normals(m_); std::vector<int> row(m_.at.size(), -1), owner(size_t(size) * size, -1);
        for (auto& c : charts_) { std::vector<int> touched; for (int f : c.face) { Tri t; for (int j = 0; j < 3; j++) { const int v = m_.tri[f][j]; if (row[v] < 0) { row[v] = int(o.at.size()); touched.push_back(v); const auto p = flat(c, v); o.at.push_back(m_.at[v]); o.normal.push_back(smooth[v]); const V3 u = unit(c.u - smooth[v] * dot(c.u, smooth[v])); o.tangent.push_back({u.x, u.y, u.z, 1}); o.uv.push_back({(p[0] + c.x) / size, (p[1] + c.y) / size}); } t[j] = row[v]; } o.tri.push_back(t); } for (int v : touched) row[v] = -1; }
        for (int pass = 0; pass < 2; pass++) for (size_t f = 0; f < o.tri.size(); f++) { std::array<float, 2> p[3]; for (int j = 0; j < 3; j++) p[j] = {o.uv[o.tri[f][j]][0] * size, o.uv[o.tri[f][j]][1] * size}; dots(p, pass ? 0.75f : 0.0f, [&](int x, int y, const float*) { if (x >= 0 && y >= 0 && x < size && y < size) { int& w = owner[size_t(y) * size + x]; if (w < 0) w = int(f); } }); }  // first what lies inside, then the rims
        const size_t P = owner.size(); o.colour.assign(P * 3, 0); o.metal_rough.assign(P * 2, 0); o.relief.assign(P * 3, 0); o.shade.assign(P, 255); o.height.assign(P, 32768); std::vector<float> high(P, 0); fine.light(); std::atomic<size_t> lost{0}, none{0}; std::atomic<bool> stop{false}; std::atomic<int> rows{0};
        spread(size, [&](size_t y) { if (stop) return; for (int x = 0; x < size; x++) { const size_t i = y * size + x; const int f = owner[i]; if (f < 0) continue; const Tri& t = o.tri[f]; std::array<float, 2> p[3]; for (int j = 0; j < 3; j++) p[j] = {o.uv[t[j]][0] * size, o.uv[t[j]][1] * size}; const float d = (p[1][0] - p[0][0]) * (p[2][1] - p[0][1]) - (p[1][1] - p[0][1]) * (p[2][0] - p[0][0]), X = x + 0.5f, Y = y + 0.5f; float w[3]; w[1] = std::clamp(((X - p[0][0]) * (p[2][1] - p[0][1]) - (Y - p[0][1]) * (p[2][0] - p[0][0])) / d, 0.0f, 1.0f); w[2] = std::clamp(((p[1][0] - p[0][0]) * (Y - p[0][1]) - (p[1][1] - p[0][1]) * (X - p[0][0])) / d, 0.0f, 1.0f - w[1]); w[0] = 1 - w[1] - w[2];
                const auto mix = [&](const std::vector<V3>& v) { return v[t[0]] * w[0] + v[t[1]] * w[1] + v[t[2]] * w[2]; }; const V3 at = mix(o.at), n = unit(mix(o.normal)); const V3 face = unit(cross(o.at[t[1]] - o.at[t[0]], o.at[t[2]] - o.at[t[0]])); V3 u{}; for (int j = 0; j < 3; j++) u = u + V3{o.tangent[t[j]][0], o.tangent[t[j]][1], o.tangent[t[j]][2]} * w[j]; u = unit(u - n * dot(u, n)); const V3 b = cross(n, u); V3 q = at, look = n; if (!fine.detail(at, face, q, look)) { lost++; float h; if (fine.height(at, face, 40, h, look)) q = at + face * h; else { look = n; none++; } } V3 spot = q, there = look; { float h; V3 f_; if (fine.height(at, n, 40, h, f_)) { high[i] = h; spot = at + n * h; there = f_; if (std::fabs(h) > fine.step() * 1.5f) { q = spot; look = f_; } } } o.shade[i] = uint8_t(std::clamp(fine.open(spot, there), 0.0f, 1.0f) * 255 + 0.5f);
                float c[5] = {0.5f, 0.5f, 0.5f, 0, 0.8f}; fine.sample(q, c); const auto byte = [](float v) { return uint8_t(std::clamp(v, 0.0f, 1.0f) * 255 + 0.5f); }; for (int k = 0; k < 3; k++) o.colour[i * 3 + k] = byte(c[k]); o.metal_rough[i * 2] = byte(c[3]); o.metal_rough[i * 2 + 1] = byte(c[4]); const float r[3] = {dot(look, u), dot(look, b), std::max(0.05f, dot(look, n))}; const float l = std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]); for (int k = 0; k < 3; k++) o.relief[i * 3 + k] = byte(r[k] / l * 0.5f + 0.5f); }
            if (++rows % 256 == 0 && go && !go(0.4f + 0.55f * rows / size)) stop = true; });
        if (stop) return {}; fill(o.colour, 3, owner, size); fill(o.metal_rough, 2, owner, size); fill(o.relief, 3, owner, size); fill(o.shade, 1, owner, size);
        { std::vector<float> a; for (size_t i = 0; i < P; i++) if (owner[i] >= 0) a.push_back(std::fabs(high[i])); if (!a.empty()) { auto k = a.begin() + ptrdiff_t(a.size() - 1 - a.size() / 2000); std::nth_element(a.begin(), k, a.end()); o.deep = std::max(1e-4f, *k); for (size_t i = 0; i < P; i++) o.height[i] = uint16_t(std::clamp(high[i] / o.deep, -1.0f, 1.0f) * 32767 + 32768.5f); } } fill(o.height, 1, owner, size);  // the farthest 1 in 2,000 are cut off
        o.lost = lost; o.none = none; size_t used = 0; for (int f : owner) used += f >= 0; o.filled = float(used) / P; return o;
    }
    // Between the charts: the mean of what is near, from ever coarser pictures, so that smaller versions of the picture show no seams.
    template <class T> static void fill(std::vector<T>& p, int C, const std::vector<int>& owner, int size) {
        struct Level { int n; std::vector<float> v; }; std::vector<Level> l; l.push_back({size, std::vector<float>(size_t(size) * size * (C + 1), 0)}); for (size_t i = 0; i < owner.size(); i++) if (owner[i] >= 0) { for (int k = 0; k < C; k++) l[0].v[i * (C + 1) + k] = p[i * C + k]; l[0].v[i * (C + 1) + C] = 1; }
        while (l.back().n > 1) { const Level& a = l.back(); Level b{a.n / 2, {}}; b.v.assign(size_t(b.n) * b.n * (C + 1), 0); spread(b.n, [&](size_t y) { for (int x = 0; x < b.n; x++) { float* o = &b.v[(y * b.n + x) * (C + 1)]; for (int j = 0; j < 4; j++) { const float* s = &a.v[((y * 2 + (j >> 1)) * a.n + x * 2 + (j & 1)) * (C + 1)]; if (s[C] > 0) { for (int k = 0; k <= C; k++) o[k] += s[k]; } } if (o[C] > 0) { for (int k = 0; k < C; k++) o[k] /= o[C]; o[C] = 1; } } }); l.push_back(std::move(b)); }
        for (size_t i = l.size() - 1; i-- > 0;) { Level& a = l[i]; const Level& b = l[i + 1]; spread(a.n, [&](size_t y) { for (int x = 0; x < a.n; x++) { float* o = &a.v[(y * a.n + x) * (C + 1)]; if (o[C] > 0) continue; const float* s = &b.v[(y / 2 * b.n + x / 2) * (C + 1)]; for (int k = 0; k < C; k++) o[k] = s[k]; o[C] = 1; } }); }
        for (size_t i = 0; i < owner.size(); i++) if (owner[i] < 0) for (int k = 0; k < C; k++) p[i * C + k] = T(l[0].v[i * (C + 1) + k] + 0.5f);
    }
};
// From voxels to the finished model. Empty if go() said no.
inline Model finish(const Solid& s, size_t triangles, int size, const std::function<bool(float)>& go = {}) {
    if (triangles < 500 || triangles > 2000000 || (size != 512 && size != 1024 && size != 2048 && size != 4096)) throw std::runtime_error("500 to 2,000,000 triangles and pictures of 512, 1024, 2048 or 4096 dots");
    const auto ask = [&](float f) { return !go || go(f); }; if (!ask(0)) return {}; Mesher m(s); Shell h = m.surface(-1, std::max(1, 8 * s.resolution / 1024)); if (h.tri.empty()) throw std::runtime_error("the pictures gave no surface"); if (!ask(0.45f)) return {}; drop_crumbs(h, 1e-4);
    if (!Reducer::run(h, triangles, [&](float f) { return ask(0.45f + 0.45f * std::clamp(f, 0.0f, 1.0f)); })) return {}; return Painter3D::run(h, m, size, [&](float f) { return ask(0.9f + 0.1f * f); });
}
// The model as one block of bytes, for serve/solids.py: corners, normals, tangents, places on the picture, triangles, then the pictures: colour, metal and roughness, relief, shade, height.
inline void write(std::ostream& o, const Model& m) { const auto put = [&](const auto& v) { o.write(reinterpret_cast<const char*>(v.data()), std::streamsize(v.size() * sizeof(v[0]))); }; put(m.at); put(m.normal); put(m.tangent); put(m.uv); put(m.tri); put(m.colour); put(m.metal_rough); put(m.relief); put(m.shade); put(m.height); }
inline std::string about(const Model& m) { return "\"corners\":" + std::to_string(m.at.size()) + ",\"triangles\":" + std::to_string(m.tri.size()) + ",\"size\":" + std::to_string(m.size) + ",\"charts\":" + std::to_string(m.charts) + ",\"deep\":" + std::to_string(m.deep); }
} // namespace b4a::pixal
