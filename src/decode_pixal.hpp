// The decoders behind Pixal3D: from the 16 x 16 x 16 latent to where something is, and from a latent per token to millions of fine voxels, each with its piece of surface or its
// colours. Every step splits a voxel into the 2 x 2 x 2 parts that the network says exist. The networks follow microsoft/TRELLIS.2 (MIT); the way of running them is our own:
// voxels stay sorted by place, so neighbours are found by walking along the list, and only parts that exist are ever computed.
#pragma once
#include <array>
#include "engine_pixal.hpp"

namespace b4a::pixal {
// Voxels sorted by x, then y, then z.
struct Voxels { std::vector<uint64_t> key; size_t size() const { return key.size(); }
    static uint64_t of(int x, int y, int z) { return uint64_t(x) << 40 | uint64_t(y) << 20 | uint64_t(z); }
    Spot at(size_t i) const { const uint64_t k = key[i]; return {int(k >> 40), int(k >> 20 & 0xfffff), int(k & 0xfffff)}; }
    static Voxels from(const std::vector<Spot>& s) { Voxels v; for (auto& p : s) v.key.push_back(of(p.x, p.y, p.z)); if (!std::is_sorted(v.key.begin(), v.key.end())) throw std::runtime_error("voxels out of order"); return v; } };
inline size_t up16(size_t n) { return (n + 15) / 16 * 16; }
// Rows of the 27 neighbours of voxels a .. b, counted from voxel lo on; what lies outside lo .. hi, or does not exist, is `none`. [place][up16(b - a)]
inline std::vector<int> neighbours(const Voxels& v, size_t a, size_t b, size_t lo, size_t hi, int none) {
    const size_t T = b - a, R = up16(T), PART = 65536; std::vector<int> o(27 * R, none); const size_t parts = (T + PART - 1) / PART;
    spread(27 * parts, [&](size_t j) { const int s = int(j / parts); const uint64_t d = Voxels::of(s / 9, s / 3 % 3, s % 3) - Voxels::of(1, 1, 1); const size_t i0 = a + j % parts * PART, i1 = std::min(b, i0 + PART); if (i0 >= i1) return;
        // A step below zero borrows from the next field and gives a key that no voxel has.
        const auto first = v.key.begin() + lo, last = v.key.begin() + hi; auto p = std::lower_bound(first, last, int64_t(v.key[i0] + d) < 0 ? 0 : v.key[i0] + d); int* to = &o[s * R];
        for (size_t i = i0; i < i1; i++) { const uint64_t k = v.key[i] + d; if (int64_t(k) < 0) continue; while (p != last && *p < k) ++p; if (p != last && *p == k) to[i - a] = int(p - first); } });
    return o;
}
struct Children { Voxels v; std::vector<int> parent, sub; };  // sub = x + 2 y + 4 z
inline Children split(const Voxels& v, const std::vector<uint8_t>& bits) {
    Children c; size_t n = 0; for (uint8_t b : bits) n += size_t(__builtin_popcount(b)); c.v.key.reserve(n); c.parent.reserve(n); c.sub.reserve(n); const size_t N = v.size();
    for (size_t a = 0; a < N;) { size_t b = a; while (b < N && v.key[b] >> 40 == v.key[a] >> 40) b++;  // one x
        for (int dx = 0; dx < 2; dx++) for (size_t c0 = a; c0 < b;) { size_t c1 = c0; while (c1 < b && v.key[c1] >> 20 == v.key[c0] >> 20) c1++;  // one y
            for (int dy = 0; dy < 2; dy++) for (size_t i = c0; i < c1; i++) for (int dz = 0; dz < 2; dz++) { const int s = dx + 2 * dy + 4 * dz; if (bits[i] >> s & 1) { const Spot p = v.at(i); c.v.key.push_back(Voxels::of(2 * p.x + dx, 2 * p.y + dy, 2 * p.z + dz)); c.parent.push_back(int(i)); c.sub.push_back(s); } }
            c0 = c1; }
        a = b; }
    return c;
}

class Decoder {
protected:
    struct Conv { half* w = nullptr; float* b = nullptr; int in = 0, out = 0; }; struct Norm { float *mul = nullptr, *add = nullptr; }; struct Line { half* w = nullptr; float* b = nullptr; int in = 0, out = 0; };
public:
    explicit Decoder(sycl::queue q, const std::string& path, const std::string& prefix) : q_(std::move(q)), mem_(q_), f_(path) { f_.prefix = prefix; }
    size_t vram() const { return most_; }
protected:
    // Weights in the file: [out][x][y][z][in] for voxels, [out][in][x][y][z] for full grids. order: which row of the file comes where.
    Conv conv(const std::string& n, bool full = false, const std::vector<int>& order = {}) {
        const auto& d = f_.at(n + ".weight").dims; if (d.size() != 5) throw std::runtime_error(n + " is no convolution"); const int N = int(d[0]), C = int(d[full ? 1 : 4]), CP = int(up16(C)), NP = (N + 31) / 32 * 32; const size_t K = size_t(27) * CP; auto w = f_.floats(n + ".weight"), b = f_.floats(n + ".bias"); if (w.size() != size_t(N) * 27 * C) throw std::runtime_error(n + " has an unexpected size");
        std::vector<float> p(K * NP, 0.0f), q(NP, 0.0f); spread(N, [&](size_t r) { const size_t from = order.empty() ? r : order[r]; q[r] = b[from]; const float* s = &w[from * 27 * C]; for (int k = 0; k < 27; k++) for (int c = 0; c < C; c++) p[r * K + k * CP + c] = full ? s[c * 27 + k] : s[k * C + c]; });
        const auto h = pack_half(p.data(), NP, K, false); half* at = mem_.dev<half>(h.size()); q_.memcpy(at, h.data(), h.size() * 2).wait_and_throw(); return {at, mem_.put<float>(q), CP, NP};
    }
    Line line(const std::string& n) { const auto& d = f_.at(n + ".weight").dims; const int N = int(d.at(0)), K = int(d.at(1)), NP = int(up16(N)); auto w = f_.floats(n + ".weight"), b = f_.floats(n + ".bias"); w.resize(size_t(NP) * K, 0.0f); b.resize(NP, 0.0f); if (K % 16) throw std::runtime_error(n + " has an unexpected size"); return {mem_.put<half>(pack_half(w.data(), NP, K, false)), mem_.put<float>(b), K, NP}; }
    Norm norm(const std::string& n) { return {mem_.put<float>(f_.floats(n + ".weight")), mem_.put<float>(f_.floats(n + ".bias"))}; }
    void note(size_t extra) { most_ = std::max(most_, mem_.used + extra); }
    // Rows on the card with one row of zeros behind them.
    half* rows(Memory& m, size_t T, int C) { half* p = m.dev<half>((T + 1) * C); q_.memset(p + T * C, 0, size_t(C) * 2); return p; }
    sycl::queue q_; Memory mem_; SafeTensors f_; size_t most_ = 0;
};

// 16 x 16 x 16 cells of 8 numbers to 64 x 64 x 64 numbers; above 0, something is there.
class Structure : public Decoder {
    struct Res { Norm n1, n2; Conv c1, c2; };
public:
    Structure(sycl::queue q, const std::string& path) : Decoder(std::move(q), path, "struct_dec.") {
        in_ = conv("input_layer", true); for (int i = 0; i < 2; i++) middle_[i] = res("middle_block." + std::to_string(i) + "."); for (int i = 0; i < 8; i++) { const std::string p = "blocks." + std::to_string(i) + "."; if (i == 2 || i == 5) { const int N = int(f_.at(p + "conv.weight").dims.at(0)) / 8; std::vector<int> o; for (int s = 0; s < 8; s++) for (int c = 0; c < N; c++) o.push_back(c * 8 + (s & 1) * 4 + (s >> 1 & 1) * 2 + (s >> 2)); up_[i / 3] = conv(p + "conv", true, o); } else side_[i] = res(p); }
        last_ = norm("out_layer.0"); out_ = conv("out_layer.2", true);
    }
    std::vector<float> decode(const std::vector<float>& z) {  // z: [x][y][z][8]
        if (z.size() != 4096 * 8) throw std::runtime_error("the first latent has an unexpected size"); int R = 16; auto m = std::make_unique<Memory>(q_); std::vector<sycl::half> h(4096 * 16, sycl::half(0.0f)); for (int i = 0; i < 4096; i++) for (int c = 0; c < 8; c++) h[i * 16 + c] = z[i * 8 + c]; half* x = rows(*m, 4096, 16); q_.memcpy(x, h.data(), h.size() * 2).wait_and_throw(); Voxels v = Voxels::from(cube(R)); int* near = m->put<int>(neighbours(v, 0, v.size(), 0, v.size(), 4096));
        const auto run = [&](const Conv& c, const half* a, half* b) { surround(q_, c.w, c.b, a, near, int(v.size()), int(v.size()), nullptr, nullptr, c.in, c.out, int(v.size()), b); }; half* y = rows(*m, 4096, 512); run(in_, x, y); x = y;
        const auto block = [&](const Res& r) { const int C = r.c1.in, T = int(v.size()); Memory t(q_); half *a = rows(t, T, C), *b = rows(t, T, C); smooth<true, true>(q_, x, r.n1.mul, r.n1.add, 1e-5f, C, T, a); run(r.c1, a, b); smooth<true, true>(q_, b, r.n2.mul, r.n2.add, 1e-5f, C, T, a); run(r.c2, a, b); join(q_, x, b, C, T, x); q_.wait_and_throw(); note(m->used + t.used); };
        block(middle_[0]); block(middle_[1]);
        for (int i = 0; i < 8; i++) if (i == 2 || i == 5) { const Conv& c = up_[i / 3]; const int C = c.out / 8; const Children k = split(v, std::vector<uint8_t>(v.size(), 255)); auto n = std::make_unique<Memory>(q_); half* o = rows(*n, k.v.size(), C); spill(c, x, near, int(v.size()), k, 0, k.v.size(), o); q_.wait_and_throw(); v = k.v; R *= 2; m = std::move(n); x = o; near = m->put<int>(neighbours(v, 0, v.size(), 0, v.size(), int(v.size()))); } else block(side_[i]);
        const int T = int(v.size()); half *a = rows(*m, T, 32), *b = rows(*m, T, 32); smooth<true, true>(q_, x, last_.mul, last_.add, 1e-5f, 32, T, a); run(out_, a, b); std::vector<sycl::half> r(size_t(T) * 32); q_.memcpy(r.data(), b, r.size() * 2).wait_and_throw(); std::vector<float> o(T); for (int i = 0; i < T; i++) o[i] = r[size_t(i) * 32]; return o;
    }
    static std::vector<Spot> cube(int R) { std::vector<Spot> o; for (int x = 0; x < R; x++) for (int y = 0; y < R; y++) for (int z = 0; z < R; z++) o.push_back({x, y, z}); return o; }
protected:
    friend class Fine;
    Res res(const std::string& p) { return {norm(p + "norm1"), norm(p + "norm2"), conv(p + "conv1", true), conv(p + "conv2", true)}; }
    void spill(const Conv& c, const half* x, const int* near, int T, const Children& k, size_t a, size_t b, half* out);
    Conv in_, out_, up_[2]; Res middle_[2], side_[8]; Norm last_;
};
// The convolution that makes a voxel's eight parts, run only for the parts a .. b of the list that exist: those with the same sub-place together, as they share their rows of the weights.
inline void spill_parts(sycl::queue& q, const half* w, const float* bias, int C, int N, const half* x, const int* near, int T, int none, const Children& k, size_t a, size_t b, half* out) {
    std::array<std::vector<int>, 8> who, to; for (size_t i = a; i < b; i++) { who[k.sub[i]].push_back(k.parent[i]); to[k.sub[i]].push_back(int(i - a)); } Memory m(q);
    for (int s = 0; s < 8; s++) { if (who[s].empty()) continue; who[s].resize(up16(who[s].size()), -1); to[s].resize(who[s].size(), 0); const int *p = m.put<int>(who[s]), *o = m.put<int>(to[s]); surround(q, w + size_t(s) * N * 27 * C, bias + s * N, x, near, T, none, p, o, C, N, int(who[s].size()), out); } q.wait_and_throw();
}
inline void Structure::spill(const Conv& c, const half* x, const int* near, int T, const Children& k, size_t a, size_t b, half* out) { spill_parts(q_, c.w, c.b, c.in, c.out / 8, x, near, T, T, k, a, b, out); }

// 32 numbers per token to `channels` per fine voxel, 16 times finer: "shape_dec." with 7, "txt_dec." with 6.
class Fine : public Decoder {
    struct Block { Conv c; Norm n; Line up, down; }; struct Step { std::vector<Block> blocks; Line parts; Norm n; Conv c1, c2; int C; };
public:
    Fine(sycl::queue q, const std::string& path, const std::string& prefix) : Decoder(std::move(q), path, prefix) {
        in_ = line("from_latent"); const int count[4] = {4, 16, 8, 4}; for (int i = 0; i < 4; i++) { Step s; s.C = 1024 >> i; for (int j = 0; j <= count[i]; j++) { const std::string p = "blocks." + std::to_string(i) + "." + std::to_string(j) + ".";
            if (j < count[i]) s.blocks.push_back({conv(p + "conv"), norm(p + "norm"), line(p + "mlp.0"), line(p + "mlp.2")}); else { if (f_.find(p + "to_subdiv.weight")) s.parts = line(p + "to_subdiv"); s.n = norm(p + "norm1"); s.c1 = conv(p + "conv1"); s.c2 = conv(p + "conv2"); } } steps_.push_back(std::move(s)); }
        channels = int(f_.at("output_layer.weight").dims.at(0)); out_ = line("output_layer");
    }
    int channels;
    using Go = std::function<bool(float)>;  // told how much is done; false stops
    // subs: which parts exist, per step; filled if empty. Returns [voxel][channels] with the voxels in `fine`; with `only_places` nothing but the voxels. Empty if stopped.
    std::vector<float> decode(const std::vector<float>& latent, const Voxels& at, std::vector<std::vector<uint8_t>>& subs, Voxels& fine, bool only_places = false, const Go& go = {}) {
        const bool given = !subs.empty(); Voxels v = at; size_t T = v.size(); if (!T || latent.size() != T * 32) throw std::runtime_error("the latent does not fit its tokens"); auto m = std::make_unique<Memory>(q_); half* x = rows(*m, up16(T), 1024);
        { Memory t(q_); std::vector<sycl::half> h(up16(T) * 32, sycl::half(0.0f)); for (size_t i = 0; i < latent.size(); i++) h[i] = latent[i]; half* a = t.put<half>(h); dense<Out::Half>(q_, in_.w, in_.b, a, 32, 1024, int(up16(T)), x).wait_and_throw(); }
        for (int i = 0; i < 4; i++) { const Step& s = steps_[i]; const int C = s.C; const size_t R = up16(T); int* near = m->put<int>(neighbours(v, 0, T, 0, T, int(R)));
            if (!s.blocks.empty()) { half* z = rows(*m, R, C); const size_t PART = std::max<size_t>(16384, 65536 * 64 / C); Memory t(q_); half *a = t.dev<half>(std::min(R, PART) * C), *b = t.dev<half>(std::min(R, PART) * 4 * C); note(m->used + t.used); int done = 0;
                for (auto& k : s.blocks) { for (size_t t0 = 0; t0 < R; t0 += PART) { const int n = int(std::min(PART, R - t0)); part_conv(k.c, x, near, R, t0, n, a); smooth<true, false>(q_, a, k.n.mul, k.n.add, 1e-6f, C, n, a); dense<Out::Half>(q_, k.up.w, k.up.b, a, C, 4 * C, n, b); smooth<false, true>(q_, b, nullptr, nullptr, 0, 4 * C, n, b); dense<Out::Half>(q_, k.down.w, k.down.b, b, 4 * C, C, n, a); join(q_, x + t0 * C, a, C, n, z + t0 * C); q_.wait_and_throw(); }
                    std::swap(x, z); done++; if (go && !go((i + float(done) / s.blocks.size()) * (only_places ? 0.25f : 0.2f))) return {}; } }
            if (!given) { if (!s.parts.w) throw std::runtime_error("this decoder needs the shape's parts"); std::vector<uint8_t> bits(T); Memory t(q_); half* o = t.dev<half>(R * 16); dense<Out::Half>(q_, s.parts.w, s.parts.b, x, C, 16, int(R), o); std::vector<sycl::half> r(R * 16); q_.memcpy(r.data(), o, r.size() * 2).wait_and_throw(); for (size_t k = 0; k < T; k++) for (int b = 0; b < 8; b++) bits[k] |= uint8_t((float(r[k * 16 + b]) > 0) << b); subs.push_back(std::move(bits)); }
            if (subs.at(i).size() != T) throw std::runtime_error("the parts do not fit the voxels"); const Children c = split(v, subs[i]); if (c.v.key.empty()) throw std::runtime_error("nothing is left of the model"); if (i == 3 && only_places) { fine = c.v; return {}; }
            half* act = rows(*m, R, C); smooth<true, true>(q_, x, s.n.mul, s.n.add, 1e-6f, C, int(R), act);
            const size_t F = c.v.size(); if (i == 3) return last(s, act, x, near, R, c, fine, *m, go);
            auto n = std::make_unique<Memory>(q_); half* o = rows(*n, up16(F), C / 2); { Memory t(q_); half* h = rows(t, up16(F), C / 2); spill_parts(q_, s.c1.w, s.c1.b, C, C / 2, act, near, int(R), int(R), c, 0, F, h); smooth<true, true>(q_, h, nullptr, nullptr, 1e-6f, C / 2, int(up16(F)), h); int* fn = t.put<int>(neighbours(c.v, 0, F, 0, F, int(up16(F)))); part_conv(s.c2, h, fn, up16(F), 0, int(up16(F)), o); lineage(t, x, c, 0, F, C, o); q_.wait_and_throw(); note(m->used + n->used + t.used); }
            m = std::move(n); x = o; v = c.v; T = F; }
        return {};
    }
private:
    void part_conv(const Conv& c, const half* x, const int* near, size_t R, size_t t0, int n, half* out) { surround(q_, c.w, c.b, x, near + t0, int(R), int(R), nullptr, nullptr, c.in, c.out, n, out); }
    void lineage(Memory& t, const half* x, const Children& c, size_t a, size_t b, int C, half* o) { const int *p = t.put<int>(std::vector<int>(c.parent.begin() + a, c.parent.begin() + b)), *s = t.put<int>(std::vector<int>(c.sub.begin() + a, c.sub.begin() + b)); inherit(q_, x, p, s, C, int(b - a), o); }
    // The last and largest step goes in slabs along x. Each also needs the voxels one step before and behind it.
    std::vector<float> last(const Step& s, const half* act, const half* x, const int* near, size_t R, const Children& c, Voxels& fine, Memory& m, const Go& go) {
        const int C = s.C, N = C / 2; const size_t F = c.v.size(), MOST = size_t(1) << 20; std::vector<float> out(F * channels); std::vector<size_t> starts; for (size_t i = 0; i < F; i++) if (!i || c.v.key[i] >> 40 != c.v.key[i - 1] >> 40) starts.push_back(i); starts.push_back(F); const size_t X = starts.size() - 1;
        for (size_t s0 = 0; s0 < X;) { size_t s1 = s0 + 1; while (s1 < X && starts[s1 + 1] - starts[s0] <= MOST) s1++; const size_t a = starts[s0], b = starts[s1], lo = s0 ? starts[s0 - 1] : 0, hi = s1 < X ? starts[s1 + 1] : F, E = up16(hi - lo), n = b - a, P = up16(n); Memory t(q_); half *h = rows(t, E, N), *o = t.dev<half>(P * N);
            spill_parts(q_, s.c1.w, s.c1.b, C, N, act, near, int(R), int(R), c, lo, hi, h); smooth<true, true>(q_, h, nullptr, nullptr, 1e-6f, N, int(E), h); int* fn = t.put<int>(neighbours(c.v, a, b, lo, hi, int(E))); surround(q_, s.c2.w, s.c2.b, h, fn, int(P), int(E), nullptr, nullptr, N, N, int(P), o); lineage(t, x, c, a, b, C, o);
            smooth<true, false>(q_, o, nullptr, nullptr, 1e-5f, N, int(P), o); half* r = t.dev<half>(P * 16); dense<Out::Half>(q_, out_.w, out_.b, o, N, 16, int(P), r); std::vector<sycl::half> v(P * 16); q_.memcpy(v.data(), r, v.size() * 2).wait_and_throw(); note(m.used + t.used);
            for (size_t i = 0; i < n; i++) for (int k = 0; k < channels; k++) { const float f = v[i * 16 + k]; if (!std::isfinite(f)) throw std::runtime_error("the 3D decoder left the range of numbers"); out[(a + i) * channels + k] = f; } s0 = s1; if (go && !go(0.8f + 0.2f * float(b) / F)) return {}; }
        fine = c.v; return out;
    }
    Line in_, out_; std::vector<Step> steps_;
};
} // namespace b4a::pixal
