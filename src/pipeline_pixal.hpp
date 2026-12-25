// Pixal3D from four pictures to coloured voxels: where something is (16 x 16 x 16), its rough shape (32), its fine shape (64 to 96) and its colours, then the decoders.
// The order of the stages, the sampler and its settings follow TencentARC/Pixal3D (MIT, pipeline_mv.json and the flow-Euler sampler with guidance interval). The code is our own.
#pragma once
#include <chrono>
#include <random>
#include <tuple>
#include "decode_pixal.hpp"
#include "eyes_pixal.hpp"

namespace b4a::pixal {
constexpr float SHAPE_MEAN[32] = {0.781296f, 0.018091f, -0.495192f, -0.558457f, 1.06053f, 0.093252f, 1.518149f, -0.933218f, -0.732996f, 2.604095f, -0.118341f, -2.143904f, 0.495076f, -2.179512f, -2.130751f, -0.996944f, 0.261421f, -2.217463f, 1.260067f, -0.150213f, 3.790713f, 1.481266f, -1.046058f, -1.523667f, -0.059621f, 2.22078f, 1.621212f, 0.87723f, 0.567247f, -3.175944f, -3.186688f, 1.578665f};
constexpr float SHAPE_STD[32] = {5.972266f, 4.706852f, 5.44501f, 5.209927f, 5.32022f, 4.547237f, 5.020802f, 5.444004f, 5.226681f, 5.683095f, 4.831436f, 5.286469f, 5.652043f, 5.367606f, 5.525084f, 4.730578f, 4.805265f, 5.124013f, 5.530808f, 5.619001f, 5.10393f, 5.41767f, 5.269677f, 5.547194f, 5.634698f, 5.235274f, 6.110351f, 5.511298f, 6.237273f, 4.879207f, 5.347008f, 5.405691f};
constexpr float COLOUR_MEAN[32] = {3.501659f, 2.212398f, 2.226094f, 0.251093f, -0.026248f, -0.687364f, 0.439898f, -0.928075f, 0.029398f, -0.339596f, -0.869527f, 1.038479f, -0.972385f, 0.126042f, -1.129303f, 0.455149f, -1.209521f, 2.069067f, 0.544735f, 2.569128f, -0.323407f, 2.293f, -1.925608f, -1.217717f, 1.213905f, 0.971588f, -0.023631f, 0.10675f, 2.021786f, 0.250524f, -0.662387f, -0.768862f};
constexpr float COLOUR_STD[32] = {2.665652f, 2.743913f, 2.765121f, 2.595319f, 3.037293f, 2.291316f, 2.144656f, 2.911822f, 2.969419f, 2.501689f, 2.154811f, 3.163343f, 2.621215f, 2.381943f, 3.186697f, 3.021588f, 2.295916f, 3.234985f, 3.233086f, 2.26014f, 2.874801f, 2.810596f, 3.29272f, 2.674999f, 2.680878f, 2.372054f, 2.451546f, 2.353556f, 2.995195f, 2.379849f, 2.786195f, 2.77519f};

struct Files3D { std::string model, eyes, shape, colour; };
struct Wish { std::vector<std::vector<uint8_t>> pictures; std::vector<int> quarters;  // each 1024 x 1024 x 3 on black; see Eyes::see()
    int resolution = 1024, steps = 12; uint64_t seed = 0; };
struct Solid { int resolution = 0; Voxels at; std::vector<float> shape, colour; };  // shape [voxel][7], colour [voxel][6], both as the decoders give them
// An object in short, before the decoders: 134 bytes for each of its about 10,000 places. Enough to make its model again, with any number of triangles.
struct Latents { std::vector<float> structure, shape, colour; std::vector<Spot> at; int resolution = 0;
    void round() { for (auto* v : {&shape, &colour}) for (float& f : *v) f = float(sycl::half(f)); }  // as pack() keeps them, so that a model made again is the same
    std::string pack() const { std::string o; const auto put = [&](const auto& v) { o.append(reinterpret_cast<const char*>(&v), sizeof v); }; for (auto& p : at) for (int c : {p.x, p.y, p.z}) put(int16_t(c)); for (auto* v : {&shape, &colour}) for (float f : *v) put(sycl::half(f)); return o; }
    static constexpr size_t PLACE = 134;
    void unpack(const std::string& s, int R) { const size_t n = s.size() / PLACE; resolution = R; structure.clear(); at.resize(n); std::vector<int16_t> c(n * 3); std::memcpy(c.data(), s.data(), n * 6); for (size_t i = 0; i < n; i++) { at[i] = {c[i * 3], c[i * 3 + 1], c[i * 3 + 2]}; for (int k = 0; k < 3; k++) if (c[i * 3 + k] < 0 || c[i * 3 + k] >= R / 16) throw std::runtime_error("this object is damaged"); if (i && !(std::tie(at[i - 1].x, at[i - 1].y, at[i - 1].z) < std::tie(at[i].x, at[i].y, at[i].z))) throw std::runtime_error("this object is damaged"); } std::vector<sycl::half> h(n * 64); std::memcpy(h.data(), s.data() + n * 6, n * 128); shape.assign(h.begin(), h.begin() + n * 32); colour.assign(h.begin() + n * 32, h.end()); for (auto* v : {&shape, &colour}) for (float f : *v) if (!std::isfinite(f)) throw std::runtime_error("this object is damaged"); } };
constexpr size_t MOST_TOKENS = 49152;

class Maker {
public:
    using Tell = std::function<bool(const char* stage, float done)>;  // false stops
    Maker(sycl::queue q, Files3D f) : q_(std::move(q)), f_(std::move(f)) {}
    double vram() const { return most_; }
    std::vector<std::pair<std::string, double>> times; Latents last;
    // Which way the pictures with the quarter SIDE face. Outlines cannot tell, since a body turned round has the same ones. But the half of a side that is nearer the front shows what the front shows, a face or a chest,
    // and the other half what the back shows. So their rows from DINOv3 are compared at equal height, each side also mirrored, which cancels what a place in the picture does to them.
    // If both face the same way, one of them is mirrored: most things are about the same on both sides.
    void sides(Wish& w) {
        std::vector<size_t> open; for (size_t k = 0; k < w.quarters.size(); k++) if (w.quarters[k] == SIDE) open.push_back(k); if (open.empty()) return; if (open.size() > 2) throw std::runtime_error("only two pictures can show a side"); Clock clock(this, "pictures"); if (!eyes_) eyes_ = std::make_unique<Eyes>(q_, f_.eyes);
        constexpr int S = Eyes::SIDE, H = 32; const size_t E = EYE; struct Rows { std::vector<float> v; std::vector<uint8_t> on; }; const auto mirror = [&](std::vector<uint8_t> p) { for (int y = 0; y < S; y++) for (int x = 0; x < S / 2; x++) for (int c = 0; c < 3; c++) std::swap(p[(size_t(y) * S + x) * 3 + c], p[(size_t(y) * S + S - 1 - x) * 3 + c]); return p; };
        const auto look = [&](const std::vector<uint8_t>& p) { std::vector<float> s(size_t(S) * S / 4 * 3, 0.0f); for (int y = 0; y < S; y++) for (int x = 0; x < S; x++) for (int c = 0; c < 3; c++) s[(size_t(y / 2) * (S / 2) + x / 2) * 3 + c] += p[(size_t(y) * S + x) * 3 + c] / 1020.0f; const auto r = eyes_->read(s, S / 2); note(eyes_->vram()); Rows o; o.v.assign(r.begin() + SUMMARY * E, r.end()); o.on.assign(H * H, 0);
            for (int t = 0; t < H * H; t++) { int n = 0; for (int y = 0; y < 16; y++) for (int x = 0; x < 16; x++) { const float* c = &s[(size_t(t / H * 16 + y) * (S / 2) + t % H * 16 + x) * 3]; n += c[0] + c[1] + c[2] > 0.05f; } o.on[t] = n > 128; } return o; };
        std::vector<Rows> known; std::vector<bool> front; for (size_t k = 0; k < w.quarters.size(); k++) if (w.quarters[k] == 0 || w.quarters[k] == 2) for (int m = 0; m < 2; m++) { known.push_back(look(m ? mirror(w.pictures[k]) : w.pictures[k])); front.push_back(w.quarters[k] == 0); }
        std::vector<double> mean(E, 0.0); size_t n = 0; for (auto& r : known) for (int t = 0; t < H * H; t++) if (r.on[t]) { n++; for (size_t c = 0; c < E; c++) mean[c] += r.v[t * E + c]; } const auto centre = [&](Rows& r) { for (int t = 0; t < H * H; t++) { double l = 0; for (size_t c = 0; c < E; c++) { float& f = r.v[t * E + c]; f -= float(mean[c] / std::max<size_t>(n, 1)); l += f * f; } for (size_t c = 0; c < E; c++) r.v[t * E + c] /= float(std::sqrt(l) + 1e-9); } }; for (auto& r : known) centre(r);
        const auto towards_left = [&](Rows r) { centre(r); double half[2] = {0, 0}, many[2] = {0, 0}; for (int y = 0; y < H; y++) { int x0 = H, x1 = -1; for (int x = 0; x < H; x++) if (r.on[y * H + x]) { x0 = std::min(x0, x); x1 = x; } for (int x = x0; x <= x1; x++) { if (!r.on[y * H + x]) continue; const float place = x1 > x0 ? 2.0f * (x - x0) / (x1 - x0) - 1 : 0; float best[2] = {-1, -1}; for (size_t k = 0; k < known.size(); k++) for (int v = std::max(0, y - 1); v <= std::min(H - 1, y + 1); v++) for (int u = 0; u < H; u++) if (known[k].on[v * H + u]) { float s = 0; for (size_t c = 0; c < E; c++) s += r.v[(size_t(y) * H + x) * E + c] * known[k].v[(size_t(v) * H + u) * E + c]; best[front[k] ? 0 : 1] = std::max(best[front[k] ? 0 : 1], s); } const double d = best[0] - (best[1] > -1 ? best[1] : 0); half[place > 0] += d * std::fabs(place); many[place > 0] += std::fabs(place); } } return half[0] / std::max(many[0], 1e-9) - half[1] / std::max(many[1], 1e-9); };
        std::vector<double> left; for (size_t k : open) left.push_back(towards_left(look(w.pictures[k])) - towards_left(look(mirror(w.pictures[k])))); lefts = left;
        if (open.size() == 1) { w.quarters[open[0]] = left[0] > 0 ? 1 : 3; return; }
        const auto &a = w.pictures[open[0]], &b = w.pictures[open[1]]; int same = 0, other = 0; const auto inside = [&](const std::vector<uint8_t>& p, int x, int y) { const uint8_t* c = &p[(size_t(y) * S + x) * 3]; return c[0] + c[1] + c[2] > 12; }; for (int y = 0; y < S; y += 4) for (int x = 0; x < S; x += 4) { same += inside(a, x, y) != inside(b, x, y); other += inside(a, x, y) != inside(b, S - 1 - x, y); }
        bool turned = false; if (same < 0.8 * other && left[0] * left[1] > 0) { w.pictures[open[1]] = mirror(w.pictures[open[1]]); left[1] = -left[1]; turned = true; } w.quarters[open[0]] = left[0] > left[1] ? 1 : 3; w.quarters[open[1]] = 4 - w.quarters[open[0]]; mirrored = turned;
    }
    std::vector<double> lefts; bool mirrored = false;
    static constexpr int SIDE = 9;
    // Empty if stopped.
    bool make(const Wish& w, Solid& out, const Tell& tell) {
        times.clear(); most_ = 0; if (w.pictures.empty() || w.pictures.size() != w.quarters.size() || w.steps < 1 || w.steps > 100 || (w.resolution != 512 && (w.resolution < 1024 || w.resolution > 1536 || w.resolution % 128))) throw std::runtime_error("a 3D model of this kind cannot be made"); for (auto& p : w.pictures) if (p.size() != size_t(Eyes::SIDE) * Eyes::SIDE * 3) throw std::runtime_error("a picture has an unexpected size");
        std::mt19937_64 dice(w.seed * 0x9E3779B97F4A7C15ull + 0x3D3D3D); std::normal_distribution<float> bell; const auto noise = [&](size_t n) { std::vector<float> v(n); for (auto& x : v) x = bell(dice); return v; }; const size_t V = w.pictures.size(); const int S = Eyes::SIDE;
        std::vector<std::vector<float>> big(V), small(V); for (size_t k = 0; k < V; k++) { big[k].resize(size_t(S) * S * 3); small[k].assign(size_t(S) * S / 4 * 3, 0.0f); for (int y = 0; y < S; y++) for (int x = 0; x < S; x++) for (int c = 0; c < 3; c++) { const float v = w.pictures[k][(size_t(y) * S + x) * 3 + c] / 255.0f; big[k][(size_t(y) * S + x) * 3 + c] = v; small[k][(size_t(y / 2) * (S / 2) + x / 2) * 3 + c] += v / 4; } }
        std::vector<float> sum, seen; const auto look = [&](const std::vector<Spot>& at, int R, int target, bool fine, std::vector<float>* second = nullptr) { Clock c(this, "pictures"); if (!eyes_) eyes_ = std::make_unique<Eyes>(q_, f_.eyes); std::vector<Eyes::Look> l = {{&at, R, target, {}}}; if (second) l.push_back({&at, R, 1024, {}}); eyes_->see(fine ? big : small, w.quarters, fine ? S : S / 2, l, sum); note(eyes_->vram()); seen = std::move(l[0].out); if (second) *second = std::move(l[1].out); };
        std::vector<Spot> at = Structure::cube(16); if (!tell("pictures", 0)) return false; look(at, 16, 0, false); std::vector<float> z = noise(at.size() * 8);
        { Clock c(this, "structure"); Flow m(q_, f_.model, "structure_model", sum); m.place(at, seen); if (!walk(m, z, nullptr, w.steps, 5.0, 7.5, 0.7, "structure", tell)) return false; }
        { Clock c(this, "structure"); Structure d(q_, f_.shape); const auto o = d.decode(z); note(d.vram()); last.structure = z; std::vector<uint8_t> on(32768, 0); for (int i = 0; i < 262144; i++) if (o[i] > 0) on[(i >> 13) * 1024 + (i >> 7 & 31) * 32 + (i >> 1 & 31)] = 1; at.clear(); for (int i = 0; i < 32768; i++) if (on[i]) at.push_back({i >> 10, i >> 5 & 31, i & 31}); }
        if (at.empty()) throw std::runtime_error("the model saw no object in the pictures");
        look(at, 32, 512, false); { Clock c(this, "rough shape"); Flow m(q_, f_.model, "img2shape_512", sum); m.place(at, seen); z = noise(at.size() * 32); if (!walk(m, z, nullptr, w.steps, 3.0, 7.5, 0.5, "rough shape", tell)) return false; }
        const auto spread_out = [](std::vector<float>& v, const float* mean, const float* dev) { for (size_t i = 0; i < v.size(); i++) v[i] = v[i] * dev[i % 32] + mean[i % 32]; }; std::vector<std::vector<uint8_t>> subs; int R = w.resolution;
        if (R > 512) { Voxels fine; { Clock c(this, "rough shape"); auto f = z; spread_out(f, SHAPE_MEAN, SHAPE_STD); if (!shape_) shape_ = std::make_unique<Fine>(q_, f_.shape, "shape_dec."); bool go = true; shape_->decode(f, Voxels::from(at), subs, fine, true, [&](float) { return go = tell("rough shape", 1); }); note(shape_->vram()); if (!go) return false; subs.clear(); }
            for (;; R -= 128) { const int G = R / 16; std::vector<uint8_t> on(size_t(G) * G * G, 0); for (size_t i = 0; i < fine.size(); i++) { const Spot p = fine.at(i); const auto f = [&](int c) { return size_t(std::nearbyint((c + 0.5) / 512 * (G - 1))); }; on[(f(p.x) * G + f(p.y)) * G + f(p.z)] = 1; } at.clear(); for (int x = 0; x < G; x++) for (int y = 0; y < G; y++) for (int k = 0; k < G; k++) if (on[(size_t(x) * G + y) * G + k]) at.push_back({x, y, k}); if (at.size() <= MOST_TOKENS || R <= 1024) break; }
            if (at.size() > MOST_TOKENS) throw std::runtime_error("this object fills too much of its box for one model"); }
        std::vector<float> painted; if (R > 512) { look(at, R / 16, 512, true, &painted); Clock c(this, "fine shape"); Flow m(q_, f_.model, "img2shape", sum); m.place(at, seen); z = noise(at.size() * 32); if (!walk(m, z, nullptr, w.steps, 3.0, 7.5, 0.5, "fine shape", tell)) return false; } else look(at, 32, 512, true, &painted);
        std::vector<float> paint; { Clock c(this, "colours"); Flow m(q_, f_.model, "shape2txt", sum); m.place(at, painted); paint = noise(at.size() * 32); if (!walk(m, paint, &z, w.steps, 3.0, 1.0, 0.0, "colours", tell)) return false; }
        spread_out(z, SHAPE_MEAN, SHAPE_STD); spread_out(paint, COLOUR_MEAN, COLOUR_STD); last.shape = std::move(z); last.colour = std::move(paint); last.at = at; last.resolution = R; last.round(); eyes_.reset();
        return decode(out, tell);
    }
    // From `last` to coloured voxels.
    bool decode(Solid& out, const Tell& tell) {
        const Voxels v = Voxels::from(last.at); std::vector<std::vector<uint8_t>> subs; bool go = true; out.resolution = last.resolution;
        { Clock c(this, "surface"); if (!shape_) shape_ = std::make_unique<Fine>(q_, f_.shape, "shape_dec."); out.shape = shape_->decode(last.shape, v, subs, out.at, false, [&](float d) { return go = tell("surface", d); }); note(shape_->vram()); shape_.reset(); if (!go) return false; }
        { Clock c(this, "surface colours"); Fine d(q_, f_.colour, "txt_dec."); Voxels same; out.colour = d.decode(last.colour, v, subs, same, false, [&](float x) { return go = tell("surface colours", x); }); note(d.vram()); if (!go) return false; if (same.key != out.at.key) throw std::runtime_error("shape and colours do not fit together"); }
        return true;
    }
private:
    struct Clock { Maker* m; std::string n; std::chrono::steady_clock::time_point t = std::chrono::steady_clock::now(); Clock(Maker* a, const char* b) : m(a), n(b) {} ~Clock() { const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); for (auto& x : m->times) if (x.first == n) { x.second += s; return; } m->times.push_back({n, s}); } };
    void note(size_t v) { most_ = std::max(most_, double(v)); }
    // From noise to a latent: steps of Euler's kind. Between times 0.6 and 1 the direction is taken `guide` times as far from the one without pictures, and `rescale` of the spread this adds is taken back.
    bool walk(Flow& m, std::vector<float>& x, const std::vector<float>* beside, int steps, double shift, double guide, double rescale, const char* stage, const Tell& tell) {
        constexpr double LEAST = 1e-5; const auto when = [&](int i) { const double t = 1.0 - double(i) / steps; return shift * t / (1 + (shift - 1) * t); }; note(m.vram()); const int N = int(x.size() / m.out_n);
        for (int i = 0; i < steps; i++) { const double t = when(i), next = when(i + 1); bool go = true; const auto ask = [&] { return go = go && tell(stage, float(i) / steps); }; if (!ask()) return false; const std::vector<float>* in = &x; std::vector<float> both; if (beside) { both.resize(x.size() * 2); for (int k = 0; k < N; k++) { std::copy_n(&x[size_t(k) * 32], 32, &both[size_t(k) * 64]); std::copy_n(&(*beside)[size_t(k) * 32], 32, &both[size_t(k) * 64 + 32]); } in = &both; }
            m.time(t); auto v = m.run(*in, false, ask); if (!go) return false;
            if (guide != 1 && t >= 0.6 && t <= 1.0) { const auto u = m.run(*in, true, ask); if (!go) return false; const double a = LEAST + (1 - LEAST) * t, b = 1 - LEAST; double s[2] = {0, 0}, q[2] = {0, 0}; std::vector<float> g(v.size()); for (size_t k = 0; k < v.size(); k++) { g[k] = float(guide * v[k] + (1 - guide) * u[k]); const double p[2] = {b * x[k] - a * v[k], b * x[k] - a * g[k]}; for (int j = 0; j < 2; j++) { s[j] += p[j]; q[j] += p[j] * p[j]; } }
                const auto dev = [&](int j) { const double n = double(v.size()); return std::sqrt(std::max(0.0, q[j] / n - s[j] / n * s[j] / n)); }; const double f = rescale * dev(0) / dev(1) + 1 - rescale; for (size_t k = 0; k < v.size(); k++) { const double p = (b * x[k] - a * g[k]) * f; v[k] = float((b * x[k] - p) / a); } }
            for (size_t k = 0; k < x.size(); k++) x[k] -= float((t - next) * v[k]); }
        return tell(stage, 1);
    }
    sycl::queue q_; Files3D f_; std::unique_ptr<Eyes> eyes_; std::unique_ptr<Fine> shape_; double most_ = 0;
};
} // namespace b4a::pixal
