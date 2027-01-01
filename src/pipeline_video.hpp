// From a prompt, and pictures if there are any, to a video with sound: LTX-2.5's distilled model. The usual way makes the video at half its size in 8 steps, doubles its latents and goes over
// them in 3 more. Pictures can stand at any frame: one at the start replaces the first frame's rows, any other joins them as rows of its own at its place in time.
#pragma once
#include <random>
#include "cpu_video.hpp"
#include "engine_film.hpp"
#include "text_gemma.hpp"
#include "vae_video.hpp"

namespace b4a::video {
struct Still { int at = 0; float strength = -1; int w = 0, h = 0; std::vector<uint8_t> rgb; };  // a picture of the video's size at frame `at`; strength: how firmly it is kept, below 0: as the model's authors have it
struct VideoFiles { std::string model, encoder, vae, sound_vae, upscaler, filler; };  // filler: FILM, which fills in frames
struct Request { std::string prompt, words, kept; int width = 1280, height = 704, frames = 121; float fps = 24; uint64_t seed = 0; bool twice = true, calm = false; std::vector<Still> stills; int fill = 1; };  // fill: 2, 4 or 8: FILM makes so many times as many frames of those of the video, (frames - 1) * fill + 1, to be shown at fps * fill. words: a file that keeps the prompt as rows. kept: a file for the latents after each pass, from which a stopped video goes on. twice: half size first. calm: no fresh noise between steps
struct VideoTimes { double load = 0, read = 0, move = 0, first = 0, grow = 0, second = 0, sound = 0, decode = 0, fill = 0; int stay = 0; double vram = 0; };
// Where the work is: what (prompt, load, first, larger, second, sound, frames), done, of. Returning false stops it.
using Tell = std::function<bool(const char*, int, int)>;
struct Stopped : std::runtime_error { Stopped() : std::runtime_error("stopped") {} };

// The noise that is left before each step, from the authors' settings for the distilled model.
inline const std::vector<float> FIRST{1.0f, 0.99375f, 0.9875f, 0.98125f, 0.975f, 0.909375f, 0.725f, 0.421875f, 0.0f}, SECOND{0.85f, 0.725f, 0.421875f, 0.0f};
inline int sound_rows(int frames, float fps) { return std::max(1, int(std::lround(double(frames) / fps * 25))); }
inline std::vector<float> gauss(size_t n, uint64_t seed, uint64_t what) { std::vector<float> v(n); constexpr size_t P = 1 << 16; spread((n + P - 1) / P, [&](size_t j) { std::seed_seq s{uint32_t(seed), uint32_t(seed >> 32), uint32_t(what), uint32_t(what >> 32), uint32_t(j)}; std::mt19937_64 g(s); std::normal_distribution<float> d; for (size_t i = j * P; i < std::min(n, (j + 1) * P); i++) v[i] = d(g); }); return v; }

// The rows of a video of t x h x w latents and of its sound, with pictures among them.
struct Canvas {
    int t = 0, h = 0, w = 0, n = 0; Scene scene; std::vector<float> clean, hold, levels;  // clean: the pictures' rows; hold: of each row, how firmly; levels: the different values of 1 - hold
    Canvas(int t_, int h_, int w_, float fps, int sound) : t(t_), h(h_), w(w_), n(t_ * h_ * w_) {
        scene.sound = sound; for (int f = 0; f < t; f++) { const double a = std::max(0, f * 8 - 7), b = f * 8 + 1; for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) row((a + b) / 2 / fps, y, x, f == 0); }
        for (int i = 0; i < sound; i++) { const double a = std::max(0, i * 4 - 3) * 0.01, b = (i * 4 + 1) * 0.01; scene.when.push_back((a + b) / 2); } clean.assign(size_t(n) * LAT, 0.0f); hold.assign(size_t(n), 0.0f);
    }
    // rows: a picture's latents, [h][w][128]
    void put(const std::vector<float>& rows, int frame, float fps, float strength) {
        const size_t k = size_t(h) * w; if (rows.size() != k * LAT) throw std::runtime_error("a picture has an unexpected size");
        if (!frame) { std::copy(rows.begin(), rows.end(), clean.begin()); std::fill_n(hold.begin(), k, strength); return; }
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) row((frame + 0.5) / fps, y, x, false); clean.insert(clean.end(), rows.begin(), rows.end()); hold.insert(hold.end(), k, strength);
    }
    void finish() { scene.video = int(hold.size()); scene.set.clear(); levels.clear(); for (float s : hold) { size_t i = 0; while (i < levels.size() && levels[i] != 1 - s) i++; if (i == levels.size()) levels.push_back(1 - s); scene.set.push_back(int(i)); } if (levels.size() > 4) throw std::runtime_error("the pictures may have up to three different strengths"); }
private:
    void row(double seconds, int y, int x, bool single) { scene.place.insert(scene.place.end(), {seconds, y * 32 + 16.0, x * 32 + 16.0}); scene.marked.push_back(single ? 1.0f : 0.0f); }
};
// Walks from noise to video. y is each row as if no picture held it; what the model sees is y and the picture's row, mixed as firmly as wanted.
inline void walk(Engine& e, Canvas& c, std::vector<float>& y, std::vector<float>& a, const std::vector<float>& sigmas, bool calm, uint64_t seed, const std::function<bool(int, int)>& on) {
    const size_t N = c.hold.size(); std::vector<float> x(y.size()), va, vv, times; const int steps = int(sigmas.size()) - 1; e.scene(c.scene);
    for (int i = 0; i < steps; i++) { const float s = sigmas[size_t(i)], next = sigmas[size_t(i) + 1]; for (size_t t = 0; t < N; t++) for (size_t k = 0; k < LAT; k++) x[t * LAT + k] = y[t * LAT + k] * (1 - c.hold[t]) + c.clean[t * LAT + k] * c.hold[t]; times.clear(); for (float l : c.levels) times.push_back(l * s);
        if (!e.step(x, a, times, s, s, vv, va, [&](int b) { return on(i * 48 + b, steps * 48); })) throw Stopped();
        // With fresh noise the step goes further down than wanted, and noise takes it back up to where the next one starts.
        const float down = calm || next == 0 ? next : next * next / s, keep = down / s, up = next == 0 ? 1.0f : (1 - next) / (1 - down), fresh = next == 0 ? 0.0f : std::sqrt(std::max(0.0f, next * next - down * down * up * up)); std::vector<float> nv, na; if (fresh > 0 && !calm) { nv = gauss(y.size(), seed, 100 + uint64_t(i) * 2); na = gauss(a.size(), seed, 101 + uint64_t(i) * 2); }
        auto move = [&](std::vector<float>& z, const std::vector<float>& seen, const std::vector<float>& v, const std::vector<float>& r) { for (size_t k = 0; k < z.size(); k++) { const float end = seen[k] - s * v[k]; z[k] = (z[k] * keep + end * (1 - keep)) * up + (r.empty() ? 0.0f : r[k] * fresh); } }; const auto heard = a; move(y, x, vv, nv); move(a, heard, va, na); }
}

class VideoMaker {
public:
    VideoMaker(sycl::queue q, VideoFiles f) : q_(std::move(q)), f_(std::move(f)) {}
    const VideoFiles& files() const { return f_; }
    size_t ram() const { return model_ ? model_->ram() : 0; }
    void forget() { model_.reset(); film_.reset(); }  // gives the system RAM back
    // Fills in frames of any video, one after the other: the n - 1 between the frame before and this one. fresh: there is none before it.
    void fill(const uint8_t* rgb, int h, int w, int n, bool fresh, const std::function<void(int, const uint8_t*)>& out) {
        std::vector<uint8_t> p(rgb, rgb + size_t(h) * w * 3); const auto seen = glance(p, h, w); if (fresh) changed_ = 10; if (fresh || p.size() != before_.size()) { before_ = std::move(p); glance_ = seen; return; }
        double d = 0; for (size_t i = 0; i < seen.size(); i++) d += std::abs(seen[i] - glance_[i]) / double(seen.size()); const bool cut = d > 30 && d > 3 * changed_; if (!cut) changed_ = d;
        if (cut) for (int i = 1; i < n; i++) out(i, (i * 2 < n ? before_ : p).data()); else halve(before_, p, h, w, 0, n, out); before_ = std::move(p); glance_ = seen;
    }
    void filled() { if (film_) film_->release(); before_.clear(); }  // the video is over: the memory for its frames is free again
    // sound(samples of both sides [n][2], n) once, then frame(i, of, pixels [height][width][3]) for each; false stops.
    void make(const Request& r, const Tell& tell, const std::function<void(const std::vector<float>&, size_t)>& sound, const std::function<bool(int, int, const uint8_t*)>& frame, VideoTimes* times = nullptr) {
        const int unit = r.twice ? 64 : 32; if (r.width % unit || r.height % unit || r.width < 256 || r.height < 256 || r.frames % 8 != 1 || r.frames < 17 || !(r.fps >= 1 && r.fps <= 60)) throw std::runtime_error("the sides must be multiples of " + std::to_string(unit) + " and at least 256, the frames 17, 25, 33 and so on"); 
        for (auto& s : r.stills) if (s.w != r.width || s.h != r.height || s.at < 0 || s.at >= r.frames || s.rgb.size() != size_t(s.w) * s.h * 3 || s.strength > 1) throw std::runtime_error("a picture does not fit the video");
        if (r.fill != 1 && ((r.fill != 2 && r.fill != 4 && r.fill != 8) || f_.filler.empty())) throw std::runtime_error("frames can be filled in 2, 4 or 8 times, with FILM's file"); film_.reset(); std::vector<std::vector<uint8_t>> few; VideoTimes t; auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }; auto on = [&](const char* what, int i, int n) { if (!tell(what, i, n)) throw Stopped(); }; double at = now(); auto lap = [&](double& to) { const double n = now(); to += n - at; at = n; };
        const int T = (r.frames - 1) / 8 + 1, H = r.height / 32, W = r.width / 32, L = sound_rows(r.frames, r.fps); std::vector<float> y, a, mean, deviation; const size_t all = size_t(T) * H * W * LAT; const int had = again(r.kept, y, a, all, size_t(L) * LAT);
        if (had < 2) { const Words words = read(r, on); lap(t.read); if (model_ && !model_->whole()) model_.reset(); if (!model_) model_ = std::make_unique<Model>(q_, f_.model, [&](int i, int n) { on("load", i, n); return true; }); lap(t.load);
        cpu::Threads threads; std::vector<std::vector<float>> full, small;
        { cpu::PictureEncoder e(threads, f_.vae); mean = e.mean(); deviation = e.deviation(); for (auto& s : r.stills) { const size_t w = size_t(s.w), h = size_t(s.h); std::vector<float> v(w * h * 3); for (size_t i = 0; i < v.size(); i++) v[i] = s.rgb[i] / 127.5f - 1; full.push_back(e.encode(v.data(), h / 32, w / 32));
            if (r.twice) { std::vector<float> l(w * h * 3 / 4); for (size_t p = 0; p < h / 2; p++) for (size_t x = 0; x < w / 2; x++) for (size_t c = 0; c < 3; c++) l[(p * (w / 2) + x) * 3 + c] = (v[(2 * p * w + 2 * x) * 3 + c] + v[(2 * p * w + 2 * x + 1) * 3 + c] + v[((2 * p + 1) * w + 2 * x) * 3 + c] + v[((2 * p + 1) * w + 2 * x + 1) * 3 + c]) / 4; small.push_back(e.encode(l.data(), h / 64, w / 64)); } } }
        auto canvas = [&](int h, int w, const std::vector<std::vector<float>>& pictures, float usual) { Canvas c(T, h, w, r.fps, L); for (size_t i = 0; i < pictures.size(); i++) c.put(pictures[i], r.stills[i].at, r.fps, r.stills[i].strength < 0 ? usual : r.stills[i].strength); c.finish(); return c; };
        { Canvas last = canvas(H, W, full, r.twice ? 1.0f : 0.7f); on("move", 0, 1); const auto held = open(last.scene.video, L); Engine& e = *held; e.words(words); t.stay = e.stay(); t.vram = double(e.vram()) / GiB; lap(t.move);
            if (r.twice) { if (!had) { Canvas c = canvas(H / 2, W / 2, small, 0.7f); y = gauss(c.hold.size() * LAT, r.seed, 1); a = gauss(size_t(L) * LAT, r.seed, 2); walk(e, c, y, a, FIRST, r.calm, r.seed, [&](int i, int n) { on("first", i, n); return true; }); settle(c, y); lap(t.first);
                for (size_t i = 0; i < y.size(); i++) y[i] = y[i] * deviation[i % LAT] + mean[i % LAT]; { cpu::Upscaler u(threads, f_.upscaler); y = u.grow(y.data(), size_t(T), size_t(H / 2), size_t(W / 2), [&](int i, int n) { on("larger", i, n); return true; }); } for (size_t i = 0; i < y.size(); i++) y[i] = (y[i] - mean[i % LAT]) / deviation[i % LAT]; keep(r.kept, 1, y, a); lap(t.grow); }
                const auto n = gauss(last.hold.size() * LAT, r.seed, 3), na = gauss(a.size(), r.seed, 4); const float s = SECOND[0]; std::vector<float> start(n.size()); for (size_t i = 0; i < n.size(); i++) start[i] = n[i] * s + (i < y.size() ? y[i] : last.clean[i]) * (1 - s); y = std::move(start); for (size_t i = 0; i < a.size(); i++) a[i] = na[i] * s + a[i] * (1 - s);
                walk(e, last, y, a, SECOND, r.calm, r.seed + 1, [&](int i, int n) { on("second", i, n); return true; }); }
            else { y = gauss(last.hold.size() * LAT, r.seed, 1); a = gauss(size_t(L) * LAT, r.seed, 2); walk(e, last, y, a, FIRST, r.calm, r.seed, [&](int i, int n) { on("second", i, n); return true; }); }
            settle(last, y); keep(r.kept, 2, y, a); lap(t.second); } }
        on("sound", 0, 1); { cpu::Threads threads; cpu::SoundDecoder d(threads, f_.sound_vae); auto s = d.decode(a.data(), size_t(L)); const size_t most = size_t(std::llround(double(r.frames) / r.fps * 48000)); if (s.size() > most * 2) s.resize(most * 2); sound(s, s.size() / 2); } lap(t.sound);
        { const uint64_t need = 3584 * MiB + uint64_t(r.frames) * uint64_t(H * 8) * uint64_t(W * 8) * 1400; if (model_ && spare_commit() < need) { fprintf(stderr, "[video] little free memory: the video model makes room for the frames and is read again for the next video\n"); model_.reset(); }  // the decoder's memory on the card counts, too
        if (!frames_) frames_ = std::make_unique<Frames>(q_, f_.vae); const size_t w = size_t(W) * 8, h = size_t(H) * 8; frames_->decode(y.data(), T, H, W, [&](int f, float* to) { const auto v = gauss(w * h * 48, r.seed, 1000 + uint64_t(f)); std::copy(v.begin(), v.end(), to); }, r.fill > 1 ? [&](int, int, const uint8_t* d) { few.emplace_back(d, d + size_t(r.width) * r.height * 3); return true; } : frame, [&](int i, int n) { on("frames", i, n); return true; }); frames_.reset(); } lap(t.decode);
        if (r.fill > 1) { const int all = (r.frames - 1) * r.fill + 1; struct Over { VideoMaker* m; ~Over() { m->filled(); } } over{this}; for (int i = 0; i < r.frames; i++) { on("fill", i, r.frames); const auto& p = few[size_t(i)]; fill(p.data(), r.height, r.width, r.fill, !i, [&](int k, const uint8_t* d) { if (!frame((i - 1) * r.fill + k, all, d)) throw Stopped(); }); if (!frame(i * r.fill, all, p.data())) throw Stopped(); } lap(t.fill); } if (times) *times = t;
    }
private:
    // Windows may move some of what we claim to system RAM although it was free. Then less is claimed: a block more has to come over with every step, which costs far less.
    std::unique_ptr<Engine> open(int video, int sound) {
        for (int tries = 0;; tries++) { try { return std::make_unique<Engine>(*model_, video, sound, reserve_); } catch (SpillError& x) { if (tries == 8) throw; reserve_ += 384 * MiB; fprintf(stderr, "[video] %s; trying again with less\n", x.what()); } }
    }
    // FILM was trained for the middle between two frames, so the gaps are halved until all frames are there. That leaves fewer waves and doubled edges than asking it for every moment at once.
    void halve(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, int h, int w, int first, int n, const std::function<void(int, const uint8_t*)>& out) { if (n < 2) return; film::Film& f = film(); f.forget(); f.next(a.data(), h, w); f.next(b.data(), h, w); const auto m = f.between(0.5f); halve(a, m, h, w, first, n / 2, out); out(first + n / 2, m.data()); halve(m, b, h, w, first + n / 2, n / 2, out); }
    // The colours of 16 x 9 places, to notice where a new scene begins: nothing can be filled in there.
    static std::vector<float> glance(const std::vector<uint8_t>& p, int h, int w) { std::vector<float> s(16 * 9 * 3), n(16 * 9); for (int y = 0; y < h; y += 2) for (int x = 0; x < w; x += 2) { const int k = y * 9 / h * 16 + x * 16 / w; n[k]++; for (int c = 0; c < 3; c++) s[k * 3 + c] += p[(size_t(y) * w + x) * 3 + c]; } for (size_t i = 0; i < s.size(); i++) s[i] /= std::max(1.0f, n[i / 3]); return s; }
    std::vector<uint8_t> before_; std::vector<float> glance_; double changed_ = 10;  // the frame before, its colours, and how much those changed last time
    film::Film& film() { if (!film_) { if (f_.filler.empty()) throw std::runtime_error("filling in frames needs FILM's file"); film_ = std::make_unique<film::Film>(q_, f_.filler); } return *film_; }
    static std::filesystem::path place(const std::string& s) { return std::filesystem::path(reinterpret_cast<const char8_t*>(s.c_str())); }
    // The latents after pass `stage` (1: made larger already; 2: finished), beside what they are for, so that another size is not taken for them.
    static void keep(const std::string& path, uint64_t stage, const std::vector<float>& y, const std::vector<float>& a) {
        if (path.empty()) return; const auto to = place(path); auto part = to; part += ".part"; { std::ofstream f(part, std::ios::binary); const uint64_t h[3]{stage, y.size(), a.size()}; f.write(reinterpret_cast<const char*>(h), 24); f.write(reinterpret_cast<const char*>(y.data()), std::streamsize(y.size() * 4)); f.write(reinterpret_cast<const char*>(a.data()), std::streamsize(a.size() * 4)); if (!f) return; } std::error_code no; std::filesystem::rename(part, to, no);
    }
    static int again(const std::string& path, std::vector<float>& y, std::vector<float>& a, size_t video, size_t sound) {
        if (path.empty()) return 0; std::ifstream f(place(path), std::ios::binary); uint64_t h[3]{}; if (!f.read(reinterpret_cast<char*>(h), 24) || h[0] < 1 || h[0] > 2 || h[1] != video || h[2] != sound) return 0; y.resize(video); a.resize(sound); if (f.read(reinterpret_cast<char*>(y.data()), std::streamsize(video * 4)) && f.read(reinterpret_cast<char*>(a.data()), std::streamsize(sound * 4))) return int(h[0]); y.clear(); a.clear(); return 0;
    }
    // The video's own rows; the first frame as firmly from its picture as it was held.
    static void settle(const Canvas& c, std::vector<float>& y) { y.resize(size_t(c.n) * LAT); for (size_t t = 0; t < size_t(c.n); t++) if (c.hold[t] > 0) for (size_t k = 0; k < LAT; k++) y[t * LAT + k] = y[t * LAT + k] * (1 - c.hold[t]) + c.clean[t * LAT + k] * c.hold[t]; }
    template <class On> Words read(const Request& r, const On& on) {
        const size_t V = size_t(WORDS) * VD, A = size_t(WORDS) * AD; Words w; auto path = std::filesystem::path(reinterpret_cast<const char8_t*>(r.words.c_str())); std::vector<sycl::half> h(V + A);
        if (!r.words.empty()) { std::ifstream f(path, std::ios::binary); if (f && f.read(reinterpret_cast<char*>(h.data()), std::streamsize(h.size() * 2)) && f.peek() == EOF) { w.video.assign(h.begin(), h.begin() + ptrdiff_t(V)); w.sound.assign(h.begin() + ptrdiff_t(V), h.end()); return w; } }
        Reader e(q_, f_.encoder, f_.model); w = e.read(r.prompt, [&](int i, int n) { on("prompt", i, n); return true; }); for (size_t i = 0; i < h.size(); i++) h[i] = i < V ? w.video[i] : w.sound[i - V]; std::copy_n(h.begin(), V, w.video.begin()); std::copy_n(h.begin() + ptrdiff_t(V), A, w.sound.begin()); if (r.words.empty()) return w;  // rounded as in the file, so that a seed gives the same video again
        auto part = path; part += ".part"; { std::ofstream f(part, std::ios::binary); f.write(reinterpret_cast<const char*>(h.data()), std::streamsize(h.size() * 2)); if (!f) return w; } std::error_code no; std::filesystem::rename(part, path, no); return w;
    }
    sycl::queue q_; uint64_t reserve_ = 768 * MiB;  // what was found to work also holds for the next video
    VideoFiles f_; std::unique_ptr<Model> model_; std::unique_ptr<Frames> frames_; std::unique_ptr<film::Film> film_;
};
} // namespace b4a::video
