// How well FILM fills in frames that were left out. Usage: bench_film MODEL IN.rgb H W OUT_PREFIX, IN.rgb being the frames of a video as bytes [n][H][W][3].
// For 2, 4 and 8 times as many frames: keeps every 2nd, 4th or 8th, fills in the others, at once or by halving again and again, and tells how near they are to the real ones. The videos go to OUT_PREFIX-2.rgb and so on ("h": halved).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include "engine_film.hpp"
using namespace b4a; using Picture = std::vector<uint8_t>;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static double noise(const uint8_t* a, const uint8_t* b, size_t n) { double d = 0; for (size_t i = 0; i < n; i++) { const double e = double(a[i]) - b[i]; d += e * e; } return 10 * std::log10(65025.0 / std::max(d / n, 1e-3)); }
static void halve(film::Film& e, const Picture& a, const Picture& b, int h, int w, int n, Picture* out) { if (n < 2) return; e.forget(); e.next(a.data(), h, w); e.next(b.data(), h, w); out[n / 2] = e.between(0.5f); const Picture m = out[n / 2]; halve(e, a, m, h, w, n / 2, out); halve(e, m, b, h, w, n / 2, out + n / 2); }
// How far things move from one kept frame to the next, in pixels: the middle value, and the one that 99 of 100 places stay below; and the share of places where the way there and the way back do not fit together (off by more than 1 pixel and a tenth of the way).
struct Moves { double middle, most, apart; };
static Moves moves(const std::vector<float>& a, const std::vector<float>& b, int h, int w, int W) {
    std::vector<float> far_; size_t odd = 0, n = 0; for (int y = 0; y < h; y += 2) for (int x = 0; x < w; x += 2) { const float *p = &a[(size_t(y) * W + x) * 2], m = std::hypot(p[0], p[1]); far_.push_back(m); n++; const int X = int(std::lround(x + p[0])), Y = int(std::lround(y + p[1])); if (X < 0 || Y < 0 || X >= w || Y >= h) continue; const float* q = &b[(size_t(Y) * W + X) * 2]; odd += std::hypot(p[0] + q[0], p[1] + q[1]) > 1 + 0.1f * m; }
    std::sort(far_.begin(), far_.end()); return {far_[n / 2], far_[n * 99 / 100], double(odd) / double(n)};
}
int main(int c, char** v) try {
    if (c < 6) return 2; std::thread([] { std::this_thread::sleep_for(std::chrono::seconds(300)); fputs("stopped: over the time limit\n", stderr); std::_Exit(3); }).detach(); const int h = std::stoi(v[3]), w = std::stoi(v[4]); const size_t size = size_t(h) * w * 3; std::ifstream f(v[2], std::ios::binary); std::vector<Picture> real; for (Picture p(size); f.read(reinterpret_cast<char*>(p.data()), std::streamsize(size));) real.push_back(p);
    film::Film e(moss::open_unit(), v[1]); printf("%zu frames of %d x %d\n", real.size(), w, h);
    for (int k : {2, 4, 8}) for (int halved = 0; halved < (k > 2 ? 2 : 1); halved++) { const int last = (int(real.size()) - 1) / k * k; std::vector<Picture> out(last + 1); const double t = now(); double apart = 0; std::vector<Moves> way; e.forget();
        for (int i = 0; i <= last; i += k) { out[i] = real[i]; if (halved) { if (i) halve(e, real[i - k], real[i], h, w, k, &out[i - k]); } else { e.next(real[i].data(), h, w); if (i) for (int j = 1; j < k; j++) out[i - k + j] = e.between(float(j) / k); if (i) { const double z = now(); way.push_back(moves(e.flow(false), e.flow(true), h, w, (w + 63) / 64 * 64)); apart += now() - z; } } }
        const double s = now() - t - apart; double sum = 0, low = 99, same = 0; int n = 0, at = 0; for (int i = 0; i < last; i++) if (i % k) { const double p = noise(out[i].data(), real[i].data(), size); sum += p; n++; if (p < low) { low = p; at = i; } same += noise(real[i / k * k].data(), real[i].data(), size); }
        printf("%dx %-7s %.3f s for each frame made; mean %.2f dB, worst %.2f dB (frame %d); repeating the frame before instead: %.2f dB\n", k, halved ? "halved" : "at once", s / n, sum / n, low, at, same / n); fflush(stdout);
        if (!halved) { std::ofstream t2(std::string(v[5]) + "-" + std::to_string(k) + ".csv"); t2 << "frame,middle,most,apart,mean,worst,same\n"; for (size_t g = 0; g < way.size(); g++) { double m = 0, l = 99, r = 0; for (int j = 1; j < k; j++) { const size_t i = g * k + j; const double p = noise(out[i].data(), real[i].data(), size); m += p / (k - 1); l = std::min(l, p); r += noise(real[g * k].data(), real[i].data(), size) / (k - 1); } t2 << g * k << ',' << way[g].middle << ',' << way[g].most << ',' << way[g].apart << ',' << m << ',' << l << ',' << r << '\n'; } }
        std::ofstream o(std::string(v[5]) + "-" + std::to_string(k) + (halved ? "h" : "") + ".rgb", std::ios::binary); for (const auto& p : out) o.write(reinterpret_cast<const char*>(p.data()), std::streamsize(size)); }
    return 0;
} catch (const std::exception& e) { fprintf(stderr, "error: %s\n", e.what()); return 1; }
