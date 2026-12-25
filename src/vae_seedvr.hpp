// SeedVR2's image encoder and decoder on the card, for single pictures. The network follows ByteDance-Seed/SeedVR (Apache-2.0, models/video_vae_v3); it is a video VAE whose
// convolutions see a single picture as the same frame over and over, so their weights are added up over time (Coder::conv) and what remains is FLUX.2's network in vae_flux2.hpp,
// with other steps between the sizes. Large pictures go through in tiles that overlap and are blended.
#pragma once
#include "vae_flux2.hpp"

namespace b4a::moss {
// Four times as many channels become twice the width and height: channel (2 dy + dx) C + c of a pixel goes to channel c of its part (dy, dx).
inline sycl::event unfold(sycl::queue& q, Picture a, Picture b) {
    const int H = b.h, W = a.w, C = b.c / 16; const size_t ra = a.row(), pa = a.plane(), rb = b.row(), pb = b.plane(); const half* A = a.p; half* B = b.p;
    return launch<1, 0>(q, size_t(C) * H, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const int id = int(it.get_global_linear_id()), c = id / H, y = id % H; const half *l = A + size_t(y % 2 * 2 * C + c) * pa + size_t(y / 2 + 1) * ra + 16, *r = l + size_t(C) * pa; half* o = B + size_t(c) * pb + size_t(y + 1) * rb + 16;
        for (int x = 0; x < W; x += 2) { es::simd<half, 32> u = loadh<32>(l + x * 16), v = loadh<32>(r + x * 16); es::simd<half, 64> z; z.template select<16, 1>(0) = u.template select<16, 1>(0); z.template select<16, 1>(16) = v.template select<16, 1>(0); z.template select<16, 1>(32) = u.template select<16, 1>(16); z.template select<16, 1>(48) = v.template select<16, 1>(16); storeh64(o + x * 32, z); } });
}

// Tiles along one side, all of one size, in latent pixels: a multiple of 8, at least OVER in common with the next.
struct Tiles { static constexpr int MOST = 144, OVER = 16; int size = 0; std::vector<int> at;
    explicit Tiles(int n) { int k = 1; while (true) { size = std::min(n, ((n + (k - 1) * OVER + k - 1) / k + 7) / 8 * 8); if (size <= MOST) break; k++; } for (int i = 0; i < k; i++) at.push_back(k == 1 ? 0 : int(std::lround(double(i) * (n - size) / (k - 1)))); }
    // How much tile i counts at its place p, in steps of 1 / unit latent pixels: it rises over what it shares with the one before and falls over what it shares with the next.
    float weight(size_t i, int p, int unit) const { float w = 1.0f; if (i) { const int o = (at[i - 1] + size - at[i]) * unit; w = std::min(w, (p + 0.5f) / o); } if (i + 1 < at.size()) { const int o = (at[i] + size - at[i + 1]) * unit; w = std::min(w, (size * unit - p - 0.5f) / o); } return w; } };

constexpr float SEED_SCALE = 0.9152f;
class SeedDecoder : public Coder {
public:
    SeedDecoder(sycl::queue q, const std::string& path) : Coder(std::move(q), path, "decoder", false) {
        if (in_.in != 16 || out_.out != 16) throw std::runtime_error(path + " is not SeedVR2's VAE");
        for (int l = 0; l < 4; l++) { const std::string p = "decoder.up." + std::to_string(l) + "."; for (int i = 0; i < 3; i++) up_[l][i] = res(p + "block." + std::to_string(i));
            // The first two steps also double the frames; of a single one, only the first of each two counts.
            if (l) { const std::string n = p + "upsamplers.0.upscale_conv"; const auto& d = f_.at(n + ".weight").dims; const int C = int(d.at(1)), T = int(d[0]) / (4 * C); std::vector<int> rows; for (int k = 0; k < 4; k++) for (int c = 0; c < C; c++) rows.push_back(k * T * C + c); wide_[l] = conv(n, rows); grow_[l] = conv(p + "upsample.conv"); } }
    }
    // latent: [16][h][w], both sides multiples of 8. row(y, line) gets each line of the picture once, from the top: [8 w][3], -1 .. 1.
    void decode(const float* latent, int h, int w, const std::function<void(int, const float*)>& row, const std::function<bool(int, int)>& step = {}) {
        if (h < 8 || w < 8 || h % 8 || w % 8) throw std::runtime_error("the picture's sides must be multiples of 64 pixels");
        const Tiles ty(h), tx(w); const int H = ty.size, W = tx.size, n = int(ty.at.size() * tx.at.size()); Memory m(q_); half* p[3]; room(m, std::max(size_t(256) * (H * 8 + 2) * (W * 8 + 2), size_t(512) * (H * 4 + 2) * (W * 4 + 2)), H * 8, p);
        const size_t R = size_t(w) * 8 * 3; std::vector<float> sum(R * H * 8, 0.0f); int done = 0;  // the lines the current row of tiles covers, from line `done` on
        for (size_t i = 0; i < ty.at.size(); i++) {
            for (size_t j = 0; j < tx.at.size(); j++) { if (step && !step(int(i * tx.at.size() + j), n)) return; const auto v = tile(latent, h, w, ty.at[i], tx.at[j], H, W, p); const Picture o{nullptr, 16, H * 8, W * 8};
                for (int y = 0; y < H * 8; y++) { const float wy = ty.weight(i, y, 8); float* to = &sum[size_t(ty.at[i] * 8 + y - done) * R + tx.at[j] * 24]; const sycl::half* from = &v[size_t(y + 1) * o.row() + 16]; for (int x = 0; x < W * 8; x++) { const float k = wy * tx.weight(j, x, 8); for (int c = 0; c < 3; c++) { const float f = from[x * 16 + c]; if (!std::isfinite(f)) throw std::runtime_error("the image decoder met a value beyond fp16's range"); to[x * 3 + c] += k * f; } } } }
            const int next = i + 1 < ty.at.size() ? ty.at[i + 1] * 8 : h * 8; for (int y = done; y < next; y++) row(y, &sum[size_t(y - done) * R]); std::copy(sum.begin() + size_t(next - done) * R, sum.end(), sum.begin()); std::fill(sum.end() - size_t(next - done) * R, sum.end(), 0.0f); done = next; }
    }
private:
    std::vector<sycl::half> tile(const float* latent, int h, int w, int y0, int x0, int H, int W, half* const (&p)[3]) {
        tmp_ = p[1]; other_ = p[2]; Picture x{p[0], 512, H, W};
        { Picture z{p[1], 16, H, W}; std::vector<sycl::half> v(z.size(), sycl::half(0.0f)); for (int c = 0; c < 16; c++) for (int y = 0; y < H; y++) for (int k = 0; k < W; k++) v[size_t(y + 1) * z.row() + (k + 1) * 16 + c] = latent[(size_t(c) * h + y0 + y) * w + x0 + k] / SEED_SCALE; q_.memcpy(z.p, v.data(), v.size() * 2).wait_and_throw(); convolve<3, false>(q_, in_.w, in_.b, z, x); }
        x = block(mid_[0], x); middle(x); x = block(mid_[1], x);
        for (int l = 3; l >= 0; l--) { for (auto& r : up_[l]) x = block(r, x);
            if (l) { Picture many{tmp_, x.c * 4, x.h, x.w}, big{other_, x.c, x.h * 2, x.w * 2}; convolve<1, false>(q_, wide_[l].w, wide_[l].b, x, many); unfold(q_, many, big); clear_border(q_, big); x.h *= 2; x.w *= 2; convolve<3, false>(q_, grow_[l].w, grow_[l].b, big, x); } }
        Picture t = curve(on_, x), o{other_, 16, x.h, x.w}; convolve<3, false>(q_, out_.w, out_.b, t, o); return fetch(o);
    }
    Conv wide_[4], grow_[4]; Res up_[4][3];
};

class SeedEncoder : public Coder {
public:
    SeedEncoder(sycl::queue q, const std::string& path) : Coder(std::move(q), path, "encoder", false) {
        if (out_.out != 32) throw std::runtime_error(path + " is not SeedVR2's VAE");
        for (int l = 0; l < 4; l++) { const std::string p = "encoder.down." + std::to_string(l) + "."; for (int i = 0; i < 2; i++) down_[l][i] = res(p + "block." + std::to_string(i)); if (l < 3) shrink_[l] = conv(p + "downsample.conv"); }
    }
    // rgb: [8 h][8 w][3], -1 .. 1. Returns [16][h][w], the middle of what the encoder thinks possible. h and w are multiples of 8.
    std::vector<float> encode(const float* rgb, int h, int w, const std::function<bool(int, int)>& step = {}) {
        if (h < 8 || w < 8 || h % 8 || w % 8) throw std::runtime_error("the picture's sides must be multiples of 64 pixels");
        const Tiles ty(h), tx(w); const int H = ty.size * 8, W = tx.size * 8, n = int(ty.at.size() * tx.at.size()); Memory m(q_); half* p[3]; room(m, std::max(size_t(128) * (H + 2) * (W + 2), size_t(256) * (H / 2 + 2) * (W / 2 + 2)), H, p); std::vector<float> all(size_t(16) * h * w, 0.0f);
        for (size_t i = 0; i < ty.at.size(); i++) for (size_t j = 0; j < tx.at.size(); j++) { if (step && !step(int(i * tx.at.size() + j), n)) return {};
            tmp_ = p[1]; other_ = p[2]; Picture x{p[0], 128, H, W}; const int y0 = ty.at[i] * 8, x0 = tx.at[j] * 8;
            { Picture z{p[1], 16, H, W}; std::vector<sycl::half> v(z.size(), sycl::half(0.0f)); for (int y = 0; y < H; y++) for (int k = 0; k < W; k++) for (int c = 0; c < 3; c++) v[size_t(y + 1) * z.row() + (k + 1) * 16 + c] = rgb[(size_t(y0 + y) * w * 8 + x0 + k) * 3 + c]; q_.memcpy(z.p, v.data(), v.size() * 2).wait_and_throw(); convolve<3, false>(q_, in_.w, in_.b, z, x); }
            for (int l = 0; l < 4; l++) { for (auto& r : down_[l]) x = block(r, x);
                if (l < 3) { clear_border(q_, x); Picture y{other_, x.c, x.h, x.w}; convolve<3, false>(q_, shrink_[l].w, shrink_[l].b, x, y); x.h /= 2; x.w /= 2; halve(q_, y, x); } }
            x = block(mid_[0], x); middle(x); x = block(mid_[1], x); Picture t = curve(on_, x), o{other_, 32, x.h, x.w}; convolve<3, false>(q_, out_.w, out_.b, t, o); const auto v = fetch(o);
            for (int y = 0; y < x.h; y++) for (int k = 0; k < x.w; k++) { const float f = ty.weight(i, y, 1) * tx.weight(j, k, 1) * SEED_SCALE; for (int c = 0; c < 16; c++) { const float a = v[size_t(y + 1) * o.row() + (k + 1) * 16 + c]; if (!std::isfinite(a)) throw std::runtime_error("the image encoder met a value beyond fp16's range"); all[(size_t(c) * h + ty.at[i] + y) * w + tx.at[j] + k] += f * a; } } }
        return all;
    }
private:
    Conv shrink_[3]; Res down_[4][2];
};
} // namespace b4a::moss
