// Qwen-Image's VAE on the card, for single pictures: 16 channels of an eighth of the picture's width and height. Its convolutions reach back in time; a single picture has nothing before it,
// so only their last slice counts. Follows Hugging Face diffusers' autoencoder_kl_qwenimage.py (Apache-2.0, after the Wan team's); the code is our own. The convolutions are FLUX.2's.
#pragma once
#include "vae_flux2.hpp"

namespace b4a::anima {
using namespace moss;
constexpr int Z = 16;
constexpr float Z_MEAN[Z] = {-0.7571f, -0.7089f, -0.9113f, 0.1075f, -0.1745f, 0.9653f, -0.1517f, 1.5508f, 0.4134f, -0.0715f, 0.5517f, -0.3632f, -0.1922f, -0.9497f, 0.2503f, -0.2921f};
constexpr float Z_DEV[Z] = {2.8184f, 1.4541f, 2.3275f, 2.6558f, 1.2196f, 1.7708f, 2.6052f, 2.0743f, 3.2687f, 2.1526f, 2.8652f, 1.5579f, 1.6382f, 1.1253f, 2.8251f, 1.916f};

// Every pixel's channels get length 1, then their factors (which hold the root of the number of channels). CURVE: x / (1 + exp(-x)).
template <bool CURVE> sycl::event level(sycl::queue& q, Picture a, const float* mul, Picture b) {
    const int H = a.h, W = a.w / 4, KB = a.c / 16; const size_t R = a.row(), P = a.plane(); const half* p = a.p; half* o = b.p; if (a.w % 4) throw std::runtime_error("a picture of this size has no kernel");
    return launch<1, 0>(q, size_t(H) * W, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const int id = int(it.get_global_linear_id()); const size_t at = size_t(id / W + 1) * R + size_t(id % W * 4 + 1) * 16; es::simd<float, 4> r = 1e-20f;
        for (int k = 0; k < KB; k++) { es::simd<float, 64> v = es::convert<float>(loadh<64>(p + k * P + at)); v *= v;
#pragma unroll
            for (int i = 0; i < 4; i++) { es::simd<float, 1> s = es::reduce<float>(es::simd<float, 16>(v.template select<16, 1>(i * 16)), std::plus<>()); r.template select<1, 1>(i) += s; } }
        r = es::rsqrt(r); es::simd<float, 64> f;
#pragma unroll
        for (int i = 0; i < 4; i++) { const float one = r[i]; f.template select<16, 1>(i * 16) = one; }
        for (int k = 0; k < KB; k++) { es::simd<float, 16> m = loadf<16>(mul + k * 16); es::simd<float, 64> v = es::convert<float>(loadh<64>(p + k * P + at)) * f;
#pragma unroll
            for (int i = 0; i < 4; i++) v.template select<16, 1>(i * 16) *= m;
            if constexpr (CURVE) { es::simd<float, 64> e = es::exp(es::max(es::min(es::simd<float, 64>(-v), es::simd<float, 64>(80.0f)), es::simd<float, 64>(-80.0f))); v *= es::inv(es::simd<float, 64>(e + 1.0f)); } storeh64(o + k * P + at, es::convert<half>(v)); } });
}

// What the encoder and the decoder share: the weights' layout, norms, blocks, and the attention layer in the middle.
class Coder {
protected:
    struct Conv { half* w = nullptr; float* b = nullptr; int in = 0, out = 0; }; struct Res { float *n1 = nullptr, *n2 = nullptr; Conv c1, c2, skip; };
    Coder(sycl::queue q, const std::string& path, const std::string& side) : q_(std::move(q)), mem_(q_), f_(path) {
        if (!f_.find(side + ".middle.1.to_qkv.weight") || !f_.find("conv2.weight") || f_.at("conv2.weight").dims.at(0) != Z) throw std::runtime_error(path + " is not Qwen-Image's VAE");
        in_ = conv(side + ".conv1"); mid_[0] = res(side + ".middle.0"); mid_[1] = res(side + ".middle.2"); an_ = norm(side + ".middle.1.norm.gamma"); on_ = norm(side + ".head.0.gamma"); out_ = conv(side + ".head.2");
        // The kernel for the middle's attention has 512 channels; the 128 that are missing stay zero, and the queries make up for its other scale.
        const auto w = f_.floats(side + ".middle.1.to_qkv.weight"), b = f_.floats(side + ".middle.1.to_qkv.bias"), pw = f_.floats(side + ".middle.1.proj.weight"); if (w.size() != 3 * M * M || pw.size() != M * M) throw std::runtime_error(path + " has an unexpected size");
        for (size_t i = 0; i < 3; i++) { const float f = i ? 1.0f : float(std::sqrt(512.0 / M)); std::vector<float> v(512 * M, 0.0f), c(512, 0.0f); for (size_t k = 0; k < M * M; k++) v[k] = w[i * M * M + k] * f; for (size_t k = 0; k < M; k++) c[k] = b[i * M + k] * f; aw_[i] = mem_.put<half>(pack_half(v.data(), 512, M, false)); ab_[i] = mem_.put<float>(c); }
        std::vector<float> v(M * 512, 0.0f); for (size_t r = 0; r < M; r++) std::copy_n(&pw[r * M], M, &v[r * 512]); aw_[3] = mem_.put<half>(pack_half(v.data(), M, 512, false)); ab_[3] = mem_.put<float>(f_.floats(side + ".middle.1.proj.bias")); q_.wait_and_throw();
    }
    static constexpr size_t M = 384;
    float* norm(const std::string& n) { auto w = f_.floats(n); if (w.size() % 16) throw std::runtime_error(n + " has an unexpected size"); const float r = float(std::sqrt(double(w.size()))); for (auto& v : w) v *= r; return mem_.put<float>(w); }
    Conv conv(const std::string& n) { auto d = f_.at(n + ".weight").dims; auto w = f_.floats(n + ".weight"), b = f_.floats(n + ".bias");
        if (d.size() == 5) { const size_t T = d[2], S = d[3] * d[4]; std::vector<float> v(d[0] * d[1] * S); for (size_t i = 0; i < d[0] * d[1]; i++) std::copy_n(&w[(i * T + T - 1) * S], S, &v[i * S]); w = std::move(v); d.erase(d.begin() + 2); }
        if (d.size() != 4 || d[2] != d[3] || (d[2] != 1 && d[2] != 3) || b.size() != d[0]) throw std::runtime_error(n + " has an unexpected size"); const size_t S = d[2] * d[3], L = d[1], K = (L + 15) / 16 * 16, N = (d[0] + 15) / 16 * 16; b.resize(N, 0.0f); std::vector<uint16_t> o(N * K * S, 0);
        for (size_t r = 0; r < d[0]; r++) for (size_t k = 0; k < L; k++) for (size_t s = 0; s < S; s++) { const sycl::half v = w[(r * L + k) * S + s]; std::memcpy(&o[((r / 8 * S + s) * (K / 16) + k / 16) * 128 + k % 16 / 2 * 16 + r % 8 * 2 + k % 2], &v, 2); } return {mem_.put<half>(o), mem_.put<float>(b), int(K), int(N)}; }
    Res res(const std::string& p) { Res r{norm(p + ".residual.0.gamma"), norm(p + ".residual.3.gamma"), conv(p + ".residual.2"), conv(p + ".residual.6"), {}}; if (f_.find(p + ".shortcut.weight")) r.skip = conv(p + ".shortcut"); return r; }
    Picture curve(const float* n, const Picture& x) { Picture t{tmp_, x.c, x.h, x.w}; level<true>(q_, x, n, t); clear_border(q_, t); return t; }
    Picture block(const Res& r, Picture x) {
        Picture h{other_, r.c1.out, x.h, x.w}; convolve<3, false>(q_, r.c1.w, r.c1.b, curve(r.n1, x), h); Picture t = curve(r.n2, h);
        if (!r.skip.w) { convolve<3, true>(q_, r.c2.w, r.c2.b, t, x); return x; }
        Picture y{other_, r.c2.out, x.h, x.w}; convolve<1, false>(q_, r.skip.w, r.skip.b, x, y); convolve<3, true>(q_, r.c2.w, r.c2.b, t, y); other_ = x.p; return y;  // the inner result is in the scratch picture by now, so its place can take the sum
    }
    void middle(Picture& x) {
        const int P = x.h * x.w, T = (P + 255) / 256 * 256; const size_t S = size_t(T) * 512; Memory m(q_); half *r = m.dev<half>(S), *qr = m.dev<half>(S), *k = m.dev<half>(S), *v = m.dev<half>(S), *ks = m.dev<half>(S); bf16* vs = m.dev<bf16>(S); Picture t{tmp_, x.c, x.h, x.w}; level<false>(q_, x, an_, t);
        q_.fill(r, half(0.0f), S); rows<false>(q_, t, r); half* to[] = {qr, k, v}; for (int i = 0; i < 3; i++) dense<Out::Half>(q_, aw_[i], ab_[i], r, int(M), 512, T, to[i]); pack_mid(q_, k, v, T, ks, vs); attend_mid(q_, qr, ks, vs, P, T, k); dense<Out::Half>(q_, aw_[3], ab_[3], k, 512, int(M), T, r); rows<true>(q_, x, r); q_.wait_and_throw();
    }
    sycl::queue q_; Memory mem_; SafeTensors f_; Conv in_, out_; Res mid_[2]; float *an_, *on_, *ab_[4]; half *aw_[4], *tmp_ = nullptr, *other_ = nullptr;
public:
    size_t vram() const { return mem_.used; }
};

class Decoder : public Coder {
public:
    Decoder(sycl::queue q, const std::string& path) : Coder(std::move(q), path, "decoder") {
        pw_ = f_.floats("conv2.weight"); pb_ = f_.floats("conv2.bias"); for (int i = 0; i < 15; i++) { const std::string p = "decoder.upsamples." + std::to_string(i); if (i % 4 == 3) grow_[i / 4] = conv(p + ".resample.1"); else up_[i] = res(p); } q_.wait_and_throw();
    }
    // latent: [16][h][w] as the picture model leaves it. Returns [8 h][8 w][3], 0 .. 1 if nothing is cut off; h and w are multiples of 8.
    std::vector<float> values(const float* latent, int h, int w) {
        if (h < 8 || w < 8 || h % 8 || w % 8) throw std::runtime_error("the picture's sides must be multiples of 64 pixels"); Memory m(q_); const size_t H = h, W = w;
        const size_t most = std::max({M * (H * 4 + 2) * (W * 4 + 2), size_t(192) * (H * 8 + 2) * (W * 8 + 2)}); half* p[3]; for (auto& x : p) x = m.dev<half>(most); tmp_ = p[1]; other_ = p[2]; Picture x{p[0], int(M), h, w};
        { Picture z{tmp_, Z, h, w}; std::vector<sycl::half> v(z.size(), sycl::half(0.0f)); for (size_t k = 0; k < H * W; k++) { float u[Z]; for (int c = 0; c < Z; c++) u[c] = latent[c * H * W + k] * Z_DEV[c] + Z_MEAN[c]; for (int n = 0; n < Z; n++) { float s = pb_[n]; for (int c = 0; c < Z; c++) s += pw_[n * Z + c] * u[c]; v[(k / W + 1) * z.row() + (k % W + 1) * 16 + n] = s; } }
          q_.memcpy(z.p, v.data(), v.size() * 2).wait_and_throw(); convolve<3, false>(q_, in_.w, in_.b, z, x); }
        x = block(mid_[0], x); middle(x); x = block(mid_[1], x);
        for (int i = 0; i < 15; i++) { if (i % 4 != 3) { x = block(up_[i], x); continue; }
            Picture big{tmp_, x.c, x.h * 2, x.w * 2}, y{other_, grow_[i / 4].out, x.h * 2, x.w * 2}; enlarge(q_, x, big); clear_border(q_, big); convolve<3, false>(q_, grow_[i / 4].w, grow_[i / 4].b, big, y); other_ = x.p; x = y; }
        Picture o{other_, 16, x.h, x.w}; convolve<3, false>(q_, out_.w, out_.b, curve(on_, x), o); std::vector<sycl::half> v(o.size()); q_.memcpy(v.data(), o.p, v.size() * 2).wait_and_throw(); q_.throw_asynchronous();
        std::vector<float> rgb(size_t(x.h) * x.w * 3); for (int y = 0; y < x.h; y++) for (int k = 0; k < x.w; k++) for (int c = 0; c < 3; c++) { const float s = float(v[size_t(y + 1) * o.row() + (k + 1) * 16 + c]) * 0.5f + 0.5f; if (!std::isfinite(s)) throw std::runtime_error("the image decoder met a value beyond fp16's range"); rgb[(size_t(y) * x.w + k) * 3 + c] = s; }
        return rgb;
    }
    std::vector<uint8_t> decode(const float* latent, int h, int w) { const auto v = values(latent, h, w); std::vector<uint8_t> o(v.size()); for (size_t i = 0; i < v.size(); i++) o[i] = uint8_t(std::lround(std::clamp(v[i], 0.0f, 1.0f) * 255.0f)); return o; }
private:
    std::vector<float> pw_, pb_; Conv grow_[3]; Res up_[15];
};

class Encoder : public Coder {
public:
    Encoder(sycl::queue q, const std::string& path) : Coder(std::move(q), path, "encoder") {
        qw_ = f_.floats("conv1.weight"); qb_ = f_.floats("conv1.bias"); if (qw_.size() != 4 * Z * Z || qb_.size() != 2 * Z) throw std::runtime_error(path + " is not Qwen-Image's VAE");
        for (int i = 0; i < 11; i++) { const std::string p = "encoder.downsamples." + std::to_string(i); if (i % 3 == 2) shrink_[i / 3] = conv(p + ".resample.1"); else down_[i] = res(p); } q_.wait_and_throw();
    }
    // rgb: [8 h][8 w][3], 0 .. 255. Returns [16][h][w], as the picture model works on it: the middle of what the encoder thinks possible. h and w are multiples of 8.
    std::vector<float> encode(const uint8_t* rgb, int h, int w) {
        if (h < 8 || w < 8 || h % 8 || w % 8) throw std::runtime_error("the picture's sides must be multiples of 64 pixels"); const int H = h * 8, W = w * 8; Memory m(q_); half* p[3]; for (auto& x : p) x = m.dev<half>(std::max(size_t(96) * (H + 2) * (W + 2), M * (H / 4 + 2) * (W / 4 + 2))); tmp_ = p[1]; other_ = p[2]; Picture x{p[0], in_.out, H, W};
        { Picture z{tmp_, 16, H, W}; std::vector<sycl::half> v(z.size(), sycl::half(0.0f)); for (int y = 0; y < H; y++) for (int k = 0; k < W; k++) for (int c = 0; c < 3; c++) v[size_t(y + 1) * z.row() + (k + 1) * 16 + c] = rgb[(size_t(y) * W + k) * 3 + c] / 127.5f - 1.0f; q_.memcpy(z.p, v.data(), v.size() * 2).wait_and_throw(); convolve<3, false>(q_, in_.w, in_.b, z, x); }
        for (int i = 0; i < 11; i++) { if (i % 3 != 2) { x = block(down_[i], x); continue; } const Conv& c = shrink_[i / 3]; clear_border(q_, x); Picture y{other_, x.c, x.h, x.w}; convolve<3, false>(q_, c.w, c.b, x, y); x.h /= 2; x.w /= 2; halve(q_, y, x); }
        x = block(mid_[0], x); middle(x); x = block(mid_[1], x); Picture o{other_, 2 * Z, x.h, x.w}; convolve<3, false>(q_, out_.w, out_.b, curve(on_, x), o); std::vector<sycl::half> v(o.size()); q_.memcpy(v.data(), o.p, v.size() * 2).wait_and_throw(); q_.throw_asynchronous();
        std::vector<float> latent(size_t(Z) * h * w); for (int y = 0; y < h; y++) for (int k = 0; k < w; k++) for (int c = 0; c < Z; c++) { float s = qb_[c]; for (int n = 0; n < 2 * Z; n++) s += qw_[c * 2 * Z + n] * float(v[size_t(n / 16) * o.plane() + size_t(y + 1) * o.row() + (k + 1) * 16 + n % 16]); s = (s - Z_MEAN[c]) / Z_DEV[c]; if (!std::isfinite(s)) throw std::runtime_error("the image encoder met a value beyond fp16's range"); latent[(size_t(c) * h + y) * w + k] = s; }
        return latent;
    }
private:
    std::vector<float> qw_, qb_; Conv shrink_[3]; Res down_[11];
};
} // namespace b4a::anima
