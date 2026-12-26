// LTX-2.5's reader of prompts: Gemma 4 with 12 billion weights from its int8 .safetensors file, and the two small transformers ("connectors") that turn what it gives into the rows the
// video model reads. All 48 layers of Gemma would take 11 GB; a prompt passes once and its result is kept on disk, so each layer comes from the file, runs and makes room for the next.
// Gemma follows Hugging Face transformers' modeling_gemma4_unified.py, the connectors diffusers' condition_embedder_ltx2.py (both Apache-2.0); the code is our own.
#pragma once
#include <future>
#include "engine_video.hpp"
#include "tokens_gemma.hpp"

namespace b4a::video {
constexpr int GD = 3840, GF = 15360, GL = 48, GH = 16;  // width, width of the wide layer, layers, heads

// Queries, keys or values, [token][heads][HD]: each head's row gets length 1 per channel, then its factors w and its turn, [token][cos of HD / 2 | sin of HD / 2], where they are given.
template <int HD> sycl::event gemma_rows(sycl::queue& q, const half* in, int heads, const float* w, const float* rope, int T, half* out) {
    return launch<1, 0>(q, size_t(T) * heads, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const int id = int(it.get_global_linear_id()), t = id / heads; const half* X = in + size_t(id) * HD; half* O = out + size_t(id) * HD; es::simd<float, 64> sum = 0.0f;
        for (int c = 0; c < HD; c += 64) { es::simd<float, 64> v = es::convert<float>(loadh<64>(X + c)); sum += v * v; } es::simd<float, 1> m = es::reduce<float>(sum, std::plus<>()) * (1.0f / HD) + 1e-6f; m = es::rsqrt(m); const float r = m[0]; const float* R = rope + size_t(t) * HD;
        for (int c = 0; c < HD / 2; c += 64) { es::simd<float, 64> a = es::convert<float>(loadh<64>(X + c)) * r, b = es::convert<float>(loadh<64>(X + HD / 2 + c)) * r; if (w) { a *= loadf<64>(w + c); b *= loadf<64>(w + HD / 2 + c); }
            if (rope) { es::simd<float, 64> co = loadf<64>(R + c), si = loadf<64>(R + HD / 2 + c), x = a * co - b * si; b = b * co + a * si; a = x; }
            es::simd<half, 64> o = es::convert<half>(a); es::block_store<uint32_t, 32>(reinterpret_cast<uint32_t*>(O + c), es::simd<uint32_t, 32>(o.template bit_cast_view<uint32_t>()), es::properties{es::alignment<4>}); o = es::convert<half>(b); es::block_store<uint32_t, 32>(reinterpret_cast<uint32_t*>(O + HD / 2 + c), es::simd<uint32_t, 32>(o.template bit_cast_view<uint32_t>()), es::properties{es::alignment<4>}); } });
}
// Each token looks at itself and those before it. One thread sums 256 channels of one token and head; the best score so far is kept, so that no exponential grows too large. KH: heads of the keys and values.
template <int HD, int KH> sycl::event gemma_attend(sycl::queue& q, const half* qs, const half* ks, const half* vs, int T, half* out) {
    constexpr int P = HD / 256; return launch<1, 0>(q, size_t(T) * GH * P, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const int id = int(it.get_global_linear_id()), part = id % P, row = id / P, t = row / GH, kh = row % GH / (GH / KH); es::simd<half, HD> x;
#pragma unroll
        for (int i = 0; i < HD; i += 64) x.template select<64, 1>(i) = loadh<64>(qs + size_t(row) * HD + i);
        es::simd<float, 256> v = 0.0f; float best = -1e30f, sum = 0;
        for (int k = 0; k <= t; k++) { const size_t at = (size_t(k) * KH + kh) * HD; es::simd<float, 64> s = 0.0f;
#pragma unroll
            for (int i = 0; i < HD; i += 64) s += es::convert<float>(es::simd<half, 64>(x.template select<64, 1>(i))) * es::convert<float>(loadh<64>(ks + at + i));
            const float f = es::reduce<float>(s, std::plus<>()), top = f > best ? f : best; if (top > best) { es::simd<float, 1> d = best - top; d = es::exp(es::max(d, es::simd<float, 1>(-86.0f))); const float l = d[0]; v *= l; sum *= l; best = top; }
            if (f - best < -86.0f) continue; es::simd<float, 1> e = f - best; e = es::exp(e); const float p = e[0]; sum += p;
#pragma unroll
            for (int i = 0; i < 256; i += 64) v.template select<64, 1>(i) += es::convert<float>(loadh<64>(vs + at + part * 256 + i)) * p; }
        const float one = 1.0f / sum;
#pragma unroll
        for (int i = 0; i < 256; i += 64) { es::simd<float, 64> y = v.template select<64, 1>(i) * one; es::simd<half, 64> o = es::convert<half>(y); es::block_store<uint32_t, 32>(reinterpret_cast<uint32_t*>(out + size_t(row) * HD + part * 256 + i), es::simd<uint32_t, 32>(o.template bit_cast_view<uint32_t>()), es::properties{es::alignment<4>}); } });
}
inline sycl::event gemma_product(sycl::queue& q, const half* a, const half* b, int T, float* out) {
    return launch<1, 0>(q, size_t(T) * 15, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const size_t at = size_t(it.get_global_linear_id()) * 1024; for (int i = 0; i < 1024; i += 64) { es::simd<float, 64> y = es::convert<float>(loadh<64>(a + at + i)) * es::convert<float>(loadh<64>(b + at + i)); es::block_store<float, 64>(out + at + i, y, es::properties{es::alignment<4>}); } });
}
// x = (x + y / rms(y) * w) * by, and y becomes zero for the next sum
inline sycl::event gemma_join(sycl::queue& q, float* x, float* y, const float* w, float by, int T) {
    return launch<1, 0>(q, size_t(T), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const size_t at = size_t(it.get_global_linear_id()) * GD; es::simd<float, 64> sum = 0.0f, none = 0.0f; for (int c = 0; c < GD; c += 64) { es::simd<float, 64> v = loadf<64>(y + at + c); sum += v * v; }
        es::simd<float, 1> m = es::reduce<float>(sum, std::plus<>()) * (1.0f / GD) + 1e-6f; m = es::rsqrt(m); const float r = m[0];
        for (int c = 0; c < GD; c += 64) { es::simd<float, 64> v = loadf<64>(y + at + c) * r; v = (v * loadf<64>(w + c) + loadf<64>(x + at + c)) * by; es::block_store<float, 64>(x + at + c, v, es::properties{es::alignment<4>}); es::block_store<float, 64>(y + at + c, none, es::properties{es::alignment<4>}); } });
}

// From a prompt to the rows that the video model reads.
class Reader {
    struct Layer { M8 q, k, v, o, up, gate, down; size_t n1, n2, n3, n4, qn, kn; }; struct Block { Look look; Wide wide; }; struct Read { std::vector<uint8_t> bytes; float scale = 1; std::vector<float> after, wide_after; };
public:
    // text: Gemma's file. video: the transformer's, which holds the connectors.
    Reader(sycl::queue q, const std::string& text, const std::string& video) : q_(std::move(q)), way_(q_), f_(text), c_(video) {
        if (!f_.find("tokenizer_json") || !f_.find("text_embedding_projection.video_aggregate_embed.weight") || !f_.find("model.layers.47.mlp.up_proj.weight_scale")) throw std::runtime_error(text + " is not LTX-2.5's Gemma 4 in int8");
        for (const char* p : {"model.diffusion_model.", "diffusion_model.", ""}) { c_.prefix = p; if (c_.find("video_embeddings_connector.learnable_registers")) break; } if (!c_.find("audio_embeddings_connector.learnable_registers")) throw std::runtime_error(video + " lacks the two parts that prepare a prompt"); tokens_ = std::make_unique<GemmaTokens>(f_);
    }
    // As the model's own tokenizer has it, no token marks the start.
    std::vector<int> split(const std::string& prompt) const { size_t a = 0, b = prompt.size(); auto blank = [&](size_t i) { return std::isspace(static_cast<unsigned char>(prompt[i])) != 0; }; while (a < b && blank(a)) a++; while (b > a && blank(b - 1)) b--; auto t = tokens_->split(prompt.substr(a, b - a)); if (t.empty()) t.push_back(2); if (t.size() > WORDS) t.resize(WORDS); return t; }
    // step(done, of) may stop the work by returning false.
    Words read(const std::string& prompt, const std::function<bool(int, int)>& step = {}) { const auto ids = split(prompt); auto on = [&](int i) { if (step && !step(i, GL + 17)) throw std::runtime_error("stopped"); }; const auto rows = gemma(ids, GL, on); on(GL); auto [v, a] = gather(rows, ids.size()); Words w; w.video = connect<VD>("video_embeddings_connector.", std::move(v), 8, [&](int i) { on(GL + 1 + i); }); w.sound = connect<AD>("audio_embeddings_connector.", std::move(a), 8, [&](int i) { on(GL + 9 + i); }); return w; }

    // What stands after the words and after each layer, [layers + 1][token][3840]; the last with Gemma's own norm when all have run. count: how many layers, for tests.
    std::vector<float> gemma(const std::vector<int>& ids, int count = GL, const std::function<void(int)>& on = {}) {
        const int n = int(ids.size()), T = pad(n); const size_t S = size_t(T), row = size_t(n) * GD; if (n < 1 || n > WORDS) throw std::runtime_error("a prompt may have 1 to 1024 tokens"); std::vector<float> all(size_t(count + 1) * row), x(S * GD, 0.0f); const auto& e = f_.at("model.embed_tokens.weight"); if (e.type != "BF16" || e.dims != std::vector<uint64_t>{262144, GD}) throw std::runtime_error("Gemma's words are not as expected");
        for (int t = 0; t < n; t++) { uint16_t h[GD]; if (ids[size_t(t)] < 0 || ids[size_t(t)] >= 262144) throw std::runtime_error("a token beyond the vocabulary"); f_.read(e, h, uint64_t(ids[size_t(t)]) * GD * 2, GD * 2); for (int k = 0; k < GD; k++) { const uint32_t u = uint32_t(h[k]) << 16; float v; std::memcpy(&v, &u, 4); x[size_t(t) * GD + k] = v * std::sqrt(float(GD)); } } std::copy_n(x.data(), row, all.data());
        auto rope = [&](int HD, double base, int some) { std::vector<float> r(S * HD); for (int t = 0; t < T; t++) for (int i = 0; i < HD / 2; i++) { const double a = i < some ? t * std::pow(base, -2.0 * i / HD) : 0; r[size_t(t) * HD + i] = float(std::cos(a)); r[size_t(t) * HD + HD / 2 + i] = float(std::sin(a)); } return r; };
        Memory m(q_); size_t most = 0; for (int i : {0, 5}) { Packer p(nullptr, nullptr); walk(p, "", i % 6 == 5); most = std::max(most, p.size); } auto* w = m.dev<uint8_t>(most); float *X = way_.put(m, x), *close = way_.put(m, rope(256, 1e4, 128)), *wide_turn = way_.put(m, rope(512, 1e6, 64)), *zero = way_.put(m, std::vector<float>(GD, 0.0f)), *one = way_.put(m, std::vector<float>(GD, 1.0f)), *Y = way_.put(m, std::vector<float>(S * GD, 0.0f)), *P = m.dev<float>(S * GF), *xs = m.dev<float>(S);
        auto* z = m.dev<int8_t>(S * GF); half *a = m.dev<half>(S * GF), *b = m.dev<half>(S * GF), *qs = m.dev<half>(S * 8192), *ks = m.dev<half>(S * 2048), *vs = m.dev<half>(S * 2048); auto fetch = [&](int i) { return std::async(std::launch::async, [this, i] { return load(i); }); }; auto next = fetch(0);
        for (int i = 0; i < count; i++) { if (on) on(i); const bool wide = i % 6 == 5; const Read r = next.get(); if (i + 1 < count) next = fetch(i + 1); way_.up(r.bytes.data(), w, r.bytes.size()); Packer p(nullptr, nullptr); const Layer l = walk(p, "", wide); auto f = [&](size_t at) { return Runner::f(w, at); };
            auto times = [&]<int K, Tail F>(const M8& t, int N, void* out, const float* gate = nullptr) { matrix<K, F>(q_, Runner::i8(w, t.w), f(t.s), N, z, xs, T, out, gate); };
            quantize<GD, 1, float>(q_, X, f(l.n1), zero, T, z, xs); times.template operator()<GD, Tail::Store>(l.q, wide ? 8192 : 4096, a); times.template operator()<GD, Tail::Store>(l.k, wide ? 512 : 2048, b);
            if (wide) { gemma_rows<512>(q_, a, GH, f(l.qn), wide_turn, T, qs); gemma_rows<512>(q_, b, 1, f(l.kn), wide_turn, T, ks); gemma_rows<512>(q_, b, 1, nullptr, nullptr, T, vs); gemma_attend<512, 1>(q_, qs, ks, vs, T, a); quantize<8192, 0, half>(q_, a, nullptr, nullptr, T, z, xs); times.template operator()<8192, Tail::Add>(l.o, GD, Y, one); }
            else { gemma_rows<256>(q_, a, GH, f(l.qn), close, T, qs); gemma_rows<256>(q_, b, 8, f(l.kn), close, T, ks); times.template operator()<GD, Tail::Store>(l.v, 2048, b); gemma_rows<256>(q_, b, 8, nullptr, nullptr, T, vs); gemma_attend<256, 8>(q_, qs, ks, vs, T, a); quantize<4096, 0, half>(q_, a, nullptr, nullptr, T, z, xs); times.template operator()<4096, Tail::Add>(l.o, GD, Y, one); }
            gemma_join(q_, X, Y, f(l.n2), 1.0f, T); quantize<GD, 1, float>(q_, X, f(l.n3), zero, T, z, xs); times.template operator()<GD, Tail::Gelu>(l.gate, GF, a, zero_bias(m)); times.template operator()<GD, Tail::Store>(l.up, GF, b); gemma_product(q_, a, b, T, P); quantize<GF, 0, float>(q_, P, nullptr, nullptr, T, z, xs); times.template operator()<GF, Tail::Add>(l.down, GD, Y, one); gemma_join(q_, X, Y, f(l.n4), r.scale, T);
            way_.down(X, &all[size_t(i + 1) * row], row * 4); }
        zeros_ = nullptr; for (float v : all) if (!std::isfinite(v)) throw std::runtime_error("the prompt reader gave a value that is not a number");
        if (count == GL) { const auto g = f_.floats("model.norm.weight"); for (int t = 0; t < n; t++) { float* v = &all[size_t(GL) * row + size_t(t) * GD]; double s = 0; for (int k = 0; k < GD; k++) s += double(v[k]) * v[k]; const float r = float(1 / std::sqrt(s / GD + 1e-6)); for (int k = 0; k < GD; k++) v[k] *= r * g[size_t(k)]; } }
        return all;
    }
    // Every layer's rows at length 1 per channel, side by side, through one large matrix for the video and one for the sound: [token][4096] and [token][2048].
    std::pair<std::vector<float>, std::vector<float>> gather(const std::vector<float>& rows, size_t n) const {
        constexpr size_t L = GL + 1, K = size_t(GD) * L; if (rows.size() != L * n * GD) throw std::runtime_error("the prompt's rows have an unexpected size"); std::vector<float> x(n * K);
        spread(n, [&](size_t t) { for (size_t l = 0; l < L; l++) { const float* v = &rows[(l * n + t) * GD]; double s = 0; for (int k = 0; k < GD; k++) s += double(v[k]) * v[k]; const float r = float(1 / std::sqrt(s / GD + 1e-6)); for (size_t k = 0; k < GD; k++) x[t * K + k * L + l] = v[k] * r; } });
        auto times = [&](const std::string& name, size_t N) { const auto& w = f_.at("text_embedding_projection." + name + ".weight"); const auto b = f_.floats("text_embedding_projection." + name + ".bias"); if (w.type != "BF16" || w.dims != std::vector<uint64_t>{N, K} || b.size() != N) throw std::runtime_error(name + " is not as expected"); const float by = std::sqrt(float(N) / GD); std::vector<float> y(n * N); std::vector<uint16_t> part(256 * K);
            for (size_t r0 = 0; r0 < N; r0 += 256) { f_.read(w, part.data(), r0 * K * 2, 256 * K * 2); spread(8, [&](size_t j) { for (size_t c = 0; c < K; c += 1920) for (size_t t = 0; t < n; t++) for (size_t r = j * 32; r < (j + 1) * 32; r++) y[t * N + r0 + r] += Clock::row(&part[r * K + c], &x[t * K + c], 1920); }); }
            for (size_t t = 0; t < n; t++) for (size_t r = 0; r < N; r++) y[t * N + r] = y[t * N + r] * by + b[r]; return y; };
        auto v = times("video_aggregate_embed", VD); return {std::move(v), times("audio_aggregate_embed", AD)};
    }
    // The prompt's rows first, then rows the model has learned, 1,024 together, through eight blocks.
    template <int D> std::vector<float> connect(const std::string& name, std::vector<float> x, int count = 8, const std::function<void(int)>& on = {}) {
        constexpr int H = D / VH, F = D * 4, S = WORDS; const size_t n = x.size() / D; if (x.size() % D || n > S) throw std::runtime_error("the prompt's rows have an unexpected size"); const auto fill = c_.floats(name + "learnable_registers"); if (fill.size() != size_t(128) * D) throw std::runtime_error(name + "learnable_registers has an unexpected size"); x.resize(size_t(S) * D); for (size_t t = n; t < S; t++) std::copy_n(&fill[t % 128 * D], D, &x[t * D]);
        Packer p(nullptr, nullptr); const Block b = connector<D>(p, ""); Memory m(q_); auto* w = m.dev<uint8_t>(p.size); std::vector<double> at(S); for (int t = 0; t < S; t++) at[size_t(t)] = double(float(t) / 4096); const auto turn_ = turns(at, 1, S, D); auto* rope = m.dev<half>(turn_.size()); way_.up(turn_.data(), rope, turn_.size() * 2);
        Room r; r.S = S; r.y = m.dev<half>(size_t(S) * F); r.bytes = m.dev<int8_t>(size_t(S) * F); r.a = m.dev<half>(size_t(S) * D); r.q = m.dev<half>(size_t(S) * D); r.k = m.dev<half>(size_t(S) * D); r.v = m.dev<bf16>(size_t(S) * D); r.scale = m.dev<float>(S); r.gate = m.dev<float>(size_t(S) * VH); r.none = way_.put(m, std::vector<int>(S, 0)); Runner run(q_, r);
        float *X = way_.put(m, x), *one = way_.put(m, std::vector<float>(D, 1.0f)), *zero = way_.put(m, std::vector<float>(D, 0.0f)), *g = m.dev<float>(size_t(D) * 4); auto fetch = [&](int i) { return std::async(std::launch::async, [this, &name, i] { return load_connector<D>(name, i); }); }; auto next = fetch(0);
        for (int i = 0; i < count; i++) { if (on) on(i); const Read part = next.get(); if (i + 1 < count) next = fetch(i + 1); q_.wait_and_throw(); way_.up(part.bytes.data(), w, part.bytes.size()); std::vector<float> after(size_t(D) * 4, 1.0f); std::copy(part.after.begin(), part.after.end(), &after[D]); std::copy(part.wide_after.begin(), part.wide_after.end(), &after[size_t(D) * 3]); way_.up(after.data(), g, after.size() * 4);
            run.self<D, H>(w, b.look, X, one, zero, g, r.none, rope, S, S); run.wide<D, F>(w, b.wide, X, one, zero, g + 2 * D, r.none, S); }
        way_.down(X, x.data(), x.size() * 4); for (size_t t = 0; t < S; t++) { float* v = &x[t * D]; double s = 0; for (int k = 0; k < D; k++) s += double(v[k]) * v[k]; const float f = float(1 / std::sqrt(s / D + 1e-6)); if (!std::isfinite(f)) throw std::runtime_error("the prompt gave a value that is not a number"); for (int k = 0; k < D; k++) v[k] *= f; } return x;
    }
private:
    static Layer walk(Packer& p, const std::string& n, bool wide) { Layer l; const std::string a = n + "self_attn.", m = n + "mlp."; const int Q = wide ? 8192 : 4096, K = wide ? 512 : 2048, H = wide ? 512 : 256; l.q = p.m8(a + "q_proj", Q, GD, false); l.k = p.m8(a + "k_proj", K, GD, false); if (!wide) l.v = p.m8(a + "v_proj", K, GD, false); l.o = p.m8(a + "o_proj", GD, Q, false); l.up = p.m8(m + "up_proj", GF, GD, false); l.gate = p.m8(m + "gate_proj", GF, GD, false); l.down = p.m8(m + "down_proj", GD, GF, false);
        l.n1 = p.floats(n + "input_layernorm.weight", GD); l.n2 = p.floats(n + "post_attention_layernorm.weight", GD); l.n3 = p.floats(n + "pre_feedforward_layernorm.weight", GD); l.n4 = p.floats(n + "post_feedforward_layernorm.weight", GD); l.qn = p.floats(a + "q_norm.weight", H); l.kn = p.floats(a + "k_norm.weight", H); return l; }
    Read load(int i) const { const std::string n = "model.layers." + std::to_string(i) + "."; const bool wide = i % 6 == 5; Read r; { Packer p(nullptr, nullptr); walk(p, "", wide); r.bytes.resize(p.size); } Packer p(&f_, r.bytes.data()); walk(p, n, wide); r.scale = f_.floats(n + "layer_scalar").at(0); return r; }
    template <int D> static Block connector(Packer& p, const std::string& n) { Block b; b.look = p.look(n + "attn1.", D, D, D / VH, D); b.wide = p.wide(n + "ff.", D, D * 4, true); return b; }
    template <int D> Read load_connector(const std::string& name, int i) const { const std::string n = name + "transformer_1d_blocks." + std::to_string(i) + "."; Read r; { Packer p(nullptr, nullptr); connector<D>(p, ""); r.bytes.resize(p.size); } Packer p(&c_, r.bytes.data()); connector<D>(p, n); r.after = c_.floats(n + "attn1.to_out.0.bias"); r.wide_after = c_.floats(n + "ff.net.2.bias"); if (r.after.size() != D || r.wide_after.size() != D) throw std::runtime_error(n + " has an unexpected size"); return r; }
    const float* zero_bias(Memory& m) { if (!zeros_) zeros_ = way_.put(m, std::vector<float>(GF, 0.0f)); return zeros_; }
    sycl::queue q_; Carrier way_; SafeTensors f_, c_; std::unique_ptr<GemmaTokens> tokens_; float* zeros_ = nullptr;
};
} // namespace b4a::video
