// Runs Ling 3.2 Air: 42 layers, every sixth with attention over compressed rows, the others with a recurrent state; 40 of them with 512 experts, 8 per token.
#pragma once
#include "engine_strata.hpp"
#include "kernels_ling.hpp"

namespace b4a {
template <class C> class Engine : public StrataEngine<C> {
    using Base = StrataEngine<C>; using typename Base::Mat; using typename Base::After; using typename Base::Shape;
    using Base::q; using Base::file; using Base::ctx; using Base::cap; using Base::conf; using Base::store; using Base::pos; using Base::U; using Base::LOGIT; using Base::TMP; using Base::NEXT; using Base::IDS; using Base::WHERE; using Base::Y1; using Base::Y2; using Base::SA; using Base::shared_at; using Base::host_ids;
    using Base::runtime; using Base::floats; using Base::halves; using Base::matrix; using Base::unfold; using Base::bits; using Base::ask; using Base::share; using Base::input; using Base::part; using Base::mat; using Base::lap; using Base::half_mat; using Base::run_experts;
    template <int K, class Fn> void quant(int n, ActM o, Fn f) { Base::template quant<K>(n, o, f); }
    static constexpr int E = ling::E, LAYERS = 42, FIRST = 2, PART = 256;  // FIRST: layers without experts
    struct Layer { bool row = false; float limit = 0, shared_limit = 0; Mat p[5], out, up, down, wide; const float *norm = nullptr, *conv_all = nullptr, *a = nullptr, *dt = nullptr, *o_norm = nullptr, *kv_norm = nullptr, *ffn_norm = nullptr, *bias = nullptr; const half *beta = nullptr, *gate = nullptr, *kq = nullptr, *kv = nullptr, *router = nullptr; half* cache = nullptr; float *state = nullptr, *past = nullptr; };
    static constexpr int MANY = 128;  // tokens whose attention is worked out together, if so many fit into `room`
    size_t room = 0; int rows, slice; float log_base; std::vector<Layer> L; Mat head; const float *head_norm = nullptr, *none = nullptr; float* spare_block = nullptr;

    void plan() {
        using namespace ling; const Json& c = *conf; ask("num_hidden_layers", LAYERS); ask("hidden_size", E); ask("num_experts", EXPERTS); ask("num_experts_per_tok", USED); ask("moe_intermediate_size", LAT); ask("moe_shared_expert_intermediate_size", LAT); ask("intermediate_size", FF); ask("first_k_dense_replace", FIRST); ask("layer_group_size", 6); ask("num_attention_heads", H); ask("head_dim", D);
        ask("kv_lora_rank", LATENT); ask("qk_nope_head_dim", NOPE); ask("qk_rope_head_dim", 64); ask("v_head_dim", D); ask("n_group", 8); ask("topk_group", 4); ask("short_conv_kernel_size", 4); ask("kda_lower_bound", -5); ask("routed_scaling_factor", 2.5); ask("rms_norm_eps", 1e-6);
        if (store.layers != LAYERS - FIRST) throw std::runtime_error(file.path + ": an unexpected number of layers"); log_base = float(std::log(c.at("rope_theta").num())); L.resize(LAYERS);
        const auto turn = [](std::vector<float> v) { std::vector<float> o(v.size()); for (size_t i = 0; i < v.size(); i++) o[i % 4 * (v.size() / 4) + i / 4] = v[i]; return o; };  // [channel][tap] to [tap][channel]
        for (int i = 0; i < LAYERS; i++) { Layer& l = L[i]; const std::string b = "model.layers." + std::to_string(i) + ".", a = b + "attention.", m = b + "mlp."; l.row = i % 6 == 5; l.limit = float(c.at("expert_swiglu_limit_list").a.at(i).num()); l.shared_limit = float(c.at("share_expert_swiglu_limit_list").a.at(i).num()); floats(l.norm, b + "input_layernorm.weight", E); floats(l.ffn_norm, b + "post_attention_layernorm.weight", E);
            if (l.row) { matrix(l.p[0], a + "q_proj.weight", H * QD, E); matrix(l.p[1], a + "kv_a_proj_with_mqa.weight", ROW, E); floats(l.kv_norm, a + "kv_a_layernorm.weight", LATENT); unfold(l.kq, l.kv, a + "kv_b_proj.weight", H, NOPE, D, bits != 16); halves(l.gate, a + "g_proj.weight", H, E); matrix(l.out, a + "dense.weight", E, CH); runtime(l.cache, size_t(rows) * (mla_bytes(bits) / 2)); }
            else { for (int j = 0; j < 5; j++) matrix(l.p[j], a + "qkvfg"[j] + "_proj.weight", CH, E); this->want(12 * CH * 4, "short convolutions", this->dense_bytes, [&l](uint8_t* p) { l.conv_all = reinterpret_cast<float*>(p); }, [this, &l, a, turn] { std::vector<float> all; for (char j : std::string("qkv")) { auto v = turn(Base::floats(a + j + "_conv1d.weight")); all.insert(all.end(), v.begin(), v.end()); } if (all.size() != 12 * CH) throw std::runtime_error(a + "convolutions of an unexpected shape"); this->send(const_cast<float*>(l.conv_all), all.data(), all.size() * 4); }); halves(l.beta, a + "b_proj.weight", H, E); floats(l.a, a + "A_log", H); floats(l.dt, a + "dt_bias", CH); floats(l.o_norm, a + "o_norm.weight", D); matrix(l.out, a + "o_proj.weight", E, CH); runtime(l.state, STATE); runtime(l.past, PAST); }
            const bool ex = i >= FIRST; const int W = ex ? LAT : FF; const std::string s = ex ? m + "shared_experts." : m; matrix(l.wide, s + "gate_proj.weight", W, E); matrix(l.up, s + "up_proj.weight", W, E); matrix(l.down, s + "down_proj.weight", E, W); if (ex) { halves(l.router, m + "gate.weight", EXPERTS, E); floats(l.bias, m + "gate.expert_bias", EXPERTS); } }
        floats(head_norm, "model.norm.weight", E); matrix(head, "lm_head.weight", C::VOCAB, E); this->want(H * 4, "no fixed scores", this->runtime_bytes, [this](uint8_t* a) { none = reinterpret_cast<float*>(a); }, [this] { std::vector<float> v(ling::H, -1e30f); this->send(const_cast<float*>(none), v.data(), v.size() * 4); });
    }

    // ---- Working memory. The attention, the experts and the first layers' dense part use the same block in turn.
    float *X, *P[5], *BT, *QKV, *O, *KF, *GL, *S_, *AO, *LG, *SH, *FG, *FU, *RT, *SX, *WG, *WU; int* LIST_; half *PH, *NO, *AS, *PW, *BL; ActM AX, FX, CA, FA, WA;
    void scratch() {
        using namespace ling; const size_t n = size_t(std::max(cap, 16)), p = std::min<size_t>(n, PART), g = rows / 4 + 8; slice = int(std::clamp<size_t>((256 * MiB) / (H * g * 4 * 6) / 8 * 8, 8, 64)); const size_t s = std::min<size_t>(n, MANY); room = size_t(slice) * g; this->runtime_common(); runtime(X, n * E); input(AX, n, E, false); runtime(PH, n * E);
        shared_at = 0; for (auto& x : P) share(x, n * CH); share(BT, n * H); share(QKV, n * 3 * CH); share(O, n * CH); input(CA, n, CH, true);
        shared_at = 0; share(P[0], n * H * QD); share(KF, n * ROW); share(GL, n * H); share(AO, n * CH); input(CA, n, CH, true); share(NO, s * H * NOPE); share(AS, s * H * ROW); share(LIST_, room); share(S_, room * H * 4); share(PW, room * H * 4); share(BL, s * H * LATENT);
        shared_at = 0; input(FX, n, E, true); share(LG, n * EXPERTS); share(SH, n * USED); share(IDS, n * USED); share(FG, n * LAT); share(FU, n * LAT); input(FA, n, LAT, true); share(SX, n * E); share(RT, n * E); this->share_experts(n);
        shared_at = 0; share(WG, p * FF); share(WU, p * FF); input(WA, p, FF, true); this->share_all(); runtime(spare_block, size_t(LAYERS - LAYERS / 6) * (STATE + PAST)); runtime(kept, size_t(LAYERS) * KEPT);
    }

    // ---- One pass of N tokens (1 or a multiple of 16), of which n are real.
    void recur(Layer& l, int N, int n) {  // only the real tokens may change the state
        using namespace ling; for (int j = 0; j < 5; j++) mat(l.p[j], AX, N, P[j]); half_mat(l.beta, PH, BT, H, E, N); lap("recurrent, in"); conv(q, N, P[0], P[1], P[2], l.conv_all, l.past, QKV); keep_past(q, n, P[0], P[1], P[2], l.past); rates(q, N, P[3], l.a, l.dt, BT); lap("recurrent, prepared"); if (n > 1 && n <= Base::W && this->tops > 1) { float* k = kept + size_t(&l - L.data()) * KEPT; q.memcpy(k, QKV, size_t(n) * 3 * CH * 4); q.memcpy(k + KEEP_F, P[3], size_t(n) * CH * 4); q.memcpy(k + KEEP_B, BT, size_t(n) * H * 4); for (int j = 0; j < 3; j++) q.memcpy(k + KEEP_P + size_t(j) * Base::W * CH, P[j], size_t(n) * CH * 4); } scan(q, n, QKV, P[3], BT, l.state, O); lap("recurrent, state"); close(q, N, O, P[4], l.o_norm, CA); mat(l.out, CA, N, U); lap("recurrent, out");
    }
    // What the states' step took from a pass with guesses, by layer: when only some of its tokens stay, that step runs again with those, and nothing else.
    static constexpr size_t KEEP_F = size_t(Base::W) * 3 * ling::CH, KEEP_B = KEEP_F + size_t(Base::W) * ling::CH, KEEP_P = KEEP_B + size_t(Base::W) * ling::H, KEPT = KEEP_P + size_t(Base::W) * 3 * ling::CH; float* kept = nullptr;
    void redo(int n) override { unhold(); for (auto& l : L) if (!l.row) { const float* k = kept + size_t(&l - L.data()) * KEPT; const float* p = k + KEEP_P; const size_t s = size_t(Base::W) * ling::CH; ling::keep_past(q, n, p, p + s, p + 2 * s, l.past); ling::scan(q, n, k, k + KEEP_F, k + KEEP_B, l.state, O); } }
    void attend(Layer& l, int N, int p0) { if (bits == 4) attend_as<4>(l, N, p0); else attend_as<16>(l, N, p0); }
    template <int BITS> void attend_as(Layer& l, int N, int p0) {
        const hy4::At places{Base::AT, 0};
        using namespace ling; const float scale = 0.07216878364870322f;  // 1 / sqrt(192)
        mat(l.p[0], AX, N, P[0]); mat(l.p[1], AX, N, KF); half_mat(l.gate, PH, GL, H, E, N); hy4::keep<BITS>(q, N, p0, rows, KF, l.kv_norm, log_base, places, l.cache, EPS); lap("attention, in"); const int G = std::min((p0 + N + 15) / 16 * 4, rows / 4);
        const int many = int(std::clamp<size_t>(room / G / 8 * 8, 8, MANY)); for (int a = 0; a < N; a += many) { const int k = std::min(many, N - a), p = p0 + a; hy4::split<NOPE>(q, k, H, p, P[0] + size_t(a) * H * QD, log_base, places, NO, AS, scale); if (N == 1) hy4::question<4, NOPE>(q, k, H, l.kq, NO, AS, scale); else hy4::question<2, NOPE>(q, k, H, l.kq, NO, AS, scale);
            lap("attention, questions"); const int R = (G * 4 + 15) / 16 * 16, W = std::clamp(std::min(R / 256, 4096 / (k * ling::HG)), 1, 16), V = std::min(W, N == 1 ? 16 : 4096 / (k * 32) >= 4 ? 4 : 1); ling::weigh<BITS>(q, k, R, std::clamp(4096 / k, 1, std::max(1, R / 64)), p, AS, l.cache, S_); lap("attention, scores"); if (W > 1) ling::softmax<16>(q, k, R, W, S_, PW); else ling::softmax<1>(q, k, R, 1, S_, PW); lap("attention, weights"); if (V > 4) ling::blend<16, BITS>(q, k, R, V, PW, l.cache, BL); else if (V > 1) ling::blend<4, BITS>(q, k, R, V, PW, l.cache, BL); else ling::blend<1, BITS>(q, k, R, 1, PW, l.cache, BL); lap("attention, rows"); if (N == 1) hy4::values<2, D>(q, k, H, l.kv, BL, AO + size_t(a) * CH); else hy4::values<8, D>(q, k, H, l.kv, BL, AO + size_t(a) * CH); }
        const float *x = AO, *g = GL; quant<CH>(N, CA, [=](const sycl::sub_group& sg, size_t i) { return blk1(sg, x + i) * sigmoid(g[i / D]); }); mat(l.out, CA, N, U); lap("attention");
    }
    void body(const int*, int N, int n, bool out, const After& after) override {
        using namespace ling; { float *x = X; const float* h = U; q.parallel_for(sycl::range<1>(size_t(N) * E), [=](sycl::id<1> i) { x[i] = h[i]; }); }
        for (int il = 0; il < LAYERS; il++) { Layer& l = L[il]; may_stop(); ling::read(q, N, X, l.norm, AX, {}, PH); if (l.row) attend(l, N, pos); else recur(l, N, n); add(q, N, X, U, nullptr); if (after) after('a', il);
            const bool ex = il >= FIRST; ling::read(q, N, X, l.ffn_norm, AX, ex ? FX : ActM{}, ex ? PH : nullptr); const float lim = l.shared_limit;
            if (ex) { half_mat(l.router, PH, LG, EXPERTS, E, N); route(q, N, LG, l.bias, IDS, SH); auto chosen = q.memcpy(host_ids, IDS, size_t(n) * USED * 4); lap("router"); mat(l.wide, AX, N, FG); mat(l.up, AX, N, FU); { const float *a = FG, *b = FU; quant<LAT>(N, FA, [=](const sycl::sub_group& sg, size_t i) { return glu(blk1(sg, a + i), blk1(sg, b + i), lim); }); } mat(l.down, FA, N, SX); lap("shared expert");
                const float limit = l.limit; run_experts(il - FIRST, N, n, FX, chosen, limit, true, [&](int J, int T, uint8_t* const* e, const int* t) { ling::act(q, J, T, e, t, Y1, limit, SA); }); collect(q, N, Y2, WHERE, SH, RT); add(q, N, X, RT, SX); lap("experts together"); }
            else { for (int a = 0; a < N; a += PART) { const int m = std::min(PART, N - a); mat(l.wide, part(AX, a, E), m, WG); mat(l.up, part(AX, a, E), m, WU); const float *x = WG, *y = WU; quant<FF>(m, WA, [=](const sycl::sub_group& sg, size_t i) { return silu(blk1(sg, x + i)) * blk1(sg, y + i); }); mat(l.down, WA, m, U + size_t(a) * E); } add(q, N, X, U, nullptr); lap("dense"); } if (after) after('m', il); }
        if (out) { const int m = this->tops, k = m > 1 ? 16 : 1; ling::read(q, k, X + size_t(n - m) * E, head_norm, AX, {}, nullptr); mat(head, AX, k, LOGIT); for (int i = 0; i < m; i++) argmax(q, LOGIT + size_t(i) * C::VOCAB, C::VOCAB, TMP, NEXT + i); lap("head"); }
    }

    // The recurrent states; the attention's rows only in whole checkpoints.
    template <class Fn> void states(Fn&& f) { size_t at = 0; for (auto& l : L) if (!l.row) { f(l.state, size_t(ling::STATE), at); at += ling::STATE; f(l.past, size_t(ling::PAST), at); at += ling::PAST; } }
    size_t state_bytes(bool whole, int p) const override { return size_t(LAYERS - LAYERS / 6) * (ling::STATE + ling::PAST) * 4 + (whole ? size_t(LAYERS / 6) * p * mla_bytes(bits) : 0); }
    void copy_state(uint8_t* at, bool out, int p, bool whole) override {
        auto copy = [&](void* g, size_t n) { if (n) { if (out) q.memcpy(at, g, n); else q.memcpy(g, at, n); } at += n; }; states([&](float* x, size_t n, size_t) { copy(x, n * 4); }); if (whole) for (auto& l : L) if (l.row) copy(l.cache, size_t(p) * mla_bytes(bits));
    }
    void clear() override { states([&](float* x, size_t n, size_t) { q.memset(x, 0, n * 4); }); }
    void blank() override { for (auto& l : L) if (l.row) q.memset(l.cache, 0, size_t(rows) * mla_bytes(bits)); }
    void hold() override { states([&](float* x, size_t n, size_t at) { float* o = spare_block + at; q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { o[i] = x[i]; }); }); }
    void unhold() override { states([&](float* x, size_t n, size_t at) { const float* o = spare_block + at; q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { x[i] = o[i]; }); }); }
    std::pair<const float*, int> watch() const override { return {X, E}; }

public:
    Engine(sycl::queue qq, const std::string& path, const LoadOptions& o, int context, int, double, const KvPair& kv, bool, int batch) : Base(qq, path, o, context, batch, Shape{E, ling::USED, ling::EXPERTS, E, ling::LAT, E}, kv.bits), rows(ctx + 32) {
        if (bits != 16 && bits != 4) throw std::runtime_error("this model's cache is fp16 or tq4");
        try { plan(); scratch(); } catch (FitError& x) { throw BudgetError(std::string(x.what()) + ". Use a smaller context or batch"); }
        store.plan(o); Base::fill(); this->embeddings("model.word_embeddings.weight"); this->raw.clear(); this->raw.shrink_to_fit(); this->pin_common(); store.fill(); { std::vector<const float*> b; for (auto& l : L) if (l.bias) b.push_back(l.bias); this->leave_out(o.profile, b, 64); } this->reset();
    }
};
} // namespace b4a
