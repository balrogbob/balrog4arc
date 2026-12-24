// Runs Hy4 Flash: 42 layers on four streams, 41 of them with 512 experts, 16 per token, and an n-gram memory in a file of its own.
#pragma once
#include "engine_strata.hpp"
#include "engram.hpp"
#include <future>

namespace b4a {
template <class C> class Engine : public StrataEngine<C> {
    using Base = StrataEngine<C>; using typename Base::Mat; using typename Base::After; using typename Base::Shape;
    using Base::q; using Base::file; using Base::ctx; using Base::cap; using Base::conf; using Base::store; using Base::pos; using Base::past; using Base::U; using Base::LOGIT; using Base::TMP; using Base::NEXT; using Base::IDS; using Base::WHERE; using Base::Y1; using Base::Y2; using Base::SA; using Base::vram; using Base::shared_at; using Base::host_ids; using Base::secs;
    using Base::want; using Base::runtime; using Base::floats; using Base::halves; using Base::matrix; using Base::unfold; using Base::bits; using Base::ask; using Base::share; using Base::input; using Base::part; using Base::mat; using Base::lap; using Base::half_mat; using Base::run_experts;
    template <int K, class Fn> void quant(int n, ActM o, Fn f) { Base::template quant<K>(n, o, f); }
    static constexpr int E = hy4::E, LAYERS = 42, PART = 256, SLICE = 64, FF = 13824;  // PART, SLICE: tokens at a time in the attention
    struct Mixer { const float *fn = nullptr, *scale = nullptr, *base = nullptr; };
    struct Layer { bool all = false; int heads = 0; float log_base = 0; Mixer am, fm; Mat qa, qb, kva, gate, out, iq, ik, ih, up, down, wide, lat_down, lat_up; const half *kq = nullptr, *kv = nullptr, *ig = nullptr, *iv = nullptr, *router = nullptr;
        const float *norm = nullptr, *q_norm = nullptr, *kv_norm = nullptr, *out_norm = nullptr, *sink = nullptr, *ape = nullptr, *ik_norm = nullptr, *key_norm = nullptr, *ffn_norm = nullptr, *ffn_out = nullptr, *bias = nullptr; half *cache = nullptr, *keys = nullptr; float* raw = nullptr; };
    struct Memory { Mat key[4], value; hy4::Gram g[4]; };
    int rows, ring, index_ring; std::vector<Layer> L; Mixer hm; Mat head; const float* head_norm = nullptr; std::vector<Memory> mem; Engram grams;

    void mixer(Mixer& m, const std::string& b, int count) { floats(m.fn, b + "_fn", size_t(count) * hy4::WIDE); floats(m.scale, b + "_scale", count / 4); floats(m.base, b + "_base", count); }
    void plan() {
        using namespace hy4; const Json& c = *conf;
        ask("num_hidden_layers", LAYERS); ask("hidden_size", E); ask("n_routed_experts", EXPERTS); ask("num_experts_per_tok", USED); ask("routed_expert_hidden_size", LAT); ask("sliding_window", SWA); ask("hc_mult", STREAMS); ask("q_lora_rank", QR); ask("kv_lora_rank", LATENT); ask("rms_norm_eps", 1e-5); ask("hc_eps", 1e-6); ask("hc_magnitude", 2); ask("routed_scaling_factor", 3.998); ask("swiglu_limit", 10); ask("compressed_indexer_candidate_topk", 2048);
        if (store.layers != LAYERS - 1) throw std::runtime_error(file.path + ": an unexpected number of layers"); L.resize(LAYERS); const auto& kinds = c.at("layer_types").a; auto theta = [&](const char* k) { return float(std::log(c.at("rope_parameters").at(k).at("rope_theta").num())); };
        for (int i = 0; i < LAYERS; i++) { Layer& l = L[i]; const std::string b = "model.layers." + std::to_string(i) + ".", a = b + "self_attn.", x = a + "compressed_indexer.", m = b + "mlp."; l.all = kinds.at(i).s != "sliding_attention"; l.heads = l.all ? 32 : 64; l.log_base = theta(l.all ? "deepseek_sparse_attention" : "sliding_attention"); const int W = l.heads * HD;
            mixer(l.am, b + "hc_attn_layer.hc_pre.hc", 8); mixer(l.fm, b + "hc_mlp_layer.hc_pre.hc", 8); floats(l.norm, b + "input_layernorm.weight", E); matrix(l.qa, a + "q_a_proj.weight", QR, E); floats(l.q_norm, a + "q_a_layernorm.weight", QR); matrix(l.qb, a + "q_b_proj.weight", W, QR); matrix(l.kva, a + "kv_a_proj_with_mqa.weight", ROW, E); floats(l.kv_norm, a + "kv_a_layernorm.weight", LATENT);
            unfold(l.kq, l.kv, a + "kv_b_proj.weight", l.heads, NOPE, HD, l.all && bits != 16); floats(l.sink, a + "learnable_sink_param", l.heads); matrix(l.gate, a + "linear_gate.weight", W, E); matrix(l.out, a + "o_proj.weight", E, W); floats(l.out_norm, a + "post_proj_norm.weight", E); runtime(l.cache, l.all ? size_t(rows) * (mla_bytes(bits) / 2) : size_t(ring) * ROW);  // the windowed layers stay fp16
            if (l.all) { matrix(l.iq, x + "query_projection.weight", IH * ID, QR); matrix(l.ik, x + "token_key_projection.weight", ID, E); matrix(l.ih, x + "head_weight_projection.weight", IH, E); floats(l.ik_norm, x + "token_key_norm.weight", ID); floats(l.key_norm, x + "key_norm.weight", ID); floats(l.ape, x + "intra_group_ape", 4 * ID); halves(l.ig, x + "key_gate_projection.weight", ID, ID); halves(l.iv, x + "key_value_projection.weight", ID, ID); runtime(l.keys, size_t(rows / 4 + 8) * ID); runtime(l.raw, size_t(index_ring) * 2 * ID); }
            floats(l.ffn_norm, b + "post_attention_layernorm.weight", E); if (i == 0) { matrix(l.wide, m + "gate_proj.weight", FF, E); matrix(l.up, m + "up_proj.weight", FF, E); matrix(l.down, m + "down_proj.weight", E, FF); floats(l.ffn_out, m + "post_fc2_norm.weight", E); continue; }
            halves(l.router, m + "gate.weight", EXPERTS, E); floats(l.bias, m + "gate.e_score_correction_bias", EXPERTS); matrix(l.lat_down, m + "routed_expert_down_proj.weight", LAT, E); matrix(l.lat_up, m + "routed_expert_up_proj.weight", E, LAT); const std::string s = m + "shared_experts."; matrix(l.wide, s + "gate_proj.weight", LAT, E); matrix(l.up, s + "up_proj.weight", LAT, E); matrix(l.down, s + "down_proj.weight", E, LAT); floats(l.ffn_out, m + "combine_output_norm.weight", E); }
        mem.resize(grams.layers.size()); for (size_t k = 0; k < mem.size(); k++) { Memory& m = mem[k]; const std::string p = "model.layers." + std::to_string(grams.layers[k]) + ".engram_layer."; matrix(m.value, p + "value_proj.weight", E, GRAM);
            for (int j = 0; j < 4; j++) { const std::string s = std::to_string(j); matrix(m.key[j], p + "key_projs." + s + ".weight", E, GRAM); floats(m.g[j].key_bias, p + "key_projs." + s + ".bias", E); floats(m.g[j].key_norm, p + "norm_key." + s + ".weight", E); floats(m.g[j].query_norm, p + "norm_query." + s + ".weight", E); floats(m.g[j].scale, p + "unified_per_hc_scales." + s, E); }
            floats(m.g[0].value_bias, p + "value_proj.bias", E); floats(m.g[0].gamma, p + "unified_pre_gamma", E); }
        mixer(hm, "model.hc_head.hc_head", 4); floats(head_norm, "model.norm.weight", E); matrix(head, "lm_head.weight", C::VOCAB, E);
    }

    // ---- Working memory. The attention, the experts and the first layer's dense part use the same block in turn.
    float *X, *M, *QF, *KF, *IK, *IG, *IV, *IQ, *HW, *SC, *BQ, *GT, *S_, *AO, *LG, *SH, *LZ, *FG, *FU, *RT, *SX, *VAL, *KEY, *OK, *GR, *WG, *WU; int* LIST_; half *PH, *IKH, *IA, *NO, *AS, *PW, *BL; ActM AX, QA, CA, ZA, ZB, FA, GA, WA;
    void scratch() {
        using namespace hy4; const size_t n = size_t(std::max(cap, 16)), p = std::min<size_t>(n, PART), s = std::min<size_t>(n, SLICE), W = 64 * HD; this->runtime_common(); runtime(X, n * WIDE); runtime(M, n * 8); input(AX, n, E, false); runtime(OK, n);
        shared_at = 0; share(QF, n * QR); input(QA, n, QR, true); share(KF, n * ROW); share(IK, n * ID); share(IKH, n * ID); share(IG, n * ID); share(IV, n * ID); share(IQ, n * IH * ID); share(HW, n * IH); share(IA, n * IH * ID); share(SC, s * (rows / 4 + 264)); share(BQ, p * W); share(GT, p * W); share(AO, p * W); input(CA, p, int(W), true); share(NO, s * 64 * NOPE); share(AS, s * 64 * ROW); share(LIST_, s * GROUPS); share(S_, s * 32 * GROUPS * 4); share(PW, s * 32 * GROUPS * 4); share(BL, s * 64 * LATENT);
        shared_at = 0; share(PH, n * E); share(LG, n * EXPERTS); share(SH, n * USED); share(IDS, n * USED); share(LZ, n * LAT); input(ZA, n, LAT, true); input(ZB, n, LAT, true); share(FG, n * LAT); share(FU, n * LAT); input(FA, n, LAT, true); share(SX, n * E); share(RT, n * E); this->share_experts(n);
        shared_at = 0; share(WG, p * FF); share(WU, p * FF); input(WA, p, FF, true);
        shared_at = 0; share(GR, n * GRAM); input(GA, n, GRAM, true); share(VAL, n * E); share(KEY, n * E); this->share_all();
    }
    void fill() {
        Base::fill(); for (auto& m : mem) for (int j = 1; j < 4; j++) { m.g[j].value_bias = m.g[0].value_bias; m.g[j].gamma = m.g[0].gamma; } this->embeddings("model.embed_tokens.weight");
        for (int l : grams.layers) { std::vector<float> v; for (int h = 0; h < Engram::HEADS; h++) { auto x = Base::floats("model.layers." + std::to_string(l) + ".engram_layer.lookup_per_head_norms." + std::to_string(h) + ".weight"); v.insert(v.end(), x.begin(), x.end()); } if (v.size() != size_t(Engram::TOTAL)) throw std::runtime_error("n-gram norms of an unexpected shape"); grams.norms.push_back(std::move(v)); } this->raw.clear(); this->raw.shrink_to_fit();
    }

    // ---- One pass of N tokens (1 or a multiple of 16), of which n are real, from position p0.
    void attend(Layer& l, int N, int p0) { const int b = l.all ? bits : 16; if (b == 16) attend_as<16>(l, N, p0); else if (b == 4) attend_as<4>(l, N, p0); else if (b == 3) attend_as<3>(l, N, p0); else attend_as<2>(l, N, p0); }
    template <int BITS> void attend_as(Layer& l, int N, int p0) {  // AX -> U
        const hy4::At places{Base::AT, 1};
        using namespace hy4; const int H = l.heads, window = l.all ? 1 << 30 : SWA, R = l.all ? rows : ring, last = p0 + N - 1; mat(l.qa, AX, N, QF); hy4::norm<QR>(q, N, QF, l.q_norm, QA, nullptr); mat(l.kva, AX, N, KF); keep<BITS>(q, N, p0, R, KF, l.kv_norm, l.log_base, places, l.cache); lap("attention, in"); const bool choose = l.all && last / 4 > TOPG; const int stride = (last / 4 + 7) / 8 * 8 + 8;
        if (l.all) { mat(l.ik, AX, N, IK); hy4::norm<ID>(q, N, IK, l.ik_norm, {}, IKH); ink::HJobs h{}; h.j[0] = {l.ig, IKH, IG}; h.j[1] = {l.iv, IKH, IV}; ink::half_mm<1>(q, 2, h, ID, ID, N); index_rows(q, N, p0, index_ring, IG, IV, l.raw); index_keys(q, p0 / 4, (p0 + N) / 4 - p0 / 4, index_ring, l.raw, l.ape, l.key_norm, l.log_base, places, l.keys); if (choose) { mat(l.iq, QA, N, IQ); mat(l.ih, AX, N, HW); index_ask(q, N, p0, IQ, l.log_base, places, IA); } lap("index"); }
        const int G = l.all ? std::min(GROUPS, (last / 4 + 4) / 4 * 4) : SWA_GROUPS;
        for (int a = 0; a < N; a += PART) { const int m = std::min(PART, N - a); mat(l.qb, part(QA, a, QR), m, BQ); mat(l.gate, part(AX, a, E), m, GT); lap("attention, questions");
            for (int b = 0; b < m; b += SLICE) { const int k = std::min(SLICE, m - b), p = p0 + a + b; const size_t o = size_t(b) * H * HD; split(q, k, H, p, BQ + o, l.log_base, places, NO, AS); if (N == 1) question<4>(q, k, H, l.kq, NO, AS); else question<2>(q, k, H, l.kq, NO, AS); lap("attention, turned");
                if (choose) { index_score(q, k, p, stride, IA + size_t(a + b) * IH * ID, HW + size_t(a + b) * IH, l.keys, SC); index_choose(q, k, p, stride, SC, LIST_); } else near_groups(q, k, G, p, window, LIST_); lap("index choice");
                weigh<BITS>(q, k, H, G, N == 1 ? (G > SWA_GROUPS ? 16 : 6) : 1, p, window, R, AS, LIST_, l.cache, S_); softmax(q, k, H, G, S_, l.sink, PW); lap("attention, scores"); if (N == 1) blend<1, BITS>(q, k, H, G, R, PW, LIST_, l.cache, BL); else blend<4, BITS>(q, k, H, G, R, PW, LIST_, l.cache, BL); if (N == 1) values<2>(q, k, H, l.kv, BL, AO + o); else values<8>(q, k, H, l.kv, BL, AO + o); lap("attention, values"); }
            const float *x = AO, *g = GT; auto f = [=](const sycl::sub_group& sg, size_t i) { return blk1(sg, x + i) * sigmoid(blk1(sg, g + i)); }; if (H == 64) quant<64 * HD>(m, CA, f); else quant<32 * HD>(m, CA, f); mat(l.out, CA, m, U + size_t(a) * E); lap("attention, out"); }
    }
    // AX, PH -> RT, SX
    void experts(int il, int N, int n) {
        using namespace hy4; Layer& l = L[il]; half_mat(l.router, PH, LG, EXPERTS, E, N); route(q, N, LG, l.bias, IDS, SH); auto chosen = q.memcpy(host_ids, IDS, size_t(n) * USED * 4); lap("router"); mat(l.lat_down, AX, N, LZ); { const float* z = LZ; quant<LAT>(N, ZA, [=](const sycl::sub_group& sg, size_t i) { return blk1(sg, z + i); }); }
        mat(l.wide, AX, N, FG); mat(l.up, AX, N, FU); { const float *a = FG, *b = FU; quant<LAT>(N, FA, [=](const sycl::sub_group& sg, size_t i) { return silu(blk1(sg, a + i)) * blk1(sg, b + i); }); } mat(l.down, FA, N, SX); lap("shared expert");
        run_experts(il - 1, N, n, ZA, chosen, hy4::LIMIT, false, [&](int J, int T, uint8_t* const* e, const int* t) { hy4::act(q, J, T, e, t, Y1, SA); }); collect(q, N, Y2, WHERE, SH, ZB); mat(l.lat_up, ZB, N, RT); lap("experts together");
    }
    std::vector<float> gram_rows, gram_ok; float *host_gram = nullptr, *host_ok = nullptr; double gram_s = 0; std::future<void> looked;
    void begin(const int* t, int n) override { constexpr int IMAGE = 120120; std::vector<int> own(t, t + n); for (int& x : own) if (x < 0) x = IMAGE; auto was = [&](int k) { return past[k] < -1 ? IMAGE : past[k]; }; const std::array<int, 2> before{was(0), was(1)}; if (looked.valid()) looked.wait(); looked = std::async(std::launch::async, [this, own, before] { grams.look_up(own.data(), int(own.size()), before.data(), gram_rows, gram_ok); }); }
    void body(const int*, int N, int n, bool out, const After& after) override {
        using namespace hy4; const int p0 = pos; { float *x = X; const float* h = U; q.parallel_for(sycl::range<1>(size_t(N) * WIDE), [=](sycl::id<1> i) { const size_t t = i / WIDE, d = i % E; x[i] = h[t * E + d]; }); }
        for (int il = 0; il < LAYERS; il++) { Layer& l = L[il]; may_stop();
            for (size_t k = 0; k < mem.size(); k++) if (grams.layers[k] == il) { if (looked.valid()) { const double a = secs(); looked.get(); gram_s += secs() - a; std::copy(gram_ok.begin(), gram_ok.end(), host_ok); std::fill(host_ok + n, host_ok + N, 0.0f); q.memcpy(OK, host_ok, size_t(N) * 4); } q.wait_and_throw(); std::memset(host_gram, 0, size_t(N) * GRAM * 4); std::memcpy(host_gram, &gram_rows[k * n * GRAM], size_t(n) * GRAM * 4); q.memcpy(GR, host_gram, size_t(N) * GRAM * 4);
                    const float* g = GR; quant<GRAM>(N, GA, [=](const sycl::sub_group& sg, size_t i) { return blk1(sg, g + i); }); mat(mem[k].value, GA, N, VAL); for (int j = 0; j < 4; j++) { mat(mem[k].key[j], GA, N, KEY); remember(q, N, j, X, KEY, VAL, mem[k].g[j], OK); } lap("n-grams"); if (after) after('g', il); }
            mix<8>(q, N, X, l.am.fn, l.am.scale, l.am.base, M); Out a; a.a = AX; hy4::read(q, N, X, M, l.norm, a); lap("streams"); attend(l, N, p0); hy4::write(q, N, X, M, U, nullptr, l.out_norm); if (after) after('a', il);
            mix<8>(q, N, X, l.fm.fn, l.fm.scale, l.fm.base, M); Out f; f.a = AX; f.h = il ? PH : nullptr; hy4::read(q, N, X, M, l.ffn_norm, f); lap("streams");
            if (il) { experts(il, N, n); hy4::write(q, N, X, M, RT, SX, l.ffn_out); } else { for (int a = 0; a < N; a += PART) { const int m = std::min(PART, N - a); mat(l.wide, part(AX, a, E), m, WG); mat(l.up, part(AX, a, E), m, WU); const float *x = WG, *y = WU; quant<FF>(m, WA, [=](const sycl::sub_group& sg, size_t i) { return silu(blk1(sg, x + i)) * blk1(sg, y + i); }); mat(l.down, WA, m, U + size_t(a) * E); } hy4::write(q, N, X, M, U, nullptr, l.ffn_out); lap("dense"); } if (after) after('m', il); }
        if (out) finish(n);
    }
    void finish(int n) { using namespace hy4; const int m = this->tops, k = m > 1 ? 16 : 1; const float* x = X + size_t(n - m) * WIDE; mix<4>(q, k, x, hm.fn, hm.scale, hm.base, M); Out o; o.a = AX; hy4::read(q, k, x, M, head_norm, o); mat(head, AX, k, LOGIT); for (int i = 0; i < m; i++) argmax(q, LOGIT + size_t(i) * C::VOCAB, C::VOCAB, TMP, NEXT + i); lap("head"); }

    // The rows of the windowed layers, and those of an unfinished group of the indexes.
    size_t state_bytes(bool whole, int p) const override { using namespace hy4; size_t n = 0; for (auto& l : L) if (!l.all) n += size_t(std::min(p, SWA)) * ROW * 2; else { n += size_t(p % 4) * 2 * ID * 4; if (whole) n += size_t(p) * mla_bytes(bits) + size_t(p / 4) * ID * 2; } return n; }
    void copy_state(uint8_t* at, bool out, int p, bool whole) override {
        using namespace hy4; auto copy = [&](void* g, size_t n) { if (n) { if (out) q.memcpy(at, g, n); else q.memcpy(g, at, n); } at += n; }; auto around = [&](auto* base, int from, int n, int size, size_t row) { for (int i = 0; i < n;) { const int r = (from + i) % size, k = std::min(n - i, size - r); copy(base + size_t(r) * row, size_t(k) * row * sizeof(*base)); i += k; } };
        for (auto& l : L) if (!l.all) { const int n = std::min(p, SWA); around(l.cache, p - n, n, ring, ROW); } else { around(l.raw, p / 4 * 4, p % 4, index_ring, 2 * ID); if (whole) { copy(l.cache, size_t(p) * mla_bytes(bits)); copy(l.keys, size_t(p / 4) * ID * 2); } }
    }
    void blank() override { for (auto& l : L) { q.memset(l.cache, 0, l.all ? size_t(rows) * mla_bytes(bits) : size_t(ring) * hy4::ROW * 2); if (l.all) q.memset(l.keys, 0, size_t(rows / 4) * hy4::ID * 2); } }
    std::pair<const float*, int> watch() const override { return {X, hy4::WIDE}; }
    std::string more() const override { char b[64]; snprintf(b, sizeof b, ", %.2f s for n-grams", gram_s); return b; }

public:
    Engine(sycl::queue qq, const std::string& path, const LoadOptions& o, int context, int, double, const KvPair& kv, bool, int batch) : Base(qq, path, o, context, batch, Shape{E, hy4::USED, hy4::EXPERTS, hy4::LAT, hy4::LAT, hy4::LAT}, kv.bits), rows(ctx + 32), ring(cap + hy4::SWA + 32), index_ring(cap + 32), grams(file) {
        try { plan(); scratch(); } catch (FitError& x) { throw BudgetError(std::string(x.what()) + ". Use a smaller context or batch"); }
        store.plan(o); fill(); this->pin_common(); host_gram = this->template pin<float>(size_t(cap) * hy4::GRAM); host_ok = this->template pin<float>(cap); store.fill(); { std::vector<const float*> b; for (auto& l : L) if (l.bias) b.push_back(l.bias); this->leave_out(o.profile, b, hy4::EXPERTS); } this->reset();
    }
    ~Engine() { if (looked.valid()) looked.wait(); }
};
} // namespace b4a
