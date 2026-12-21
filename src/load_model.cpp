// Loads a model, verifies every byte in place, and runs the expert kernels on it.
// Usage: load_model model.gguf [--vram-gib X] [--reserve-gib X] [--runtime-gib X] [--profile file] [--no-verify]
//        load_model --refusals model.gguf [incomplete.gguf]
// Exit codes: 0 ok, 1 error or failed check, 3 refused because it would not fit safely.
#include "loader.hpp"
#include "kernels_dense.hpp"
#include <sycl/ext/oneapi/experimental/graph.hpp>
#include <set>
#include <chrono>
#include <random>
using namespace b4a;
static double now() { using c = std::chrono::steady_clock; return std::chrono::duration<double>(c::now().time_since_epoch()).count(); }

static bool device_alive(sycl::queue& q) {
    try { auto* p = sycl::malloc_device<int>(1 << 20, q); if (!p) return false; q.parallel_for(sycl::range<1>(1 << 20), [=](sycl::id<1> i) { p[i] = int(i[0]) * 3; }); int v = 0; q.memcpy(&v, p + 777, 4).wait_and_throw(); sycl::free(p, q); return v == 2331; } catch (...) { return false; }
}

template <Fmt F> static double cpu_dot(const uint8_t* row, int K, const int8_t* x, const float* xd, double& mag) {
    if constexpr (F == Fmt::PTQ1_S) throw std::runtime_error("PTQ1_S experts are tested by bench_fold"); else {
    int8_t w[256]; float s[16]; double y = 0; mag = 0;
    for (int b = 0; b < K / 256; b++) { decode_block<F>(row + b * Tr<F>::block, w, s); for (int r = 0; r < 16; r++) { long a = 0; for (int i = 0; i < 16; i++) a += long(w[16 * r + i]) * x[256 * b + 16 * r + i]; double t = double(s[r]) * xd[(256 * b + 16 * r) / 32] * a; y += t; mag += std::fabs(t); } }
    return y; }
}

template <DFmt F> static double cpu_dot_dense(const uint8_t* row, int K, const int8_t* x, const float* xd, double& mag) {
    std::vector<int> w(K); std::vector<double> s(K / 16), m(K / 16); decode_row<F>(row, K, w.data(), s.data(), m.data()); double y = 0; mag = 0;
    for (int k = 0; k < K; k++) { double a = s[k / 16] * w[k], v = double(x[k]) * xd[k / 32]; y += (a - m[k / 16]) * v; mag += (std::fabs(a) + std::fabs(m[k / 16])) * std::fabs(v); } return y;
}

struct MoeRig {
    struct Input { ActK a; std::vector<int8_t> q; std::vector<float> d; };  // on the GPU, and in natural order on the CPU
    sycl::queue& q; std::map<uint32_t, uint32_t*> tab; uint16_t* pairs; std::map<int, Input> in; ActK H; float *Y, *W; int* ID; std::vector<void*> own;
    template <class T> T* dev(size_t n) { T* p = sycl::malloc_device<T>(n, q); if (!p) throw BudgetError("test buffer refused"); own.push_back(p); return p; }
    template <int K> void input() {
        constexpr int I = sub_per_lane(K), M = I * 16; std::mt19937 r(K); std::normal_distribution<float> n(0, 1); std::vector<float> x(K), d(M); for (auto& v : x) v = 0.3f * n(r);
        Input o{{dev<uint32_t>(M * 8), dev<float>(M), dev<uint32_t>(M)}, std::vector<int8_t>(K), std::vector<float>(K / 32)}; auto* xd = dev<float>(K); q.memcpy(xd, x.data(), K * 4); quantize_act<K>(q, xd, o.a);
        std::vector<uint32_t> w(M * 8); q.memcpy(w.data(), o.a.q, M * 32); q.memcpy(d.data(), o.a.d, M * 4).wait_and_throw();
        for (int sb = 0; sb < K / 32; sb++) { int l = sb / I, i = sb % I; o.d[sb] = d[i * 16 + l]; for (int k = 0; k < 32; k++) o.q[sb * 32 + k] = int8_t(w[(i * 8 + k / 4) * 16 + l] >> (8 * (k & 3))); }
        in[K] = std::move(o);
    }
    MoeRig(sycl::queue& qq) : q(qq) {
        for (uint32_t t : {16u, 17u, 18u, 21u, 22u}) with_fmt(t, [&]<Fmt F> { auto g = grid_table<F>(); tab[t] = dev<uint32_t>(g.size()); q.memcpy(tab[t], g.data(), g.size() * 4).wait(); });
        auto pt = iq4_pair_table(); pairs = dev<uint16_t>(256); q.memcpy(pairs, pt.data(), 512).wait();
        input<256>(); input<512>(); input<2048>(); input<4096>(); input<8192>();
        H = {dev<uint32_t>(1024), dev<float>(128), dev<uint32_t>(128)}; Y = dev<float>(1 << 18); W = dev<float>(8); ID = dev<int>(8 * 64); q.fill(W, 0.125f, 8).wait();
    }
    ~MoeRig() { q.wait(); for (auto* p : own) sycl::free(p, q); }
    void run(Model& m, int l, const int* ids) { auto& L = m.moe[l]; auto* P = m.expert_table + size_t(l) * m.experts; ActK x = in[2048].a;
        if (L.kind == ExpertLayer::IQ) { with_fmt(L.gu_type, [&]<Fmt F> { moe_gate_up<F, false>(q, P, ids, {x.q, x.d}, {H.q, H.d}, tab[L.gu_type]); }); with_fmt(L.dn_type, [&]<Fmt F> { moe_down<F, false, 2>(q, P, ids, W, L.dn_off, {H.q, H.d}, Y, tab[L.dn_type]); }); }
        else { with_dfmt(L.gu_type, [&]<DFmt F> { moe_gate_up_k<F>(q, P, ids, x, H, pairs); }); with_dfmt(L.dn_type, [&]<DFmt F> { moe_down_k<F, 2>(q, P, ids, W, L.dn_off, H, Y, pairs); }); } }
    static double dot(uint32_t t, const uint8_t* base, int r, int K, const int8_t* x, const float* xd, double& mag) { double v = 0; if (!with_fmt(t, [&]<Fmt F> { v = cpu_dot<F>(base + size_t(r) * row_bytes<F>(K), K, x, xd, mag); })) with_dfmt(t, [&]<DFmt F> { v = cpu_dot_dense<F>(base + size_t(r) * src_row_bytes<F>(K), K, x, xd, mag); }); return v; }
    // GPU result from the loaded experts against a CPU result computed from the file itself.
    double check(Model& m, int l, const std::vector<int>& ids) {
        q.memcpy(ID, ids.data(), 32); run(m, l, ID); std::vector<float> y(2048); q.memcpy(y.data(), Y, 8192).wait_and_throw(); auto& L = m.moe[l]; auto& X = in[2048]; std::vector<std::vector<double>> sum(8, std::vector<double>(2048)), mag = sum;
        parallel_for(8, [&](int e) { std::vector<uint8_t> b(m.raw_expert_bytes(l)); m.read_expert(l, ids[e], b.data()); std::vector<int8_t> h(512); float hd[16]; double g;
            for (int k = 0; k < 16; k++) { double v[32], mx = 0; for (int r = 0; r < 32; r++) { double a = dot(L.gu_type, b.data(), k * 32 + r, 2048, X.q.data(), X.d.data(), g), u = dot(L.gu_type, b.data() + L.gu_bytes, k * 32 + r, 2048, X.q.data(), X.d.data(), g); v[r] = a / (1 + std::exp(-a)) * u; mx = std::max(mx, std::fabs(v[r])); }
                hd[k] = float(mx / 127); for (int r = 0; r < 32; r++) h[k * 32 + r] = mx > 0 ? int8_t(std::rint(v[r] * 127 / mx)) : 0; }
            for (int r = 0; r < 2048; r++) { sum[e][r] = 0.125 * dot(L.dn_type, b.data() + 2 * L.gu_bytes, r, 512, h.data(), hd, g); mag[e][r] = 0.125 * g; } });
        double w = 0; for (int r = 0; r < 2048; r++) { double s = 0, g = 1e-30; for (int e = 0; e < 8; e++) { s += sum[e][r]; g += mag[e][r]; } double z = std::fabs(y[r] - s) / g; w = std::max(w, std::isfinite(z) ? z : 1e9); } return w;
    }
    double check_dense(Model& m, const std::string& n) {
        auto& d = m.dense.at(n); const int K = int(d.dims[0]), N = int(d.dims[1]); auto& X = in.at(K); dense_run(q, d.type, K, N, d.ptr, X.a, Y, pairs); std::vector<float> y(N); q.memcpy(y.data(), Y, size_t(N) * 4).wait_and_throw();
        auto& t = m.file.at(n); std::vector<uint8_t> b(t.bytes); m.file.read(t.offset, b.data(), t.bytes); std::vector<double> w(64, 0);
        parallel_for(64, [&](int c) { for (int r = int(int64_t(N) * c / 64); r < int(int64_t(N) * (c + 1) / 64); r++) { double g, v = dot(d.type, b.data(), r, K, X.q.data(), X.d.data(), g), z = std::fabs(y[r] - v) / (g + 1e-30); w[c] = std::max(w[c], std::isfinite(z) ? z : 1e9); } });
        return *std::max_element(w.begin(), w.end());
    }
};

static int refusals(sycl::queue& q, const std::string& good, const std::string& partial) {
    int fails = 0; auto expect = [&](const char* what, auto f) { uint64_t before = free_vram(q); std::string msg; bool refused = false; try { f(); } catch (BudgetError& e) { refused = true; msg = e.what(); } catch (std::runtime_error& e) { refused = true; msg = e.what(); }
        uint64_t after = free_vram(q); bool ok = refused && device_alive(q) && after + 128 * MiB > before; fails += !ok; printf("[refusal] %s: %s\n          %s\n", what, ok ? "PASS" : "FAIL", msg.c_str()); };
    expect("more VRAM than exists", [&] { LoadOptions o; o.limit = 99 * GiB; Model m(q, good, o); });
    expect("budget too small for the dense layers", [&] { LoadOptions o; o.limit = 1200 * MiB; Model m(q, good, o); });
    expect("runtime memory larger than one arena", [&] { LoadOptions o; o.runtime = 5 * GiB; Model m(q, good, o); });
    expect("not enough system RAM", [&] { LoadOptions o; o.limit = 4 * GiB; o.ram_reserve = 60 * GiB; Model m(q, good, o); });
    expect("planning after commit", [&] { VramArenas a(q, GiB, 256 * MiB); a.plan(MiB, "x"); a.commit(); try { a.try_plan(1); } catch (std::logic_error&) { throw BudgetError("adding memory after startup is refused"); } });
    expect("VRAM that Windows silently moved to RAM", [&] { VramArenas a(q, GiB, 0, 3840 * MiB); for (int i = 0; i < 3; i++) a.plan(3840 * MiB, "big block"); while (a.try_plan(64 * MiB)) {} a.commit(); });
    if (!partial.empty()) expect("incomplete file", [&] { Model m(q, partial, {}); });
    printf("%s\n", fails ? "REFUSAL TESTS FAILED" : "all refusals clean, device still working"); return fails ? 1 : 0;
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0); std::vector<std::string> pos; LoadOptions o; bool verify = true, refuse = false;
    try {
        for (int i = 1; i < argc; i++) { std::string a = argv[i]; auto next = [&] { if (++i >= argc) throw std::runtime_error(a + " needs a value"); return std::string(argv[i]); }; auto g = [&] { double v = std::stod(next()); if (!(v >= 0 && v < 4096)) throw std::runtime_error("bad size for " + a); return uint64_t(v * double(GiB)); };
            if (a == "--vram-gib") o.limit = g(); else if (a == "--reserve-gib") o.reserve = g(); else if (a == "--runtime-gib") o.runtime = g(); else if (a == "--profile") o.profile = next(); else if (a == "--no-verify") verify = false; else if (a == "--refusals") refuse = true; else if (a[0] == '-') throw std::runtime_error("unknown option " + a); else pos.push_back(a); }
        if (pos.empty()) { printf("usage: load_model model.gguf [--vram-gib X] [--reserve-gib X] [--runtime-gib X] [--profile file] [--no-verify]\n"); return 1; }
        sycl::device dev; bool found = false; for (auto& p : sycl::platform::get_platforms()) if (p.get_backend() == sycl::backend::ext_oneapi_level_zero) for (auto& d : p.get_devices()) if (d.has(sycl::aspect::ext_intel_matrix)) { dev = d; found = true; }
        if (!found) throw std::runtime_error("no Arc GPU found");
        sycl::queue q(dev, [](sycl::exception_list l) { for (auto& e : l) std::rethrow_exception(e); }, sycl::property::queue::in_order{});
        if (refuse) return refusals(q, pos[0], pos.size() > 1 ? pos[1] : "");
        double t0 = now(); Model m(q, pos[0], o); double dt = now() - t0;
        int rp = 0; for (auto& L : m.moe) rp += L.kind != ExpertLayer::Raw;
        printf("[load] %d layers x %d experts, %.2f GiB file in %.1f s (%.2f GB/s)\n", m.layers, m.experts, gib(m.file.file_size), dt, m.file.file_size / dt / 1e9);
        printf("[load] VRAM %.2f of %.2f GiB budget: runtime %.2f, dense %.2f, experts %.2f | free %.2f GiB before, %.2f after\n", gib(m.vram.planned()), gib(m.vram.budget()), gib(m.runtime_bytes), gib(m.dense_bytes), gib(m.hot_bytes), gib(m.vram.free_at_start()), gib(free_vram(q)));
        printf("[load] experts: %d in VRAM, %d in RAM (%.2f GiB) | %d of %d layers have formats our kernels read\n", m.hot, m.cold, gib(m.cold_bytes), rp, m.layers);
        printf("[load] %.1f s reading the file, %.1f s repacking experts\n", m.read_s, m.pack_s);
        int bad = 0; if (verify) { double a = now(); bad = m.verify(); printf("[verify] %s in %.1f s\n", bad ? "FAILED" : "every dense tensor and expert matches", now() - a); }
        MoeRig rig(q); std::vector<int> ok; for (int l = 0; l < m.layers; l++) if (m.moe[l].kind != ExpertLayer::Raw) ok.push_back(l);
        std::mt19937 rng(3); auto pick = [&](int l, int cold) { std::vector<int> v, r; for (int e = 0; e < m.experts; e++) v.push_back(e); std::shuffle(v.begin(), v.end(), rng); for (int want = 0; want < 2; want++) for (int e : v) if (int(r.size()) < (want ? 8 : cold) && (want ? m.moe[l].vram[e] : !m.moe[l].vram[e])) r.push_back(e); for (int e : v) if (r.size() < 8 && std::find(r.begin(), r.end(), e) == r.end()) r.push_back(e); return r; };
        { int n = 0, f = 0, raw = 0; double w = 0; for (auto& [name, d] : m.dense) if (d.packed) { double e = rig.check_dense(m, name); n++; w = std::max(w, e); if (!(e < 2e-6)) { f++; printf("[dense] FAIL %s (error %.1e)\n", name.c_str(), e); } } else if (d.vram && block_info(d.type).weights > 1) { raw++; printf("[dense] no kernel for %s\n", name.c_str()); }
          bad += f + raw; printf("[dense] %d of %d quantized tensors match the CPU (worst error %.1e)\n", n - f, n + raw, w); }
        { int f = 0, cold = 0; double w = 0; for (int l : ok) { auto ids = pick(l, 3); for (int e : ids) cold += !m.moe[l].vram[e]; double e = rig.check(m, l, ids); w = std::max(w, e); if (!(e < 2e-4)) { f++; printf("[experts] FAIL layer %d (error %.1e)\n", l, e); } }
          bad += f; printf("[experts] %zu of %d layers match the CPU, %d of %zu experts read from RAM (worst error %.1e)\n", ok.size() - f, m.layers, cold, ok.size() * 8, w); }
        if (!ok.empty()) for (int c : {0, 1, 2, 4}) { if (c && !m.cold) break; std::vector<double> ts; int nl = int(std::min<size_t>(ok.size(), 40));
            namespace ex = sycl::ext::oneapi::experimental; ex::command_graph G{q.get_context(), q.get_device()}; G.begin_recording(q); for (int i = 0; i < nl; i++) rig.run(m, ok[i], rig.ID + 8 * i); G.end_recording(q); auto rec = G.finalize();  // recorded once, replayed with new expert ids
            for (int r = 0; r < 24; r++) { std::vector<int> ids; for (int i = 0; i < nl; i++) { auto v = pick(ok[i], c); ids.insert(ids.end(), v.begin(), v.end()); } q.memcpy(rig.ID, ids.data(), ids.size() * 4).wait(); double a = now(); q.ext_oneapi_graph(rec); q.wait_and_throw(); if (r > 3) ts.push_back(now() - a); }
            std::sort(ts.begin(), ts.end()); printf("[speed] %d of 8 experts in RAM: %.0f us per layer, %.2f ms for %d layers\n", c, ts[ts.size() / 2] / nl * 1e6, ts[ts.size() / 2] * 1e3, nl); }
        return bad ? 1 : 0;
    } catch (BudgetError& e) { printf("REFUSED: %s\n", e.what()); return 3; } catch (std::exception& e) { printf("ERROR: %s\n", e.what()); return 1; }
}
