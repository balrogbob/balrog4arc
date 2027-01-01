// Several conversations in one pass (B4A_SEATS, see engine.hpp): the joint answers against those of each conversation alone, and the speed.
// test_crew <module.dll> <model.gguf> <text file> [context] [seats] [tokens]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>
#include "../src/gguf.hpp"
#include "../src/tokenizer.hpp"
#include "../src/module_api.h"
#define NOMINMAX
#include <windows.h>  // last: its macros clash with names in the headers above
using namespace b4a;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char** argv) { try {
    const std::string dll = argv[1], model = argv[2]; const int ctx = argc > 4 ? atoi(argv[4]) : 8192, S = argc > 5 ? atoi(argv[5]) : 4, N = argc > 6 ? atoi(argv[6]) : 64; _putenv_s("B4A_SEATS", std::to_string(S).c_str());
    HMODULE h = LoadLibraryExA(dll.c_str(), nullptr, 0); if (!h) throw std::runtime_error("cannot load the module"); auto fn = [&](const char* n) { auto p = GetProcAddress(h, n); if (!p) throw std::runtime_error(std::string("no ") + n); return p; };
    auto M = reinterpret_cast<const B4aModule* (*)()>(fn("b4a_module"))(); auto seats = reinterpret_cast<int (*)(B4aEngine*)>(fn("b4a_seats")); auto sit = reinterpret_cast<int (*)(B4aEngine*, int, char*, int)>(fn("b4a_sit"));
    auto crew = reinterpret_cast<int (*)(B4aEngine*, const int*, const int*, int, int*, const float**, char*, int)>(fn("b4a_crew")); char err[1024] = ""; auto must = [&](int r) { if (r) throw std::runtime_error(err); };
    std::string text; { FILE* f = fopen(argv[3], "rb"); if (!f) throw std::runtime_error("no text"); char b[65536]; size_t k; while ((k = fread(b, 1, sizeof b, f))) text.append(b, k); fclose(f); } Gguf g(model); Tokenizer tok(g); const auto all = tok.encode(text); const int V = M->info().vocab;
    B4aOptions o{}; o.context = ctx; o.reserve_gib = 1; o.kv = "int8"; o.batch = 1024; int refused = 0; B4aEngine* e = M->open(model.c_str(), &o, err, sizeof err, &refused); if (!e) throw std::runtime_error(err); const int most = std::min(S, crew(e, nullptr, nullptr, 0, nullptr, nullptr, nullptr, 0)); B4aStatus st{}; M->status(e, &st);
    printf("%s: %d seats of %d tokens, up to %d in a pass, %.2f GiB in VRAM, %d experts in RAM\n", M->info().name, seats(e), ctx, most, st.vram_gib, st.experts_in_ram); if (seats(e) != S) throw std::runtime_error("not the seats asked for");
    std::vector<std::vector<int>> p(S), ref(S); std::vector<std::vector<float>> score(S); for (int s = 0; s < S; s++) { const size_t n = std::min<size_t>(200 + 333 * s, all.size() / 2), at = (all.size() - n) * s / S; p[s].assign(all.begin() + at, all.begin() + at + n); }
    auto start = [&](int s) { int x; must(sit(e, s, err, sizeof err)); M->reset(e); must(M->eval(e, p[s].data(), int(p[s].size()), &x, nullptr, err, sizeof err)); return x; };
    double alone = 0; for (int s = 0; s < S; s++) { int x = start(s); score[s].resize(size_t(N) * V); const double t = now(); for (int i = 0; i < N; i++) { ref[s].push_back(x); must(M->eval(e, &ref[s].back(), 1, &x, score[s].data() + size_t(i) * V, err, sizeof err)); } alone += now() - t; ref[s].push_back(x); }
    int bad = 0; auto check = [&](const char* what, auto pick) {  // the same tokens again, several conversations at a time
        for (int s = 0; s < S; s++) start(s); std::vector<int> at(S); int same = 0, seen = 0; double kl = 0, worst = 0;
        for (int step = 0;; step++) { std::vector<int> who, t; for (int s : pick(step)) if (at[s] < N) { who.push_back(s); t.push_back(ref[s][at[s]]); } if (std::all_of(at.begin(), at.end(), [&](int a) { return a >= N; })) break; if (who.empty()) continue; if (step > 100 * N) throw std::runtime_error("the test does not end");
            int next[16]; const float* l; must(crew(e, who.data(), t.data(), int(who.size()), next, &l, err, sizeof err));
            for (size_t i = 0; i < who.size(); i++) { const int s = who[i]; const float *a = score[s].data() + size_t(at[s]) * V, *b = l + i * V; double ma = -1e9, mb = -1e9; for (int v = 0; v < V; v++) { ma = std::max<double>(ma, a[v]); mb = std::max<double>(mb, b[v]); } double za = 0, zb = 0; for (int v = 0; v < V; v++) { za += std::exp(a[v] - ma); zb += std::exp(b[v] - mb); }
                double d = 0; for (int v = 0; v < V; v++) { const double la = a[v] - ma - std::log(za), lb = b[v] - mb - std::log(zb); d += std::exp(la) * (la - lb); } kl += d; worst = std::max(worst, d); seen++; same += next[i] == ref[s][++at[s]]; }
            if (step % 7 == 3) { const int s = who[0]; must(sit(e, s, err, sizeof err)); B4aMark* k = M->mark(e, step % 2, err, sizeof err); if (!k) throw std::runtime_error(err); int x; must(M->eval(e, p[0].data(), 5, &x, nullptr, err, sizeof err)); must(M->rewind(e, k, err, sizeof err)); M->unmark(k); } }  // a detour of one conversation in between, and back
        const bool ok = same >= seen * 0.97 && kl / seen < 0.01; bad += !ok; printf("%s %s: %d of %d first choices the same, KL %.5f on average, %.4f at most\n", ok ? "right" : "WRONG", what, same, seen, kl / seen, worst); };
    std::vector<int> every; for (int s = 0; s < most; s++) every.push_back(s);
    check("turns of changing groups", [&](int step) { std::vector<int> w; const int n = 1 + step % most; for (int i = 0; i < n; i++) w.push_back((step * 3 + i) % S); std::sort(w.begin(), w.end()); w.erase(std::unique(w.begin(), w.end()), w.end()); return w; });
    if (most == S) check("all together", [&](int) { return every; });
    printf("alone: %.1f tokens/s\n", S * N / alone);
    for (int n = 1; n <= most; n++) { int x[16], y[16]; for (int s = 0; s < n; s++) x[s] = start(s); for (int i = 0; i < 4; i++) { must(crew(e, every.data(), x, n, y, nullptr, err, sizeof err)); std::copy(y, y + n, x); } const double t = now(); for (int i = 0; i < N; i++) { must(crew(e, every.data(), x, n, y, nullptr, err, sizeof err)); std::copy(y, y + n, x); } const double d = now() - t; printf("%d at once: %.2f ms a pass, %.1f tokens/s each, %.1f together\n", n, d / N * 1000, N / d, n * N / d); fflush(stdout); }
    M->close(e); printf(bad ? "FAILED\n" : "all right\n"); return bad; } catch (std::exception& x) { printf("error: %s\n", x.what()); return 1; } }
