// Checks a module's checking of guessed tokens: the same tokens one at a time, and in passes with right and wrong guesses, must give the same probabilities
// after every token, also after the wrong guesses have been taken back.
//   test_hint module.dll model ids.txt [steps] [context]     ids.txt: the prompt's token ids (balrog --tokenize)
#include "module_api.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#define NOMINMAX
#include <windows.h>

static double kl(const float* a, const float* b, int n) {
    auto z = [&](const float* x) { const double m = *std::max_element(x, x + n); double s = 0; for (int i = 0; i < n; i++) s += std::exp(x[i] - m); return m + std::log(s); };
    const double za = z(a), zb = z(b); double d = 0; for (int i = 0; i < n; i++) { const double p = a[i] - za; d += std::exp(p) * (p - (b[i] - zb)); } return d;
}
int main(int c, char** v) try {
    if (c < 4) { printf("test_hint module.dll model ids.txt [steps] [context]\n"); return 1; }
    HMODULE h = LoadLibraryA(v[1]); if (!h) throw std::runtime_error("cannot load the module"); auto get = reinterpret_cast<const B4aModule* (*)()>(reinterpret_cast<void*>(GetProcAddress(h, "b4a_module"))); auto hint = reinterpret_cast<int (*)(B4aEngine*, const int*, int)>(reinterpret_cast<void*>(GetProcAddress(h, "b4a_hint")));
    if (!get || !hint) throw std::runtime_error("no module, or one without b4a_hint"); const B4aModule* M = get(); const B4aInfo info = M->info(); const int V = info.vocab, steps = c > 4 ? atoi(v[4]) : 40; char err[512] = ""; int refused = 0; auto must = [&](int r) { if (r) throw std::runtime_error(err); };
    B4aOptions o{}; o.context = c > 5 ? atoi(v[5]) : 2048; o.reserve_gib = 1; o.kv = "int8"; o.batch = 512; B4aEngine* e = M->open(v[2], &o, err, sizeof err, &refused); if (!e) throw std::runtime_error(err); const int most = hint(e, nullptr, 0); printf("%s: %d guesses at most\n", info.name, most); if (most < 1) return 1;
    std::vector<int> ids; { std::ifstream f(v[3]); for (int x; f >> x;) ids.push_back(x); } int next = 0; must(M->eval(e, ids.data(), int(ids.size()), &next, nullptr, err, sizeof err)); B4aMark* k = M->mark(e, 0, err, sizeof err); if (!k) throw std::runtime_error(err);
    std::vector<int> a{next}; std::vector<std::vector<float>> A, B; std::vector<float> l(V); for (int i = 0; i < steps; i++) { must(M->eval(e, &a[i], 1, &next, l.data(), err, sizeof err)); A.push_back(l); a.push_back(next); if (i % 8 == 7) { printf("%d tokens one at a time\n", i + 1); fflush(stdout); } }
    double noise = 0; must(M->rewind(e, k, err, sizeof err)); for (int i = 0; i < std::min(steps, 12); i++) { must(M->eval(e, &a[i], 1, &next, l.data(), err, sizeof err)); noise = std::max(noise, kl(A[i].data(), l.data(), V)); } printf("one at a time again: worst KL %.6f\n", noise); fflush(stdout);
    // The control: the module's own batches, as it reads a prompt, against one token at a time. Guesses cannot agree better than these.
    printf("read as one batch, the last token's KL:"); for (int n : {2, 4, 6, 8, 12, 16, 24, 32}) if (n <= steps) { must(M->rewind(e, k, err, sizeof err)); must(M->eval(e, a.data(), n, &next, l.data(), err, sizeof err)); printf(" %d: %.6f", n, kl(A[n - 1].data(), l.data(), V)); } printf("\n"); fflush(stdout);
    must(M->rewind(e, k, err, sizeof err)); const int plan[] = {3, most, 0, 5, 1, 2}; double in = 0, after = 0, in_w = 0, after_w = 0; int in_n = 0, after_n = 0, same = 0, all = 0;
    auto top = [&](const float* x) { return int(std::max_element(x, x + V) - x); };
    for (int i = 0, turn = 0; i + most + 2 < steps; turn++) {
        const int right = std::min(plan[turn % 6], most); int g[16], t[16], n = 0; for (int j = 0; j < most; j++) g[j] = j < right ? a[i + 1 + j] : (a[i + 1 + j] + 1 + j) % 1000 + 50; const int took = hint(e, g, most); const float* x = nullptr; must(M->propose(e, a[i], 0, t, &n, &x, err, sizeof err)); if (n != took) throw std::runtime_error("took " + std::to_string(took) + " guesses, checked " + std::to_string(n));
        const int keep = std::min(right, n) + 1; for (int j = 0; j < keep; j++) { const double d = kl(A[i + j].data(), x + size_t(j) * V, V); in += d; in_w = std::max(in_w, d); in_n++; all++; same += top(A[i + j].data()) == top(x + size_t(j) * V); }
        must(M->accept(e, keep, err, sizeof err)); i += keep; must(M->eval(e, &a[i], 1, &next, l.data(), err, sizeof err)); const double d = kl(A[i].data(), l.data(), V); after += d; after_w = std::max(after_w, d); after_n++; all++; same += top(A[i].data()) == next; i++; }
    printf("in passes with guesses: mean KL %.6f, worst %.6f (%d tokens)\nthe token after each: mean KL %.6f, worst %.6f (%d tokens)\nsame top token %d of %d\n", in / in_n, in_w, in_n, after / after_n, after_w, after_n, same, all); fflush(stdout);
    must(M->rewind(e, k, err, sizeof err)); int wrong = 0, rounds = 0; std::vector<int> w{a[0]}; while (int(w.size()) + most + 1 < steps) { const int i = int(w.size()) - 1; int g[16], got[16], n = 0; for (int j = 0; j < most; j++) g[j] = j == 4 && rounds % 2 ? 77 : a[i + 1 + j]; hint(e, g, most); must(M->draft(e, w.back(), 0, got, &n, err, sizeof err)); w.insert(w.end(), got, got + n); rounds++; }
    for (size_t i = 0; i < w.size(); i++) wrong += w[i] != a[i]; printf("by draft(): %zu tokens in %d passes, %d differ from one at a time\n", w.size() - 1, rounds, wrong); M->unmark(k); M->close(e); return 0;
} catch (std::exception& x) { fprintf(stderr, "ERROR %s\n", x.what()); return 1; }
