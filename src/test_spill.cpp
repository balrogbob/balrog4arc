// Do layers in system RAM (spill.hpp), copied or computed by the CPU, change the probabilities? One run saves them for a real text, the next ones compare with it.
//   test_spill module.dll model ids.txt scores.bin [context] [kv]     the first run writes scores.bin; B4A_SPILL and B4A_SPILL_CPU say what stays in RAM
#include "module_api.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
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
static LONG WINAPI crashed(EXCEPTION_POINTERS* x) {  // where it was: the module and the offset in it, of this call and of the ones above it
    auto say = [](const void* a) { HMODULE m = nullptr; char n[MAX_PATH] = "?"; GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, static_cast<const char*>(a), &m); if (m) GetModuleFileNameA(m, n, MAX_PATH); const char* b = strrchr(n, '\\'); printf("  %s + 0x%llx\n", b ? b + 1 : n, (unsigned long long)(static_cast<const char*>(a) - reinterpret_cast<const char*>(m))); };
    printf("CRASH %lx, access %llu of %llx, thread %lu\n", x->ExceptionRecord->ExceptionCode, (unsigned long long)x->ExceptionRecord->ExceptionInformation[0], (unsigned long long)x->ExceptionRecord->ExceptionInformation[1], GetCurrentThreadId()); say(x->ExceptionRecord->ExceptionAddress);
    void* up[24]; const int n = CaptureStackBackTrace(0, 24, up, nullptr); for (int i = 0; i < n; i++) say(up[i]); fflush(stdout); return EXCEPTION_EXECUTE_HANDLER;
}
int main(int c, char** v) try {
    SetUnhandledExceptionFilter(crashed); setvbuf(stdout, nullptr, _IONBF, 0);
    if (c < 5) { printf("test_spill module.dll model ids.txt scores.bin [context] [kv]\n"); return 1; } HMODULE h = LoadLibraryA(v[1]); if (!h) throw std::runtime_error("cannot load the module");
    auto get = reinterpret_cast<const B4aModule* (*)()>(reinterpret_cast<void*>(GetProcAddress(h, "b4a_module"))); auto hint = reinterpret_cast<int (*)(B4aEngine*, const int*, int)>(reinterpret_cast<void*>(GetProcAddress(h, "b4a_hint"))); if (!get || !hint) throw std::runtime_error("no module, or one without b4a_hint");
    const B4aModule* M = get(); const int V = M->info().vocab; char err[512] = ""; int refused = 0; printf("loading\n"); auto must = [&](int r) { if (r) throw std::runtime_error(err); return r; };
    B4aOptions o{}; o.context = c > 5 ? atoi(v[5]) : 4096; o.reserve_gib = 1; o.kv = c > 6 ? v[6] : "int8"; o.batch = 512; B4aEngine* e = M->open(v[2], &o, err, sizeof err, &refused); if (!e) throw std::runtime_error(err);
    printf("loaded\n"); std::vector<int> ids; { std::ifstream f(v[3]); for (int x; f >> x;) ids.push_back(x); } const int most = hint(e, nullptr, 0); if (int(ids.size()) < 256) throw std::runtime_error("needs a text of 256 tokens or more");
    std::vector<float> all; std::vector<const char*> kind; std::vector<float> l(V); int next = 0; auto keep = [&](const float* x, const char* k) { all.insert(all.end(), x, x + V); kind.push_back(k); };
    must(M->eval(e, ids.data(), 193, &next, l.data(), err, sizeof err)); keep(l.data(), "a prompt's end"); int at = 193;
    for (int i = 0; i < 16; i++) { must(M->eval(e, &ids[at++], 1, &next, l.data(), err, sizeof err)); keep(l.data(), "one at a time"); }
    for (int size : {3, 7, 15, 3, 7}) if (size <= most && at + size + 1 < int(ids.size())) { hint(e, &ids[at + 1], size); int t[32]; const float* x = nullptr; int n = 0; must(M->propose(e, ids[at], size, t, &n, &x, err, sizeof err)); for (int j = 0; j <= n; j++) keep(x + size_t(j) * V, n > 7 ? "passes of 16" : n > 3 ? "passes of 8" : "passes of 4"); must(M->accept(e, n + 1, err, sizeof err)); at += n + 1; }
    printf("computed\n"); M->close(e); printf("closed\n"); std::ifstream f(v[4], std::ios::binary); if (!f) { std::ofstream(v[4], std::ios::binary).write(reinterpret_cast<const char*>(all.data()), std::streamsize(all.size() * 4)); double sure = 0; for (size_t i = 0; i < kind.size(); i++) { const float* x = &all[i * V]; const double m = *std::max_element(x, x + V); double s = 0; for (int j = 0; j < V; j++) s += std::exp(x[j] - m); sure += 1 / s; } printf("saved %zu, the best token has %.0f%% on average\n", kind.size(), 100 * sure / double(kind.size())); return 0; }
    std::vector<float> ref(all.size()); f.read(reinterpret_cast<char*>(ref.data()), std::streamsize(ref.size() * 4)); if (!f) throw std::runtime_error("scores.bin is of another test"); std::vector<std::string> names; bool ok = true;
    for (auto* k : kind) if (std::find(names.begin(), names.end(), k) == names.end()) names.push_back(k);
    for (auto& n : names) { double sum = 0, worst = 0, diff = 0; int m = 0, same = 0; for (size_t i = 0; i < kind.size(); i++) if (n == kind[i]) { const float *a = &ref[i * V], *b = &all[i * V]; const double d = kl(a, b, V); sum += d; worst = std::max(worst, d); m++; same += std::max_element(a, a + V) - a == std::max_element(b, b + V) - b; for (int j = 0; j < V; j++) diff = std::max(diff, double(std::fabs(a[j] - b[j]))); }
        ok &= worst < 0.02; printf("%s: KL mean %.2e, worst %.2e, largest difference of a score %.4f, same best token %d of %d\n", n.c_str(), sum / m, worst, diff, same, m); }
    printf(ok ? "ok\n" : "DIFFERENT\n"); return !ok;
} catch (std::exception& x) { fprintf(stderr, "ERROR %s\n", x.what()); return 1; }
