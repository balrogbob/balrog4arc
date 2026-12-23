// Checks echo.hpp without a GPU: replays replies that are already known and counts what the guesses would have brought.
// test_echo model.gguf most prompt.txt reply.txt [prompt.txt reply.txt ...]
#include "gguf.hpp"
#include "tokenizer.hpp"
#include "echo.hpp"
#include <chrono>
#include <cstdio>
#include <stdexcept>
using namespace b4a;
static std::string text(const char* p) { FILE* f = fopen(p, "rb"); if (!f) throw std::runtime_error(std::string("cannot open ") + p); std::string s; char b[65536]; size_t k; while ((k = fread(b, 1, sizeof b, f))) s.append(b, k); fclose(f); return s; }
struct Run { int passes = 0, hinted = 0, right = 0; double worst = 0, sum = 0; std::vector<int> pattern; };
static Run replay(Echo& e, std::vector<int> have, const std::vector<int>& reply, int most) {
    Run r; e.begin(most); for (size_t i = 0; i + 1 < reply.size();) { int g[8]; const auto a = std::chrono::steady_clock::now(); int n = e.guess(have, reply[i], most, g); const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count(); if (r.passes) r.worst = std::max(r.worst, ms), r.sum += ms;
        while (n > 0 && n != 1 && n != 3 && n != 7) n--; if (n) e.took(n); int k = 0; while (k < n && i + 1 + k + 1 < reply.size() && g[k] == reply[i + 1 + k]) k++;
        have.insert(have.end(), reply.begin() + i, reply.begin() + i + k + 1); i += k + 1; e.learn(k + 1); r.passes++; r.hinted += n > 0; r.right += k; r.pattern.push_back(n * 8 + k); } return r;
}
int main(int c, char** v) try {
    if (c < 5) { puts("test_echo model.gguf most prompt.txt reply.txt ..."); return 1; } Gguf g(v[1], true); Tokenizer tok(g); const int most = atoi(v[2]); int bad = 0; Echo kept;
    for (int i = 3; i + 1 < c; i += 2) { const auto p = tok.encode(text(v[i])), a = tok.encode(text(v[i + 1])); Echo e; const Run r = replay(e, p, a, most), again = replay(e, p, a, most), other = replay(kept, p, a, most); const bool same = r.pattern == again.pattern && r.pattern == other.pattern; bad += !same;
        printf("%-34s %6zu + %5zu tokens | tokens a pass %.2f | with guesses %4d of %4d passes, %.2f right in each | %.4f ms each, at most %.2f | %s\n", v[i + 1] + (strlen(v[i + 1]) > 34 ? strlen(v[i + 1]) - 34 : 0), p.size(), a.size(), double(a.size() - 1) / r.passes, r.hinted, r.passes, r.hinted ? double(r.right) / r.hinted : 0, r.sum / std::max(1, r.passes - 1), r.worst, same ? "repeats exactly" : "DOES NOT REPEAT"); }
    return bad != 0;
} catch (std::exception& x) { puts(x.what()); return 1; }
