// Checks repeat.hpp: test_repeat [file of int32 token ids, from which token on]...   Prints where a reply is found to go in circles.
#include <cstdio>
#include <cstdlib>
#include <random>
#include "repeat.hpp"
static int first(const std::vector<int>& t, size_t from, int last) { b4a::Circles c; for (size_t i = from; i < t.size(); i++) { c.add(t[i]); if (c.stuck(last)) return int(i - from) + 1; } return -1; }
int main(int n, char** v) {
    using C = b4a::Circles; std::mt19937 r(1); auto some = [&](int k) { std::vector<int> a(k); for (int& x : a) x = int(r() % 50000); return a; }; auto times = [](std::vector<int> a, int k) { std::vector<int> b; while (k--) b.insert(b.end(), a.begin(), a.end()); return b; };
    int bad = 0; auto want = [&](const char* s, bool ok, int at) { printf("%s  %s (%d)\n", ok ? "pass" : "FAIL", s, at); bad += !ok; };
    int a = first(some(100000), 0, C::THINKING); want("new text is never stuck", a < 0, a);
    a = first(times(some(2500), 3), 0, C::THINKING); want("a file written three times is not", a < 0, a);
    a = first(times(some(333), 40), 0, C::THINKING); want("333 tokens over and over are", a > 0 && a < 3500, a);
    a = first(times(some(1), 6000), 0, C::REPLY); want("one token over and over is", a > 0 && a < 4100, a);
    a = first(times(some(1), 3000), 0, C::REPLY); want("3,000 zeros in an answer are not", a < 0, a);
    auto t = times(some(2000), 12); for (size_t i = 0; i < t.size(); i += 700) t[i] = int(r() % 50000); a = first(t, 0, C::THINKING); want("nearly the same 2,000 tokens over and over are", a > 0 && a < 12000, a);
    for (int i = 1; i + 1 < n; i += 2) { FILE* f = fopen(v[i], "rb"); if (!f) return 1; std::vector<int> x; int k; while (fread(&k, 4, 1, f) == 1) x.push_back(k); fclose(f); const size_t from = atoi(v[i + 1]); printf("%zu tokens of reply: thinking %d, answer %d\n", x.size() - from, first(x, from, C::THINKING), first(x, from, C::REPLY)); }
    return bad;
}
