// Drafting with an ordinary small model, for any model that takes guesses from outside (b4a_hint). The small one writes a few tokens ahead, the large one checks them
// in one pass and still picks every token itself. The two may have different vocabularies: then the guesses go over as text.
// The small model sees only the last few thousand tokens. Its cache for a long conversation would cost gigabytes of VRAM, and what a reply repeats from far back is
// found by echo.hpp. How far it guesses depends on how sure it is and never on the clock, so that the same request runs the same passes again.
#pragma once
#include "gguf.hpp"
#include "module_api.h"
#include "tokenizer.hpp"
#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace b4a {
class Guide {
    static constexpr int ROOM = 8192, KEEP = 2048, BACK = 16;  // tokens it can hold, how many of the last ones it starts with, and how far back text is cut into tokens again
    const B4aModule* M; B4aEngine* e = nullptr; int (*back_)(B4aEngine*, int); const Tokenizer& big; Tokenizer own; int vocab; bool same; char err[512] = "";
    std::vector<int> seen;   // what the large model has, as far as it was looked at, in its tokens
    std::vector<int> d;      // what the small model has in its context, in its own
    std::vector<int> at;     // with text: where each of d ends in it
    std::string text; std::vector<float> l;
    void must(int r) { if (r) throw std::runtime_error(std::string("the small drafter: ") + err); }
    void cut(size_t n) { if (n >= d.size()) return; if (n == 0) M->reset(e); else if (!back_(e, int(n))) throw std::runtime_error("the small drafter cannot go back"); d.resize(n); if (!same) at.resize(n); }
    // Reads t after what is there. The scores after the last one are then in l.
    int feed(const std::vector<int>& t) { int next = 0; must(M->eval(e, t.data(), int(t.size()), &next, l.data(), err, sizeof err)); for (int x : t) { if (!same) at.push_back((at.empty() ? 0 : at.back()) + int(own.written(x).size())); d.push_back(x); } return next; }
    double sure(int top) const { double z = 0; const float m = l[top]; for (int i = 0; i < vocab; i++) z += std::exp(l[i] - m); return 1 / z; }
    void forget() { M->reset(e); d.clear(); at.clear(); text.clear(); }
    // Brings the small model to the end of `now`, the conversation in the large one's tokens. Gives its guess for the token after it, or -1.
    int follow(const std::vector<int>& now) {
        size_t c = 0; const size_t n = std::min(seen.size(), now.size()); if (n == seen.size() && std::equal(seen.begin() + (n > 64 ? n - 64 : 0), seen.end(), now.begin() + (n > 64 ? n - 64 : 0))) c = n;  // it went on from there
        if (!c || d.size() + (now.size() - c) + 24 > ROOM || now.size() - c > KEEP) { forget(); c = now.size() > KEEP ? now.size() - KEEP : 0; start = c; }
        std::vector<int> add;
        if (same) { const size_t want = now.size() - start; size_t ok = std::min(d.size(), want); const size_t from = c > start + 32 ? c - start - 32 : 0; size_t i = std::min(from, ok); while (i < ok && d[i] == now[start + i]) i++; cut(std::min(i, want - 1)); add.assign(now.begin() + start + d.size(), now.end()); }
        else {
            for (size_t i = c; i < now.size(); i++) text += big.written(now[i]);
            // Tokens of the small model that still agree with the text. Then back to one that begins a word, since a word may be cut into other tokens now that more of it is there.
            size_t i = d.size(); while (i > 0 && size_t(at[i - 1]) > text.size()) i--; size_t bad = i; for (size_t j = i > 40 ? i - 40 : 0; j < i; j++) { const std::string w = own.written(d[j]); if (text.compare(size_t(at[j]) - w.size(), w.size(), w)) { bad = j; break; } }
            i = bad; size_t k = i; for (int s = 0; k > 0 && s < BACK; s++) { k--; const std::string w = own.written(d[k]); if (!w.empty() && (w[0] == ' ' || w[0] == '\n')) break; }
            const size_t a = k ? size_t(at[k - 1]) : 0; std::vector<int> t = own.encode(text.substr(a)); if (t.empty()) return -1; size_t g = 0; while (g < t.size() && k + g < i && d[k + g] == t[g]) g++; if (g == t.size()) g--; cut(k + g); add.assign(t.begin() + g, t.end());
        }
        seen = now; return feed(add);
    }
    size_t start = 0;
    // The guesses as tokens of the large model, given what it had last.
    std::vector<int> over(const std::vector<int>& now, const std::string& ahead) const {
        size_t a = now.size(); for (int s = 0; a > 0 && s < 8; s++) { a--; const std::string w = big.written(now[a]); if (!w.empty() && (w[0] == ' ' || w[0] == '\n')) break; }
        std::string before; for (size_t i = a; i < now.size(); i++) before += big.written(now[i]); std::vector<int> t = big.encode(before + ahead); const size_t n = now.size() - a;
        if (t.size() > n && std::equal(now.begin() + a, now.end(), t.begin())) return {t.begin() + n, t.end()}; return big.encode(ahead);
    }
public:
    double bar = 0.6;  // the least chance that all guesses so far are right for which one more is worth its time
    int most = 3; long long asked = 0, given = 0;
    Guide(const B4aModule* m, const Gguf& g, const std::string& path, int (*back)(B4aEngine*, int), const Tokenizer& large) : M(m), back_(back), big(large), own(g), vocab(m->info().vocab), same(own.same_as(large)), l(size_t(vocab)) {
        B4aOptions o{}; o.context = ROOM; o.kv = "int8"; o.batch = 512; o.reserve_gib = 0.3; int refused = 0; e = M->open(path.c_str(), &o, err, sizeof err, &refused); if (!e) throw std::runtime_error(err); }
    ~Guide() { if (e) M->close(e); }
    Guide(const Guide&) = delete; Guide& operator=(const Guide&) = delete;
    std::string about() { return std::string(M->info().name) + (same ? ", which has the same vocabulary; " : ", by way of text; ") + M->stats(e); }
    // Up to `want` guesses for what follows `have` and then `next`, in the large model's tokens.
    int guess(const std::vector<int>& have, int next, int want, int* out) {
        std::vector<int> now = have; now.push_back(next); want = std::min(want, most); if (want < 1) return 0; asked++; int x = follow(now); if (x < 0) return 0;
        double all = 1; std::string ahead; int n = 0; std::vector<int> t;
        for (;;) {
            all *= sure(x); if (all < bar) break; if (own.is_end(x)) { if (same) out[n++] = x; break; }
            if (same) out[n++] = x; else { ahead += own.written(x); t.push_back(x); n++; } if (n >= want) break;
            if (all * 0.8 < bar) break;  // the next one would hardly pass
            x = feed({x}); }
        if (!same) { if (ahead.empty()) return 0; t = over(now, ahead); n = std::min(int(t.size()), want); std::copy(t.begin(), t.begin() + n, out); } given += n; return n;
    }
};
} // namespace b4a
