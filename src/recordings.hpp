// How long a recording (a SYCL command graph) may be used.
//
// THE RULE, for every engine that replays recordings: count the launches of each recording and make it anew after renew_after() of them.
// On the Arc A770M a recording starts more slowly each time it runs, and nothing but recording it again helps: not a new chat, not a pause. Mistral fell from 19 to 6.6 tok/s
// in 20 minutes of writing, a Qwen from 56 to 28. Short tests do not show it. Found twice, on 2026-12-29: see docs/MODULE_GUIDE.md, "Recordings grow old".
//
//     Age age[W + 1];
//     if (age[T].over() && graphs[T]) { q.wait_and_throw(); graphs[T].reset(); renewed++; }   // wait first: it may still be running
//     if (!graphs[T]) { graphs[T] = record(...); age[T].fresh(); }
//     age[T].ran();
#pragma once
#include <algorithm>
#include <cstdlib>

// B4A_RENEW=N: after how many launches (0: never).
inline int renew_after() { static const int n = [] { const char* s = std::getenv("B4A_RENEW"); return s ? std::clamp(std::atoi(s), 0, 1 << 30) : 128; }(); return n; }

struct Age {
    int runs = 0;
    bool over() const { return renew_after() && runs >= renew_after(); }
    void fresh() { runs = 0; }
    void ran(int n = 1) { runs += n; }
};
