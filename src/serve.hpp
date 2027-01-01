// The engine as a background process for serve/server.py. Reads commands on stdin, writes one JSON object per line to stdout.
//   aside ...   as gen, but at once: a reply at work stands still meanwhile and then goes on as if nothing had been (for the chat page)
//   gen ID MAX TEMP TOP_K TOP_P MIN_P PRESENCE FREQUENCY SEED COLD BYTES IMAGES\n<prompt><images>     stop ID\n     tok ID BYTES\n<text>     quit\n
// Text goes out as hex, since a token can end in the middle of a UTF-8 character.
// speak ID MAX TEMP SEED BYTES\n<prompt> answers with "sound" events: 16-bit samples, 24,000 a second, MAX steps of 80 ms at most. TEMP < 0: the model's own.
// A recording among the images is KEY SAMPLES 0\n<32-bit floats, 16,000 a second>, and has <|audio|> in the prompt.
// An image is KEY WIDTH HEIGHT\n<RGB bytes>. KEY identifies its content. The prompt has one <|image_pad|> (or what the model has in its place) for each.
#pragma once
#include "module_api.h"
#include "tokenizer.hpp"
#include "keep.hpp"
#include "learn.hpp"
#include "echo.hpp"
#include "guide.hpp"
#include "repeat.hpp"
#include "sampler.hpp"
#include "vision_api.h"
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <deque>
#include <fcntl.h>
#include <memory>
#include <io.h>
#include <mutex>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <thread>

namespace b4a {
inline int (*thin_module)(B4aEngine*, const int*) = nullptr;  // a module's b4a_thin, if it has one
// Experts to leave out: percent to prune, percent to merge, 1: merge first, 1: by the use since loading, 1: evenly over the layers, percent of the most used that stay.
// Then how many layers follow, and for each its own two percentages, -1: as the others.
struct Thin { std::vector<int> w = std::vector<int>(7); bool any() const { return w[0] || w[1] || std::any_of(w.begin() + 7, w.end(), [](int x) { return x > 0; }); }
    // "0-9=0/0,12=50/25": layers = prune / merge
    void layers(const std::string& s) { w.resize(7); w[6] = 0; for (size_t i = 0; i < s.size();) { size_t e = std::min(s.find(',', i), s.size()); int a = 0, b = 0, p = 0, m = 0; const std::string x = s.substr(i, e - i); i = e + 1; if (std::sscanf(x.c_str(), "%d-%d=%d/%d", &a, &b, &p, &m) != 4) { if (std::sscanf(x.c_str(), "%d=%d/%d", &a, &p, &m) != 3) throw std::runtime_error("layers are given as 0-9=0/0,12=50/25 (prune/merge)"); b = a; }
            if (a < 0 || b < a || b > 999 || p < 0 || p > 100 || m < 0 || m > 100) throw std::runtime_error("no such layers or percentages: " + x); if (b >= w[6]) { w[6] = b + 1; w.resize(size_t(7 + 2 * w[6]), -1); } for (int l = a; l <= b; l++) w[size_t(7 + 2 * l)] = p, w[size_t(8 + 2 * l)] = m; } }
    static Thin of(const std::string& s) { Thin t; std::istringstream in(s); for (int i = 0; i < 6; i++) if (!(in >> t.w[size_t(i)])) throw std::runtime_error("six numbers are needed: " + s); for (int i : {0, 1, 5}) t.w[size_t(i)] = std::clamp(t.w[size_t(i)], i ? 0 : -1, 100); std::string l; if (in >> l && l != "-") t.layers(l); return t; } };
inline int (*hint_module)(B4aEngine*, const int*, int) = nullptr;  // a module's b4a_hint, if it has one
inline void (*cancel_module)(bool (*)()) = nullptr;  // a module's b4a_cancel, if it has one
inline int (*sit_module)(B4aEngine*, int, char*, int) = nullptr; inline int (*crew_module)(B4aEngine*, const int*, const int*, int, int*, const float**, char*, int) = nullptr;  // a module's b4a_sit and b4a_crew
inline void (*tell_ahead)(B4aEngine*, const int*, int) = nullptr;  // a module's b4a_ahead, if it has one
inline int (*state_module)(B4aEngine*, int, const float*, float*, char*, int) = nullptr;  // a module's b4a_state, if it has one
struct ServeOptions { const B4aSoundModule* sounds = nullptr; int draft = 1, batch = 1024, marks = 16; double park_gib = 8, keep_gib = 0, resume = 0; int keep_chats = 0; std::string keep_dir, key; Guide* guide = nullptr; /* a small model that drafts */ Thin thin; int guide_bar = 60, guide_most = 3; const B4aVisionModule* eyes = nullptr; B4aVision* vision = nullptr; int image_tokens = 0; Learned learned; int seats = 1; /* conversations that are computed together */ bool circles = false; /* circles: let a reply repeat itself without end */ };

class Server {
    struct Picture { std::string key; int w = 0, h = 0; std::vector<uint8_t> rgb; /* or, with h = 0, the w samples of a recording */ };
    static constexpr int LONGEST = 16000 * 320;  // samples in one recording
    struct Job { std::vector<Picture> pictures; std::string kind; long long id = 0; int max = 0, top_k = 20; double temp = 0, top_p = 1, min_p = 0, presence = 0, frequency = 0; unsigned long long seed = 0; bool cold = false, raise = false, dead = false; /* dead: stopped before it began. raise: hand a reply that goes in circles back, to go on with more loops */ std::string text; };
    // B4A_DRAFTS names a file with a number of drafts, read before every step: for comparing them without loading the model each time.
    int drafts() const { static const char* path = std::getenv("B4A_DRAFTS"); int n = o.draft; if (path) if (FILE* f = std::fopen(path, "r")) { if (std::fscanf(f, "%d", &n) != 1) n = o.draft; std::fclose(f); } return n; }
    // Guesses from the conversation's own text (echo.hpp). B4A_ECHO=0 turns them off; the name of a file with 0 or 1 in it: read before every request, for comparing.
    Echo echo; bool echoes() const { static const char* s = std::getenv("B4A_ECHO"); if (!hint_module) return false; if (!s) return true; if (s[1] == 0) return *s != '0'; int n = 1; if (FILE* f = std::fopen(s, "r")) { if (std::fscanf(f, "%d", &n) != 1) n = 1; std::fclose(f); } return n != 0; }
    struct Mark { int pos; std::shared_ptr<B4aMark> m; };
    struct Parked { std::vector<int> have; std::vector<Mark> marks; std::shared_ptr<B4aMark> all; uint64_t bytes = 0; };
    Keeper files;                   // conversations kept in files, for the next time this model is loaded
    const B4aModule* M; B4aEngine* e; const Tokenizer& tok; const int vocab; ServeOptions o; char err[1024] = ""; bool copied = true;
    std::vector<int> have;          // the tokens in the context. An image row has an id above all tokens, made from the image's content
    int cell = 32;                  // the pixels that one image row covers, along each side
    static constexpr int ROW = 1 << 30; std::deque<std::pair<std::string, std::shared_ptr<std::vector<float>>>> seen;  // images already turned into rows, newest last
    std::vector<Mark> marks;        // checkpoints along them, in order
    std::vector<Parked> parked;     // other conversations, put aside in system RAM, oldest first
    std::mutex mu; std::condition_variable cv; std::deque<Job> jobs; bool closed = false; std::atomic<long long> stopped{-1}, current{-1}, aside{-1}, aside_stopped{-1}; bool guest = false;  // aside: the reply that another one stands still for, or that came while none was at work
    static inline Server* self = nullptr; std::atomic<bool> reading{false}; static bool cancelled() { if (!self || !self->reading) return false; if (self->many()) return self->is_stopped(self->reads); const long long a = self->aside; return a >= 0 ? self->aside_stopped == a : self->stopped == self->current; }  // asked by the engine within a batch of the prompt

    static double now() { using c = std::chrono::steady_clock; return std::chrono::duration<double>(c::now().time_since_epoch()).count(); }
    static void say(const char* f, ...) { va_list a; va_start(a, f); vprintf(f, a); va_end(a); fputc('\n', stdout); fflush(stdout); }
    static std::string hex(const std::string& s) { static const char* d = "0123456789abcdef"; std::string r; for (unsigned char c : s) { r += d[c >> 4]; r += d[c & 15]; } return r; }
    std::mutex thin_mu; Thin thin_to = o.thin; std::atomic<int> thin_asked{o.thin.any()}; int thin_done = 0; std::atomic<int> guide_bar{o.guide_bar}, guide_most{o.guide_most}; // "thin" with the first six numbers of Thin and the layers or -, and "guide BAR MOST" (0: the small model rests), at once, also in the middle of a reply
    void apply() { if (o.guide) { o.guide->bar = guide_bar / 100.0; o.guide->most = guide_most; } const int n = thin_asked; if (n != thin_done && thin_module) { Thin t; { std::lock_guard g(thin_mu); t = thin_to; } if (thin_module(e, t.w.data()) < 0) fprintf(stderr, "cannot leave out experts of this model\n"); thin_done = n; } }
    std::atomic<int> pause_ms{0}; void breathe() const { if (const int n = pause_ms) std::this_thread::sleep_for(std::chrono::milliseconds(n)); }  // after every step, so that a hot card can cool ("pace <ms>")
    void must(int r) { if (r) throw std::runtime_error(err); }
    void status() { B4aStatus s{}; s.experts_cpu = -1; M->status(e, &s); say("{\"ev\":\"status\",\"pos\":%d,\"context\":%d,\"resident\":%d,\"experts\":%d,\"experts_in_ram\":%d,\"lodging\":%d,\"vram_gib\":%.3f,\"runtime_gib\":%.3f,\"dense_gib\":%.3f,\"experts_gib\":%.3f,\"free_gib\":%.3f,\"marks\":%zu,\"marks_mib\":%zu,\"parked\":%zu,\"parked_gib\":%.2f,\"expert_uses\":%.0f,\"expert_uses_ram\":%.0f,\"experts_copied\":%.0f,\"experts_cpu\":%.0f}", s.pos, s.context, s.resident, s.experts, s.experts_in_ram, s.lodging, s.vram_gib, s.runtime_gib, s.dense_gib, s.experts_gib, s.free_gib, marks.size(), marks.size() * s.mark_mib, parked.size(), double(std::accumulate(parked.begin(), parked.end(), uint64_t(0), [](uint64_t a, auto& p) { return a + p.bytes; })) / 1073741824.0, s.expert_uses, s.expert_uses_ram, s.experts_copied, s.experts_cpu); }

    void listen() {
        auto line = [&](std::string& s) { s.clear(); int c; while ((c = getchar()) != EOF && c != '\n') s += char(c); return c != EOF || !s.empty(); };
        for (std::string s; line(s);) {
            std::vector<std::string> w; for (size_t i = 0; i < s.size();) { size_t k = std::min(s.find(' ', i), s.size()); if (k > i) w.push_back(s.substr(i, k - i)); i = k + 1; } if (w.empty()) continue;
            if (w[0] == "quit") break; if (w[0] == "stop" && w.size() == 2) { const long long id = std::atoll(w[1].c_str()); std::lock_guard<std::mutex> g(mu); if (many()) { stops.insert(id); continue; } bool waits = false; for (auto& x : jobs) if (x.id == id && x.kind == "aside") waits = x.dead = true; if (!waits) (id == aside ? aside_stopped : stopped) = id; continue; } if (w[0] == "thin" && w.size() == 8) { std::string l; for (size_t i = 1; i < 8; i++) l += w[i] + " "; try { const Thin t = Thin::of(l); std::lock_guard g(thin_mu); thin_to = t; thin_asked++; } catch (std::exception& x) { fprintf(stderr, "thin: %s\n", x.what()); } continue; } if (w[0] == "guide" && w.size() == 3) { guide_bar = std::clamp(std::atoi(w[1].c_str()), 1, 99); guide_most = std::clamp(std::atoi(w[2].c_str()), 0, 15); continue; } if (w[0] == "pace" && w.size() == 2) { pause_ms = std::clamp(std::atoi(w[1].c_str()), 0, 5000); continue; }
            Job j; j.kind = w[0]; size_t bytes = 0;
            if ((w[0] == "gen" || w[0] == "aside" || w[0] == "keep") && w.size() == 14) { j.id = std::atoll(w[1].c_str()); j.max = std::atoi(w[2].c_str()); j.temp = std::atof(w[3].c_str()); j.top_k = std::atoi(w[4].c_str()); j.top_p = std::atof(w[5].c_str()); j.min_p = std::atof(w[6].c_str()); j.presence = std::atof(w[7].c_str()); j.frequency = std::atof(w[8].c_str()); j.seed = std::strtoull(w[9].c_str(), nullptr, 10); j.cold = w[10] == "1"; bytes = std::strtoull(w[11].c_str(), nullptr, 10); j.pictures.resize(std::min(256ull, std::strtoull(w[12].c_str(), nullptr, 10))); j.raise = w[13] == "1"; }
            else if (w[0] == "speak" && w.size() == 6) { j.id = std::atoll(w[1].c_str()); j.max = std::atoi(w[2].c_str()); j.temp = std::atof(w[3].c_str()); j.seed = std::strtoull(w[4].c_str(), nullptr, 10); bytes = std::strtoull(w[5].c_str(), nullptr, 10); }
            else if (w[0] == "tok" && w.size() == 3) { j.id = std::atoll(w[1].c_str()); bytes = std::strtoull(w[2].c_str(), nullptr, 10); } else { fprintf(stderr, "bad command\n"); break; }
            j.text.resize(bytes); if (bytes && fread(j.text.data(), 1, bytes, stdin) != bytes) break;
            bool ok = true; for (auto& p : j.pictures) { std::string h; char k[80] = ""; ok = line(h) && sscanf(h.c_str(), "%79s %d %d", k, &p.w, &p.h) == 3 && o.vision; if (ok && p.h == 0 && o.sounds && (o.sounds->can(o.vision) & 2) && p.w >= 1 && p.w <= LONGEST) { p.key = k; p.rgb.resize(size_t(p.w) * 4); if (fread(p.rgb.data(), 1, p.rgb.size(), stdin) == p.rgb.size()) continue; ok = false; break; }
                ok = ok && p.w >= cell && p.h >= cell && p.w % cell == 0 && p.h % cell == 0 && int64_t(p.w / cell) * (p.h / cell) <= o.image_tokens; if (!ok) break; p.key = k; p.rgb.resize(size_t(p.w) * p.h * 3); if (fread(p.rgb.data(), 1, p.rgb.size(), stdin) != p.rgb.size()) { ok = false; break; } }
            if (!ok) { fprintf(stderr, "bad image\n"); break; }
            { std::lock_guard<std::mutex> g(mu); jobs.push_back(std::move(j)); } cv.notify_one();
        }
        { std::lock_guard<std::mutex> g(mu); if (current >= 0) stopped = current.load(); if (aside >= 0) aside_stopped = aside.load(); closed = true; } cv.notify_all();
    }

    // ---- Several conversations at once (--seats). Each request has a thread and a seat of the engine. A thread works on the card only while it holds `card`. While a prompt is read, the others
    // wait, but get a few steps after every batch. A step that writes is made together: whoever comes last runs it for all.
    enum class Does { Nothing, Reads, Writes }; struct Place { std::vector<int> have; std::vector<Mark> marks; Does does = Does::Nothing; double used = 0; Echo echo; int reply = 0; /* where its last reply began */ std::vector<int> wants; /* the prompt that is being read */ }; struct Row { int seat, token, next = 0; bool scores = false, done = false; std::vector<float> l; };
    std::vector<Place> places; int here = 0, most_rows = 1, spare_steps = 0; std::mutex card; std::condition_variable turn; int starters = 0, calls = 0; /* those that wait for a start which another one reads, and how often they were called to look again */ std::atomic<int> comers{0}; /* requests that want to begin: a mutex is not fair, and those at work would hardly ever let them in */ std::vector<Row*> rows_due; std::set<long long> stops; std::atomic<long long> reads{-1}; static constexpr int STEPS_BETWEEN = 8; int owed = 0;  // steps after a full batch of a prompt; short pieces count by their length, or the many short prompts of agents would mostly wait
    static inline thread_local std::unique_lock<std::mutex>* hold = nullptr; static inline thread_local int mine = 0;
    bool many() const { return places.size() > 1; }
    bool is_stopped(long long id) { std::lock_guard<std::mutex> g(mu); return closed || stops.count(id); }
    void place(int s) { if (s == here) return; std::swap(have, places[size_t(here)].have); std::swap(marks, places[size_t(here)].marks); std::swap(have, places[size_t(s)].have); std::swap(marks, places[size_t(s)].marks); here = s; must(sit_module(e, s, err, sizeof err)); }
    int count(Does d) const { int n = 0; for (auto& p : places) n += p.does == d; return n; }
    void call() { if (starters) { calls++; comers += starters; turn.notify_all(); } }  // each of them counts as a comer until it has looked: otherwise one that writes alone would never let them in
    void does(Does d) { if (places[size_t(mine)].does == Does::Reads && d != Does::Reads) call(); places[size_t(mine)].does = d; places[size_t(mine)].used = now(); turn.notify_all(); }
    const std::vector<int>& have_of(int s) const { return s == here ? have : places[size_t(s)].have; } const std::vector<Mark>& marks_of(int s) const { return s == here ? marks : places[size_t(s)].marks; }
    // Finds a seat for a prompt: the one whose conversation it continues, or else the one that has been idle longest. What another seat already holds of its start is copied from there.
    void choose(const std::vector<int>& t, bool cold) {
        // Agents often begin at the same moment with the same long start: one reads it, the others wait and take it over.
        auto comes = [&] {
            int ready = 0; for (int s = 0; s < int(places.size()); s++) ready = std::max(ready, usable(have_of(s), marks_of(s), t));
            for (int s = 0; s < int(places.size()); s++) if (auto& p = places[size_t(s)]; p.does == Does::Reads) { const size_t m = std::min(p.wants.size(), t.size()); const int same = int(std::mismatch(t.begin(), t.begin() + m, p.wants.begin()).first - t.begin()); if (same > ready + 2048 && int(have_of(s).size()) < same) return true; }
            return false; };
        if (!cold && comes()) { int seen = calls; starters++; do { turn.wait(*hold, [&] { return calls != seen; }); comers -= calls - seen; seen = calls; turn.notify_all(); } while (comes()); starters--; }
        int best = -1, kept = 0, old = -1; for (int s = 0; s < int(places.size()); s++) { if (places[size_t(s)].does != Does::Nothing) continue; const int u = cold ? 0 : usable(have_of(s), marks_of(s), t); if (u > kept && (u == int(have_of(s).size()) || (places[size_t(s)].reply > 64 && u + 64 >= places[size_t(s)].reply))) { kept = u; best = s; } if (old < 0 || places[size_t(s)].used < places[size_t(old)].used) old = s; }
        if (old < 0) throw std::logic_error("no seat is free"); mine = best >= 0 ? best : old; places[size_t(mine)].wants = t; does(Does::Reads); place(mine); if (cold) return;
        kept = usable(have, marks, t); for (auto& p : parked) kept = std::max(kept, usable(p.have, p.marks, t)); int from = -1; for (int s = 0; s < int(places.size()); s++) if (s != mine) if (const int u = usable(have_of(s), marks_of(s), t); u > kept + 2048) { kept = u; from = s; } if (from < 0) return;
        const double t0 = now(); place(from); MEMORYSTATUSEX ms{}; ms.dwLength = sizeof ms; const uint64_t need = M->bytes(e); if (need > (2ull << 30) || !GlobalMemoryStatusEx(&ms) || std::min(ms.ullAvailPhys, ms.ullAvailPageFile) < need + (4ull << 30)) return place(mine);
        std::shared_ptr<B4aMark> all(M->mark(e, 1, err, sizeof err), [f = M->unmark](B4aMark* k) { if (k) f(k); }); if (!all) throw std::runtime_error(err); auto h = have; auto k = marks; place(mine); if (int(have.size()) >= Keeper::LEAST) park();
        must(M->rewind(e, all.get(), err, sizeof err)); have = std::move(h); marks = std::move(k); if (kept < int(have.size())) { while (!marks.empty() && marks.back().pos > kept) marks.pop_back(); must(M->rewind(e, marks.back().m.get(), err, sizeof err)); have.resize(size_t(kept)); }
        fprintf(stderr, "took the first %d tokens from another conversation in %.0f ms\n", kept, (now() - t0) * 1e3);
    }
    void let_in() { if (comers) turn.wait(*hold, [&] { return !comers; }); }
    void let_others(int n) {  // after n tokens of a prompt
        call(); let_in(); place(mine); if (!count(Does::Writes)) { owed = 0; return; } const int full = std::max(1, o.batch); owed = std::min(owed + n * STEPS_BETWEEN, full * STEPS_BETWEEN); const int steps = owed / full; if (!steps) return; owed -= steps * full; spare_steps = steps; turn.notify_all(); turn.wait(*hold, [&] { return spare_steps <= 0 || !count(Does::Writes); }); spare_steps = 0; place(mine);
    }
    // Feeds a token together with those of the other conversations. pick gets the scores (only if `scores`) and the likeliest token, and chooses while the others go on.
    template <class Fn> int together(int token, bool scores, Fn&& pick) {
        Row r{mine, token}; r.scores = scores; rows_due.push_back(&r);
        auto due = [&] { return !rows_due.empty() && int(rows_due.size()) >= std::min(most_rows, count(Does::Writes)) && (spare_steps > 0 || !count(Does::Reads)); };
        for (; !r.done; turn.wait(*hold, [&] { return r.done || due(); })) if (due()) {
            std::vector<Row*> go(rows_due.begin(), rows_due.begin() + std::min<size_t>(rows_due.size(), size_t(most_rows))); rows_due.erase(rows_due.begin(), rows_due.begin() + go.size()); std::sort(go.begin(), go.end(), [](Row* a, Row* b) { return a->seat < b->seat; });
            int who[16], tokens[16], next[16]; bool want = false; for (size_t i = 0; i < go.size(); i++) { who[i] = go[i]->seat; tokens[i] = go[i]->token; want |= go[i]->scores; } const float* l = nullptr; must(crew_module(e, who, tokens, int(go.size()), next, want ? &l : nullptr, err, sizeof err));
            must(sit_module(e, here, err, sizeof err)); for (size_t i = 0; i < go.size(); i++) { (go[i]->seat == here ? have : places[size_t(go[i]->seat)].have).push_back(go[i]->token); if (go[i]->scores) go[i]->l.assign(l + i * size_t(vocab), l + (i + 1) * size_t(vocab)); go[i]->next = next[i]; go[i]->done = true; } if (spare_steps > 0) spare_steps--; breathe(); turn.notify_all(); if (r.done) break; }
        hold->unlock(); const int x = pick(r.l.data(), r.next); hold->lock(); let_in(); place(mine); return x;
    }
    void work() {  // one of as many threads as there are seats
        for (;;) { Job j; { std::unique_lock<std::mutex> l(mu); cv.wait(l, [&] { return closed || !jobs.empty(); }); if (closed) return; j = std::move(jobs.front()); jobs.pop_front(); }
            comers++; std::unique_lock<std::mutex> l(card); comers--; turn.notify_all(); hold = &l; try { if (j.kind == "tok") say("{\"ev\":\"count\",\"id\":%lld,\"n\":%zu}", j.id, tok.encode(j.text).size()); else { mine = -1; generate(j); if (mine >= 0) { does(Does::Nothing); if (j.kind != "keep") learn(false); } } std::lock_guard<std::mutex> g(mu); stops.erase(j.id); }
            catch (std::exception& x) { say("{\"ev\":\"fatal\",\"id\":%lld,\"hex\":\"%s\"}", j.id, hex(x.what()).c_str()); fprintf(stderr, "ERROR: %s\n", x.what()); fflush(nullptr); std::_Exit(4); } hold = nullptr; }
    }

    void save_mark() {
        const int at = int(have.size()); if (o.marks < 1 || at < 64 || (!marks.empty() && at - marks.back().pos < 64)) return; std::shared_ptr<B4aMark> m(M->mark(e, 0, err, sizeof err), M->unmark); if (!m) throw std::runtime_error(err); marks.push_back({at, std::move(m)});
        if (int(marks.size()) > o.marks) { size_t best = 1; int gap = INT32_MAX; for (size_t i = 1; i + 1 < marks.size(); i++) if (marks[i + 1].pos - marks[i - 1].pos < gap) { gap = marks[i + 1].pos - marks[i - 1].pos; best = i; } marks.erase(marks.begin() + (marks.size() > 2 ? best : 0)); }
    }
    // How much of t a conversation already holds: all of it, when t continues it, or up to its last checkpoint before they part.
    static int usable(const std::vector<int>& h, const std::vector<Mark>& k, const std::vector<int>& t) {
        size_t same = 0; while (same < h.size() && same < t.size() && h[same] == t[same]) same++; if (same == h.size() && same < t.size()) return int(same);
        for (size_t i = k.size(); i--;) if (k[i].pos <= int(same) && k[i].pos < int(t.size())) return k[i].pos; return 0;
    }
    // What a file gets of a conversation: the whole cache, its first checkpoint and its last three. Returns the size.
    uint64_t pack(const Parked& p, std::vector<int>& at, std::vector<Keeper::Blob>& b) {
        uint64_t size = 4096 + p.have.size() * 4; auto add = [&](B4aMark* m) { Keeper::Blob x; M->pack(m, &x.head, &x.head_size, &x.data, &x.size); size += x.size; b.push_back(x); }; add(p.all.get());
        for (size_t k = 0; k < p.marks.size(); k++) if (k == 0 || k + 3 >= p.marks.size()) { at.push_back(p.marks[k].pos); add(p.marks[k].m.get()); } return size;
    }
    // System RAM has no more room for this conversation. In a file it can still come back without being read again: a model that leads agents goes through several in turn.
    void spill(const Parked& p) {
        if (!files.on() || int(p.have.size()) < Keeper::LEAST) return; const double t0 = now(); std::vector<int> at; std::vector<Keeper::Blob> b; const uint64_t size = pack(p, at, b);
        if (files.write(p.have, at, b)) fprintf(stderr, "moved a conversation of %zu tokens from RAM to a file, %.2f GiB in %.1f s\n", p.have.size(), size / 1073741824.0, now() - t0);
    }
    // Copies the conversation to system RAM, so that another can have the context and this one can come back without being read again.
    void park() {
        const uint64_t need = M->bytes(e), most = uint64_t(o.park_gib * 1073741824.0); if (need > most) return; uint64_t used = 0; for (auto& p : parked) used += p.bytes; while (!parked.empty() && used + need > most) { spill(parked.front()); used -= parked.front().bytes; parked.erase(parked.begin()); }
        MEMORYSTATUSEX ms{}; ms.dwLength = sizeof ms; if (!GlobalMemoryStatusEx(&ms) || ms.ullAvailPhys < need + (2ull << 30) || ms.ullAvailPageFile < need + (3ull << 30)) { for (auto& p : parked) spill(p); parked.clear(); return; }
        std::shared_ptr<B4aMark> m(M->mark(e, 1, err, sizeof err), M->unmark); if (!m) throw std::runtime_error(err); parked.push_back({have, marks, std::move(m), need});
    }
    // Looks for a conversation in the files that shares more than `least` tokens with t, and brings the best one back to system RAM.
    // Their tokens are known from the start, so only the file that is wanted gets read. Returns its place in `parked`, or -1.
    int restore(const std::vector<int>& t, int least) {
        {
            files.look();  // one may have come back from the archive
            Keeper::Entry* pick = nullptr; for (auto& f : files.list) { std::vector<Mark> k; for (int p : f.marks) k.push_back({p, nullptr}); if (const int u = usable(f.have, k, t); u > least) { least = u; pick = &f; } } if (!pick) return -1;
            return fetch(*pick);
        }
    }
    // Reads one saved conversation to the end of `parked`. Returns its place, or -1.
    int fetch(Keeper::Entry& f) {
        {
            Keeper::Entry* pick = &f; MEMORYSTATUSEX ms{}; ms.dwLength = sizeof ms; if (!GlobalMemoryStatusEx(&ms) || ms.ullAvailPhys < pick->bytes + (4ull << 30)) return -1;
            const double t0 = now(); Parked p; p.have = pick->have; *err = 0;
            const bool ok = files.read(*pick, [&](int i, const void* head, uint64_t hn, uint64_t n) -> void* { void* d = nullptr; std::shared_ptr<B4aMark> m(M->unpack(e, head, hn, &d, n, err, sizeof err), [f = M->unmark](B4aMark* k) { if (k) f(k); }); if (!m) return nullptr; if (i < 0) { p.all = m; p.bytes = n; } else p.marks.push_back({pick->marks[i], m}); return d; });
            if (!ok) { fprintf(stderr, "a saved conversation could not be read, so it was left out: %s (%s)\n", pick->path.c_str(), *err ? err : "the file is damaged"); files.list.erase(files.list.begin() + (pick - files.list.data())); return -1; }
            fprintf(stderr, "read a saved conversation of %zu tokens, %.2f GiB in %.1f s\n", p.have.size(), pick->bytes / 1073741824.0, now() - t0); files.touch(*pick); parked.push_back(std::move(p)); return int(parked.size()) - 1;
        }
    }
    // After a restart: brings back the conversations that were saved since `o.resume` (Unix time), the newest one into the context and the others
    // to system RAM, as they were. Those that do not fit stay in their files, and a prompt that continues one still finds it.
    void resume() {
        using fc = std::filesystem::file_time_type::clock; if (!files.on() || o.resume <= 0) return; const double age = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count() - o.resume; const auto from = fc::now() - std::chrono::duration_cast<fc::duration>(std::chrono::duration<double>(age));
        std::vector<std::pair<std::filesystem::file_time_type, std::string>> back; for (auto& f : files.list) if (f.used >= from) back.push_back({f.used, f.path}); std::sort(back.rbegin(), back.rend()); if (back.empty()) return;
        std::vector<Parked> got; uint64_t used = 0; const uint64_t most = uint64_t(o.park_gib * 1073741824.0);
        for (auto& b : back) { auto f = std::find_if(files.list.begin(), files.list.end(), [&](auto& x) { return x.path == b.second; }); if (f == files.list.end() || (!got.empty() && used + f->bytes > most)) continue; const auto was = f->used; const uint64_t n = f->bytes; if (fetch(*f) < 0) continue;
            if (f = std::find_if(files.list.begin(), files.list.end(), [&](auto& x) { return x.path == b.second; }); f != files.list.end()) { std::error_code x; f->used = was; std::filesystem::last_write_time(std::filesystem::u8path(f->path), was, x); }  // reading them newest first must not turn their order round
            if (!got.empty()) used += n; got.push_back(std::move(parked.back())); parked.pop_back(); }
        if (got.empty()) return; must(M->rewind(e, got[0].all.get(), err, sizeof err)); have = std::move(got[0].have); marks = std::move(got[0].marks); for (size_t i = got.size(); i-- > 1;) parked.push_back(std::move(got[i]));
        fprintf(stderr, "resumed %zu of %zu conversations, %zu tokens in the context\n", got.size(), back.size(), have.size());
    }
    // Writes the conversations in RAM and the one in the context to files. Called when the engine is about to close.
    void keep_all() {
        if (!files.on()) return; const double t0 = now(); for (int s = 1; s < int(places.size()); s++) { place(s); if (int(have.size()) >= Keeper::LEAST) park(); } if (many()) place(0);
        if (int(have.size()) >= Keeper::LEAST) { const uint64_t need = M->bytes(e); MEMORYSTATUSEX ms{}; ms.dwLength = sizeof ms; if (GlobalMemoryStatusEx(&ms) && std::min(ms.ullAvailPhys, ms.ullAvailPageFile) > need + (4ull << 30)) if (std::shared_ptr<B4aMark> m(M->mark(e, 1, err, sizeof err), [f = M->unmark](B4aMark* k) { if (k) f(k); }); m) parked.push_back({have, marks, m, need}); else fprintf(stderr, "could not copy the last conversation from the GPU: %s\n", err), copied = false;
            else fprintf(stderr, "the last conversation is not saved: a copy needs %.1f GiB, and %.1f GiB of memory is free, of which 4 stay free\n", need / 1073741824.0, std::min(ms.ullAvailPhys, ms.ullAvailPageFile) / 1073741824.0); }
        // Each with its first checkpoint and its last three. The newest conversations that fit together are written, newest last.
        struct Out { const Parked* p; std::vector<int> at; std::vector<Keeper::Blob> b; }; std::vector<Out> all; uint64_t sum = 0;
        for (size_t i = parked.size(); i--;) {
            auto& p = parked[i]; if (int(p.have.size()) < Keeper::LEAST) continue; Out o{&p, {}, {}}; const uint64_t size = pack(p, o.at, o.b); if (!files.fits(sum + size, all.size() + 1)) break; sum += size; all.push_back(std::move(o));
        }
        int n = 0; for (size_t i = all.size(); i--;) n += files.write(all[i].p->have, all[i].at, all[i].b);
        if (n) fprintf(stderr, "saved %d conversation%s in %.1f s\n", n, n == 1 ? "" : "s", now() - t0);
    }
    // For the archive: finds the conversation that keeps the most of t, in the context, in system RAM or in a file, and names a file with it.
    // least: where the chat's own text begins, as what stands before it (the system prompt and the tools) is the same in many chats.
    void hand_over(const Job& j, const std::vector<int>& t) {
        auto say_it = [&](const std::string& file, int kept, bool made) { say("{\"ev\":\"end\",\"id\":%lld,\"reason\":\"kept\",\"file\":\"%s\",\"kept\":%d,\"made\":%s,\"prompt\":%zu}", j.id, hex(file).c_str(), kept, made ? "true" : "false", t.size()); };
        if (!files.on()) return say_it("", 0, false); files.look(); int best = usable(have, marks, t), from = -1; for (size_t i = 0; i < parked.size(); i++) if (const int u = usable(parked[i].have, parked[i].marks, t); u > best) { best = u; from = int(i); }
        const Keeper::Entry* file = nullptr; for (auto& f : files.list) { std::vector<Mark> k; for (int p : f.marks) k.push_back({p, nullptr}); if (const int u = usable(f.have, k, t); u > best || (u == best && u > 0)) { best = u; file = &f; } }
        if (best <= std::max(j.max, Keeper::LEAST)) return say_it("", best, false); if (file) return say_it(file->path, best, false);
        Parked now_there; const Parked* p = from >= 0 ? &parked[size_t(from)] : &now_there;
        if (from < 0) { const uint64_t need = M->bytes(e); MEMORYSTATUSEX ms{}; ms.dwLength = sizeof ms; if (!GlobalMemoryStatusEx(&ms) || std::min(ms.ullAvailPhys, ms.ullAvailPageFile) < need + (4ull << 30)) { fprintf(stderr, "not enough free memory to copy a conversation for the archive\n"); return say_it("", best, false); }
            std::shared_ptr<B4aMark> m(M->mark(e, 1, err, sizeof err), [f = M->unmark](B4aMark* k) { if (k) f(k); }); must(m ? 0 : 1); now_there = {have, marks, m, need}; }
        std::vector<Keeper::Blob> b; std::vector<int> pos; pack(*p, pos, b);
        const auto to = files.aside(j.id); const uint64_t size = files.size(p->have, pos, b); std::error_code x; const auto s = std::filesystem::space(to.parent_path(), x); if (x || s.available < size + (1ull << 30)) { fprintf(stderr, "not enough disk space to hand a conversation to the archive\n"); return say_it("", best, false); }
        const bool ok = files.store(to, size, p->have, pos, b); const auto u = to.u8string(); say_it(ok ? std::string(u.begin(), u.end()) : "", best, ok);
    }
    // Makes the context a prefix of t, keeping as much of it as it can. At least one token of t is left to feed.
    int rewind(const std::vector<int>& t, bool cold) {
        if (guest) {  // the conversation it came from is put aside already, and comes back from there
            const int best = cold ? 0 : usable(have, marks, t); if (best && best == int(have.size())) return best; while (!marks.empty() && marks.back().pos > best) marks.pop_back();
            if (!best) { M->reset(e); have.clear(); marks.clear(); return 0; } must(M->rewind(e, marks.back().m.get(), err, sizeof err)); have.resize(best); return best; }
        int best = cold ? 0 : usable(have, marks, t), from = -1; if (!cold) for (size_t i = 0; i < parked.size(); i++) if (const int u = usable(parked[i].have, parked[i].marks, t); u > best + 256) { best = u; from = int(i); }
        if (!cold) if (const int f = restore(t, best + 2048); f >= 0) { from = f; best = usable(parked[f].have, parked[f].marks, t); }
        if (from < 0 && best && best == int(have.size())) return best;
        Parked p; if (from >= 0) { p = std::move(parked[from]); parked.erase(parked.begin() + from); }  // out of the list first, so that park() cannot drop it
        if (int(have.size()) - (from >= 0 ? 0 : best) >= Keeper::LEAST) park();
        if (from >= 0) { must(M->rewind(e, p.all.get(), err, sizeof err)); have = std::move(p.have); marks = std::move(p.marks); if (best == int(have.size())) return best; }
        while (!marks.empty() && marks.back().pos > best) marks.pop_back();
        if (!best) { M->reset(e); have.clear(); marks.clear(); return 0; }
        must(M->rewind(e, marks.back().m.get(), err, sizeof err)); have.resize(best); return best;
    }

    // The rows of an image, from the encoder or from the last time it was seen.
    std::shared_ptr<std::vector<float>> look(const Picture& p) {
        for (auto i = seen.begin(); i != seen.end(); ++i) if (i->first == p.key) { auto r = *i; seen.erase(i); seen.push_back(r); return r.second; }
        int row, cell, extra; uint64_t vram; o.eyes->about(o.vision, &row, &cell, &extra, &vram); auto r = std::make_shared<std::vector<float>>(p.h ? size_t(p.w / cell + extra) * (p.h / cell) * row : size_t(o.sounds->hear_rows(o.vision, p.w)) * row); if (!p.h) must(o.sounds->hear(o.vision, reinterpret_cast<const float*>(p.rgb.data()), p.w, r->data(), err, sizeof err)); else must(o.eyes->encode(o.vision, p.rgb.data(), p.w, p.h, r->data(), err, sizeof err));
        seen.push_back({p.key, r}); size_t sum = 0; for (auto& s : seen) sum += s.second->size() * 4; while (seen.size() > 1 && sum > (512u << 20)) { sum -= seen.front().second->size() * 4; seen.pop_front(); } return r;
    }

    // Says the text of the prompt, which the model's template for speech has made. Every step gives 80 ms of sound and the row that the model reads next.
    void speak(const Job& j) {
        const std::vector<int> t = tok.encode(j.text); B4aStatus st{}; M->status(e, &st); const int P = int(t.size()); auto end = [&](const char* why, int made) { say("{\"ev\":\"end\",\"id\":%lld,\"reason\":\"%s\",\"prompt\":%d,\"cached\":0,\"context\":%d,\"made\":%d}", j.id, why, P, st.context, made); };
        if (!o.sounds || !state_module || !(o.sounds->can(o.vision) & 4)) return end("mute", 0); if (!P) return end("empty", 0); if (P + 16 >= st.context) return end("too_long", 0);
        rewind(t, true); say("{\"ev\":\"start\",\"id\":%lld,\"prompt\":%d,\"cached\":0}", j.id, P); const char* why = "stop"; int made = 0, at = 0; if (P > 1) { int next; must(M->eval(e, t.data(), at = P - 1, &next, nullptr, err, sizeof err)); }
        int row, c, x; uint64_t v; o.eyes->about(o.vision, &row, &c, &x, &v); std::vector<float> state(row), back(row), pcm(4096); auto send = [&](int n) { if (!n) return; std::string s(size_t(n) * 2, 0); for (int i = 0; i < n; i++) { const int16_t y = int16_t(std::lround(std::clamp(pcm[i], -1.0f, 1.0f) * 32767)); std::memcpy(&s[size_t(i) * 2], &y, 2); } say("{\"ev\":\"sound\",\"id\":%lld,\"hex\":\"%s\"}", j.id, hex(s).c_str()); };
        must(o.sounds->start(o.vision, j.temp, unsigned(j.seed), err, sizeof err)); must(state_module(e, t[P - 1], nullptr, state.data(), err, sizeof err));
        for (;;) { int n = 0, over = 0; if (stopped == j.id) { why = "cancel"; break; } if (made >= j.max || P + made + 1 >= st.context) { why = "length"; break; } must(o.sounds->step(o.vision, state.data(), back.data(), pcm.data(), &n, &over, err, sizeof err)); if (over) break; made++; send(n); breathe(); must(state_module(e, 0, back.data(), state.data(), err, sizeof err)); }
        int n = 0; must(o.sounds->stop(o.vision, pcm.data(), &n, err, sizeof err)); send(n); M->reset(e); have.clear(); marks.clear(); end(why, made); status();
    }

    // Answers the requests that must not wait, each with the context as it stands. Afterwards the context is what it was, to the byte. True: there was one.
    bool answer_asides() {
        for (bool any = false;; any = true) {
            Job a; { std::lock_guard<std::mutex> g(mu); auto i = std::find_if(jobs.begin(), jobs.end(), [](const Job& x) { return x.kind == "aside"; }); if (closed || i == jobs.end()) return any; a = std::move(*i); jobs.erase(i); aside = a.id; }
            answer_aside(a); aside = -1; }
    }
    void answer_aside(const Job& a) {
        auto no = [&](const char* why) { say("{\"ev\":\"end\",\"id\":%lld,\"reason\":\"%s\"}", a.id, why); }; if (a.dead) return no("cancel");
        std::shared_ptr<B4aMark> all; const auto own = have; const auto own_marks = marks; const double t0 = now();
        if (!have.empty()) { const uint64_t need = M->bytes(e); MEMORYSTATUSEX ms{}; ms.dwLength = sizeof ms; if (!GlobalMemoryStatusEx(&ms) || ms.ullAvailPhys < need + (2ull << 30) || ms.ullAvailPageFile < need + (3ull << 30)) return no("busy");
            all.reset(M->mark(e, 1, err, sizeof err), M->unmark); if (!all) throw std::runtime_error(err); }
        const double t1 = now(); guest = true; generate(a); guest = false; const double t2 = now(); if (!all) return;
        must(M->rewind(e, all.get(), err, sizeof err)); have = own; marks = own_marks; fprintf(stderr, "answered beside a conversation of %zu tokens: put aside in %.0f ms, back in %.0f ms\n", own.size(), (t1 - t0) * 1e3, (now() - t2) * 1e3);
    }

    void generate(const Job& j) { apply();
        auto gone = [&] { if (many()) return is_stopped(j.id); return (guest ? aside_stopped : stopped) == j.id; }; const double t0 = now(); std::vector<int> t = tok.encode(j.text); const double t1 = now(); B4aStatus st{}; M->status(e, &st);
        // Each image marker becomes one entry per row. at: every token's three positions. base: the position the text has reached there.
        struct Shown { int from, n; const Picture* p; std::shared_ptr<std::vector<float>> rows; }; std::vector<Shown> shown; std::vector<int> at, base;
        if (!j.pictures.empty()) {
            int pad = tok.find("<|image_pad|>"); if (pad < 0) pad = tok.find("<\xEF\xBD\x9Chy_image\xE2\x96\x81pad:opensource\xEF\xBD\x9C>"); if (pad < 0) pad = tok.find("<|unused_200054|>"); if (pad < 0) pad = tok.find("<|patch|>"); /* Inkling and Muse-Glimmer, whose positions simply count on */ if (pad < 0) pad = tok.find("<|image|>"); /* LFM3 */ const int ear = o.sounds ? tok.find("<|audio|>") : -1; const bool centred = tok.find("<|role_end|>") >= 0;  // Ling: an image takes one position of the text, and its pieces lie around it
            int c0, c1, extra; uint64_t c2; o.eyes->about(o.vision, &c0, &c1, &extra, &c2); std::vector<int> all; int r = 0; size_t k = 0;
            for (int x : t) { if (k == j.pictures.size() || x != (j.pictures[k].h ? pad : ear)) { all.push_back(x); base.push_back(r); at.insert(at.end(), {r, r, r}); r++; continue; }
                const Picture& p = j.pictures[k++]; const int nx = p.h ? p.w / cell + extra : o.sounds->hear_rows(o.vision, p.w), ny = p.h ? p.h / cell : 1, n = nx * ny, up = centred ? (ny - 1) / 2 : 0, left = centred ? (nx - 1) / 2 : 0; uint64_t h = 0xcbf29ce484222325ull; for (unsigned char c : p.key) h = (h ^ c) * 0x100000001b3ull; shown.push_back({int(all.size()), n, &p, nullptr});
                for (int i = 0; i < n; i++) { uint64_t z = h + uint64_t(i) * 0x9e3779b97f4a7c15ull; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z ^= z >> 27; all.push_back(ROW | int(z & (ROW - 1))); base.push_back(r); at.insert(at.end(), {r, r + i / nx - up, r + i % nx - left}); } r += centred ? 1 : std::max(nx, ny); }
            if (k != j.pictures.size() || (!all.empty() && all.back() >= ROW)) { say("{\"ev\":\"end\",\"id\":%lld,\"reason\":\"images\"}", j.id); return; } base.push_back(r); t = std::move(all);
        }
        const int P = int(t.size());
        if (t.empty()) { say("{\"ev\":\"end\",\"id\":%lld,\"reason\":\"empty\"}", j.id); return; } if (P >= st.context) { say("{\"ev\":\"end\",\"id\":%lld,\"reason\":\"too_long\",\"prompt\":%d,\"context\":%d}", j.id, P, st.context); return; }
        if (many() && j.kind == "keep") { int best = here; for (int s = 0; s < int(places.size()); s++) if (usable(have_of(s), marks_of(s), t) > usable(have_of(best), marks_of(best), t)) best = s; place(best); }
        if (j.kind == "keep") return hand_over(j, t); if (many()) choose(t, j.cold);
        const int kept = rewind(t, j.cold); say("{\"ev\":\"start\",\"id\":%lld,\"prompt\":%d,\"cached\":%d,\"tokenize_ms\":%.1f}", j.id, P, kept, (t1 - t0) * 1e3);
        // Checkpoints belong where later prompts are likely to part from this one: where the first message after the system prompt starts,
        // and where the last message (the reply to come) starts, since the chat template rewrites the reply's thinking afterwards.
        std::vector<int> cuts; int turn = -1; for (const char* s : {"<|im_start|>", "<|start|>", "<role>", "<\xEF\xBD\x9Chy_start:opensource\xEF\xBD\x9C>"}) if (turn < 0) turn = tok.find(s); int nth = 0, last = -1, newest = -1; for (int i = 0; i < P; i++) if (t[i] == turn) { if (++nth == 2) cuts.push_back(i); newest = last; last = i; } if (newest > 0 && nth > 3) cuts.push_back(newest);  // before the newest message: it may be changed or asked again
        if (const int sys = tok.find(tok.find("<role>") >= 0 ? "SYSTEM" : "system"); turn >= 0 && sys >= 0) for (int i = 0; i + 1 < P; i++) if (t[i] == turn && t[i + 1] != sys) { if (std::find(cuts.begin(), cuts.end(), i) == cuts.end()) cuts.push_back(i); break; }  // the first message after the system ones: Qwen4's template adds a system message of its own
        std::sort(cuts.begin(), cuts.end()); cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end()); if (last > 0 && (cuts.empty() || last > cuts.back())) cuts.push_back(last);
        if (int user = tok.find("<|message_user|>"); turn < 0 && (user >= 0 || (user = tok.find("[INST]")) >= 0)) { const int first = int(std::find(t.begin(), t.end(), user) - t.begin()); if (first > 0 && first < P - 1) cuts.push_back(first); cuts.push_back(P - 1); }  // Inkling, Mistral: the reply starts after the prompt
        if (const int user = tok.find("<\xEF\xBD\x9CUser\xEF\xBD\x9C>"), reply = tok.find("<\xEF\xBD\x9C""Assistant\xEF\xBD\x9C>"); turn < 0 && cuts.empty() && user >= 0 && reply >= 0) {  // DeepSeek: the first question, and where the reply to come starts
            const int first = int(std::find(t.begin(), t.end(), user) - t.begin()); int end = -1; for (int i = 0; i < P - 1; i++) if (t[i] == reply) end = i; if (first > 0 && first < P - 1) cuts.push_back(first); if (end > first) cuts.push_back(end); }
        if (many()) places[size_t(mine)].reply = cuts.empty() ? 0 : cuts.back();
        double see_ms = 0; for (auto& s : shown) if (s.from + s.n > kept && !gone()) { const double a = now(); s.rows = look(*s.p); see_ms += (now() - a) * 1e3; say("{\"ev\":\"see\",\"id\":%lld,\"tokens\":%d,\"ms\":%.1f}", j.id, s.n, (now() - a) * 1e3); }
        std::vector<float> rows; std::vector<int> mixed;
        auto images = [&](int a, int n) {  // feeds tokens a .. a + n - 1 if there are image rows among them
            rows.clear(); mixed.assign(t.begin() + a, t.begin() + a + n); for (auto& s : shown) { const int f = std::max(a, s.from), l = std::min(a + n, s.from + s.n); if (f >= l) continue; const size_t w = s.rows->size() / s.n; const int first = int(rows.size() / w); rows.insert(rows.end(), s.rows->begin() + (f - s.from) * w, s.rows->begin() + (l - s.from) * w); for (int i = f; i < l; i++) mixed[i - a] = -1 - (first + i - f); }
            if (rows.empty()) return false; must(M->feed(e, mixed.data(), n, rows.data(), at.data() + size_t(a) * 3, base[a + n], err, sizeof err)); return true; };
        // A batch that was cut short leaves nothing to go on from: back to the last checkpoint.
        auto go_back = [&] { reading = false; if (marks.empty()) { M->reset(e); have.clear(); } else { must(M->rewind(e, marks.back().m.get(), err, sizeof err)); have.resize(size_t(marks.back().pos)); } };
        auto feed_all = [&](int n, bool whole) { if (!shown.empty() && images(int(have.size()), n)) {} else if (whole) must(M->read(e, t.data() + have.size(), n, err, sizeof err)); else { int nx; must(M->eval(e, t.data() + have.size(), n, &nx, nullptr, err, sizeof err)); } const size_t at = have.size(); have.insert(have.end(), t.begin() + at, t.begin() + at + n); };
        auto feed = [&](int n, bool whole) { struct Reading { std::atomic<bool>& r; ~Reading() { r = false; } } now_reading{reading}; reads = j.id; reading = true; try { feed_all(n, whole); } catch (std::exception& x) { if (!gone() || std::strcmp(x.what(), "cancelled")) throw; go_back(); } };
        const int big = o.batch; bool stop = gone();
        double marked = now(); auto read_to = [&](int end) { while (big && !stop && end - int(have.size()) >= 32) { const size_t from = have.size(); feed(std::min(big, (end - int(have.size())) / 32 * 32), true); if (gone()) { stop = true; break; } if (now() - marked > 15) { save_mark(); marked = now(); }  /* what a cancelled read may cost, at most */ breathe(); say("{\"ev\":\"read\",\"id\":%lld,\"pos\":%zu}", j.id, have.size()); if (many()) let_others(int(have.size() - std::min(from, have.size()))); else if (!guest) answer_asides(); stop = gone(); } };
        if (tell_ahead && !stop && P - 1 > int(have.size())) tell_ahead(e, t.data() + have.size(), P - 1 - int(have.size()));
        for (int c : cuts) if (c > int(have.size())) { read_to(c); if (!stop) save_mark(); } read_to(P - 1);
        while (!stop && int(have.size()) < P - 1) { feed(std::min(4, P - 1 - int(have.size())), false); stop = gone(); }
        // The prompt's last token is fed by the first step below, which also yields the first new one.
        const double t2 = now(); double t3 = t2; int made = 0; const char* why = "cancel"; Sampler<Job> s(j); std::vector<float> own; long long rounds = 0, right = 0; int next = t[P - 1]; const bool greedy = s.greedy(); bool go = !stop;
        if (many()) does(Does::Writes); Echo& echo = many() ? places[size_t(mine)].echo : this->echo; const int hints = echoes() ? std::min(hint_module(e, nullptr, 0), 15) : 0; if (hints > 0) { const int pays = hint_module(e, nullptr, -1); echo.bar = pays > 0 ? pays / 100.0 : 1.6; echo.begin(hints, o.guide ? 1 : std::min(drafts(), 15)); }
        // A reply that goes in circles is stopped. If that happens while the model thinks, its thinking is closed first, once, so that it can still answer.
        static const int raise_after = [] { const char* s = std::getenv("B4A_RAISE_AFTER"); return s ? std::clamp(std::atoi(s), 50, int(Circles::THINKING)) : int(Circles::RAISE); }();
        Circles turns; int open = -1, close = -1, closed = 0; bool thinking = false; for (auto& [a, b] : {std::pair{"<think>", "</think>"}, {"<think:opensource>", "</think:opensource>"}, {"[THINK]", "[/THINK]"}}) if (open < 0 || close < 0) { open = tok.find(a); close = tok.find(b); }
        const int eom = tok.find("<|eom|>"), says = eom < 0 ? -1 : tok.find("<|message|>"); int before = t[P - 1];  // Muse-Glimmer: a message to itself is thinking
        if (open >= 0 && close >= 0) for (int i = P; i-- > 0;) if (t[i] == open || t[i] == close) { thinking = t[i] == open; break; }
        while (go) {
            if (!many() && !guest && answer_asides()) { if (hints > 0) echo.begin(hints, o.guide ? 1 : std::min(drafts(), 15)); if (gone()) { why = "cancel"; break; } }
            apply(); int got[16], n = 0, k = 0, own_n = 0; const int size = std::min(drafts(), 15);
            if (int(have.size()) + 1 > st.context) { why = "length"; break; }
            const bool alone = !many() || (count(Does::Writes) == 1 && !count(Does::Reads) && !comers);  // with company, a pass is better filled with the others' tokens than with guesses
            if (hints > 0 && !alone) echo.took(0);
            if (hints > 0 && alone) { int g[16], h = echo.guess(have, next, hints, g); for (int i = 0; i < h; i++) if (g[i] >= ROW) h = i;  /* what followed these words last time was a picture */ if (h > 0) echo.took(own_n = hint_module(e, g, h)); else echo.took(0); if (!own_n && o.guide && !many() && rounds > 0) { h = o.guide->guess(have, next, std::min<int>(hints, st.context - int(have.size()) - 2), g); for (int i = 0; i < h; i++) if (g[i] >= ROW) h = i; if (h > 0) own_n = hint_module(e, g, h); } }
            if (!alone) { got[0] = together(next, !greedy, [&](float* l, int likeliest) { if (greedy) return likeliest; const int x = s.pick(l, vocab, own); s.seen[x]++; return x; }); n = 1; }
            else if (greedy) { if (size > 0 || own_n) { must(M->draft(e, next, size, got, &n, err, sizeof err)); } else { must(M->eval(e, &next, 1, got, nullptr, err, sizeof err)); n = 1; } have.push_back(next); for (int i = 0; i + 1 < n; i++) have.push_back(got[i]); k = n - 1; }
            else {
                int g[16]; const float* l = nullptr; must(M->propose(e, next, size, g, &k, &l, err, sizeof err)); for (n = 0; n <= k; n++) { const int x = got[n] = s.pick(l + size_t(n) * vocab, vocab, own); s.seen[x]++; if (n == k || x != g[n + 1] || tok.is_end(x)) { n++; break; } }
                must(M->accept(e, n, err, sizeof err)); have.push_back(next); for (int i = 0; i + 1 < n; i++) have.push_back(got[i]); k = n - 1; }
            if (hints > 0) echo.learn(n); rounds++; right += k; if (!made) t3 = now(); if (alone) { breathe(); if (many()) { let_in(); place(mine); } } std::string out; int sent = 0;
            for (int i = 0; i < n && go; i++) { if (tok.is_end(got[i])) { why = "stop"; go = false; break; } out += tok.decode_marked(got[i]); sent++; if (++made >= j.max) { why = "length"; go = false; } }
            if (sent) say("{\"ev\":\"text\",\"id\":%lld,\"n\":%d,\"hex\":\"%s\"}", j.id, sent, hex(out).c_str()); next = got[n - 1]; if (go && gone()) { why = "cancel"; go = false; }
            if (o.circles || !go) continue; for (int i = 0; i < n; i++) { if (got[i] == open || got[i] == close) { thinking = got[i] == open; turns.clear(); } if (eom >= 0) { if (got[i] == says) { const std::string to = tok.decode(before); thinking = to.size() >= 4 && to.compare(to.size() - 4, 4, "self") == 0; turns.clear(); } before = got[i]; } turns.add(got[i]); }
            if (j.raise && turns.stuck(thinking ? raise_after : Circles::REPLY)) { why = "loops"; break; }
            if (!turns.stuck(thinking ? Circles::THINKING : Circles::REPLY)) continue;
            std::vector<int> last; if (thinking && !closed) { last = tok.encode("\n\nI am going in circles, so I stop thinking here and go on with what I have.\n"); if (eom >= 0) { for (int x : tok.encode("<|eom|><|start|>assistant")) last.push_back(x); } else { last.push_back(close); for (int x : tok.encode("\n\n")) last.push_back(x); } }
            if (last.empty() || int(have.size() + last.size()) + 1 > st.context || made + int(last.size()) >= j.max) { why = "circles"; break; }
            closed++; std::vector<int> in{next}; in.insert(in.end(), last.begin(), last.end() - 1); for (size_t i = 0; i < in.size(); i += 4) { int x; const int k = int(std::min<size_t>(4, in.size() - i)); must(M->eval(e, in.data() + i, k, &x, nullptr, err, sizeof err)); have.insert(have.end(), in.begin() + i, in.begin() + i + k); }
            std::string told; for (int x : last) { told += tok.decode_marked(x); s.seen[x]++; } made += int(last.size()); next = last.back(); thinking = false; turns.clear();
            say("{\"ev\":\"text\",\"id\":%lld,\"n\":%d,\"hex\":\"%s\"}", j.id, int(last.size()), hex(told).c_str()); fprintf(stderr, "a reply went in circles while thinking: closed its thinking after %d tokens\n", made);
        }
        if (!std::strcmp(why, "loops")) fprintf(stderr, "a reply went in circles: handed back after %d tokens, to go on with more loops\n", made);
        if (!std::strcmp(why, "circles")) fprintf(stderr, "a reply went in circles: ended it after %d tokens\n", made);
        // Drafted tokens past the end of the reply can be in the context too. rewind() compares tokens, so that is harmless.
        const double t4 = now(); say("{\"ev\":\"end\",\"id\":%lld,\"reason\":\"%s\",\"prompt\":%d,\"cached\":%d,\"made\":%d,\"read_ms\":%.1f,\"first_ms\":%.1f,\"write_ms\":%.1f,\"rounds\":%lld,\"drafted\":%lld,\"see_ms\":%.1f}", j.id, why, P, kept, made, (t2 - t1) * 1e3 - see_ms, (t3 - t0) * 1e3, (t4 - t3) * 1e3, rounds, right, see_ms); status();
    }

    void learn(bool last) { try { o.learned.step(now(), last, [&](const std::string& p) { return !M->save_profile(e, p.c_str()); }); } catch (std::exception& x) { fprintf(stderr, "%s; the use of the experts is not kept\n", x.what()); o.learned.off(); } }

public:
    Server(const B4aModule* m, B4aEngine* en, const Tokenizer& t, int v, ServeOptions op) : M(m), e(en), tok(t), vocab(v), o(op) { files.open(o.keep_dir, o.key, o.keep_gib, o.keep_chats); if (o.seats > 1) { places.resize(size_t(o.seats)); most_rows = std::min(o.seats, crew_module(e, nullptr, nullptr, 0, nullptr, nullptr, nullptr, 0)); } if (o.vision) { int row, extra; uint64_t vram; o.eyes->about(o.vision, &row, &cell, &extra, &vram); } }
    int run(const Gguf& g, const char* name) {
        _setmode(_fileno(stdin), _O_BINARY); auto f = [&](const char* k, double d) { auto it = g.floats.find(k); return it == g.floats.end() ? d : double(it->second); }; auto title = g.strs.find("general.name"); auto k = g.ints.find("general.sampling.top_k"); const bool mistral = tok.find("[MODEL_SETTINGS]") >= 0;  // its card asks for temperature 1 and min_p 0.005, and nothing else; the file does not say so
        const auto b = g.ints.find("tokenizer.ggml.bos_token_id"); const int bos = b == g.ints.end() ? -1 : int(b->second); say("{\"ev\":\"ready\",\"module\":\"%s\",\"name\":\"%s\",\"trained_context\":%lld,\"draft\":%d,\"batch\":%d,\"image_tokens\":%d,\"cell\":%d,\"temperature\":%g,\"top_p\":%g,\"top_k\":%d,\"min_p\":%g,\"can\":%d,\"bos\":\"%s\",\"tts\":\"%s\",\"template\":\"%s\"}", name, hex(title == g.strs.end() ? name : title->second).c_str(), (long long)g.arch_int("context_length", 0), o.draft, o.batch, o.image_tokens, cell, f("general.sampling.temp", 1.0), f("general.sampling.top_p", mistral ? 1.0 : 0.95), k == g.ints.end() ? (mistral ? 0 : 20) : int(k->second), f("general.sampling.min_p", mistral ? 0.005 : 0.0), o.sounds ? o.sounds->can(o.vision) : o.vision ? 1 : 0, hex(bos >= 0 ? tok.written(bos) : "").c_str(), hex(g.strs.count("tokenizer.chat_template.tts") ? g.strs.at("tokenizer.chat_template.tts") : "").c_str(), hex(tok.chat_template).c_str()); resume(); status();
        self = this; if (cancel_module) cancel_module(cancelled); std::thread ear([&] { listen(); });
        if (many()) { std::vector<std::thread> t; for (size_t i = 0; i < places.size(); i++) t.emplace_back([&] { work(); }); for (auto& x : t) x.join(); }
        else for (;;) { Job j; { std::unique_lock<std::mutex> l(mu); cv.wait(l, [&] { return closed || !jobs.empty(); }); if (closed) break; j = std::move(jobs.front()); jobs.pop_front(); if (j.kind == "aside") aside = j.id; }
            try { if (j.kind == "tok") say("{\"ev\":\"count\",\"id\":%lld,\"n\":%zu}", j.id, tok.encode(j.text).size()); else if (j.kind == "aside") { answer_aside(j); aside = -1; } else { current = j.id; j.kind == "speak" ? speak(j) : generate(j); current = -1; if (j.kind != "keep") learn(false); } }
            catch (std::exception& x) { say("{\"ev\":\"fatal\",\"id\":%lld,\"hex\":\"%s\"}", j.id, hex(x.what()).c_str()); fprintf(stderr, "ERROR: %s\n", x.what()); fflush(nullptr); std::_Exit(4); } }  // after a GPU error nothing in the engine can be trusted
        ear.join(); learn(true); try { keep_all(); } catch (std::exception& x) { fprintf(stderr, "could not save the conversations: %s\n", x.what()); } return copied ? 0 : 5;
    }
};
} // namespace b4a
