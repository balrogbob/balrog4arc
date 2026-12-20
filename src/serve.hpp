// The engine as a background process for serve/server.py. Reads commands on stdin, writes one JSON object per line to stdout.
//   gen ID MAX TEMP TOP_K TOP_P MIN_P PRESENCE FREQUENCY SEED COLD BYTES\n<prompt>     stop ID\n     tok ID BYTES\n<text>     quit\n
// Text goes out as hex, since a token can end in the middle of a UTF-8 character.
#pragma once
#include "module_api.h"
#include "tokenizer.hpp"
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
#include <thread>

namespace b4a {
struct ServeOptions { int draft = 1, batch = 1024, marks = 16; double park_gib = 8; };

class Server {
    struct Job { std::string kind; long long id = 0; int max = 0, top_k = 20; double temp = 0, top_p = 1, min_p = 0, presence = 0, frequency = 0; unsigned long long seed = 0; bool cold = false; std::string text; };
    struct Mark { int pos; std::shared_ptr<B4aMark> m; };
    struct Parked { std::vector<int> have; std::vector<Mark> marks; std::shared_ptr<B4aMark> all; uint64_t bytes = 0; };
    const B4aModule* M; B4aEngine* e; const Tokenizer& tok; const int vocab; const ServeOptions o; char err[1024] = "";
    std::vector<int> have;          // the tokens in the context
    std::vector<Mark> marks;        // checkpoints along them, in order
    std::vector<Parked> parked;     // other conversations, put aside in system RAM, oldest first
    std::mutex mu; std::condition_variable cv; std::deque<Job> jobs; bool closed = false; std::atomic<long long> stopped{-1}, current{-1};

    static double now() { using c = std::chrono::steady_clock; return std::chrono::duration<double>(c::now().time_since_epoch()).count(); }
    static void say(const char* f, ...) { va_list a; va_start(a, f); vprintf(f, a); va_end(a); fputc('\n', stdout); fflush(stdout); }
    static std::string hex(const std::string& s) { static const char* d = "0123456789abcdef"; std::string r; for (unsigned char c : s) { r += d[c >> 4]; r += d[c & 15]; } return r; }
    void must(int r) { if (r) throw std::runtime_error(err); }
    void status() { B4aStatus s{}; M->status(e, &s); say("{\"ev\":\"status\",\"pos\":%d,\"context\":%d,\"resident\":%d,\"experts\":%d,\"experts_in_ram\":%d,\"lodging\":%d,\"vram_gib\":%.3f,\"runtime_gib\":%.3f,\"dense_gib\":%.3f,\"experts_gib\":%.3f,\"free_gib\":%.3f,\"marks\":%zu,\"marks_mib\":%zu,\"parked\":%zu,\"parked_gib\":%.2f}", s.pos, s.context, s.resident, s.experts, s.experts_in_ram, s.lodging, s.vram_gib, s.runtime_gib, s.dense_gib, s.experts_gib, s.free_gib, marks.size(), marks.size() * s.mark_mib, parked.size(), double(std::accumulate(parked.begin(), parked.end(), uint64_t(0), [](uint64_t a, auto& p) { return a + p.bytes; })) / 1073741824.0); }

    void listen() {
        auto line = [&](std::string& s) { s.clear(); int c; while ((c = getchar()) != EOF && c != '\n') s += char(c); return c != EOF || !s.empty(); };
        for (std::string s; line(s);) {
            std::vector<std::string> w; for (size_t i = 0; i < s.size();) { size_t k = std::min(s.find(' ', i), s.size()); if (k > i) w.push_back(s.substr(i, k - i)); i = k + 1; } if (w.empty()) continue;
            if (w[0] == "quit") break; if (w[0] == "stop" && w.size() == 2) { stopped = std::atoll(w[1].c_str()); continue; }
            Job j; j.kind = w[0]; size_t bytes = 0;
            if (w[0] == "gen" && w.size() == 12) { j.id = std::atoll(w[1].c_str()); j.max = std::atoi(w[2].c_str()); j.temp = std::atof(w[3].c_str()); j.top_k = std::atoi(w[4].c_str()); j.top_p = std::atof(w[5].c_str()); j.min_p = std::atof(w[6].c_str()); j.presence = std::atof(w[7].c_str()); j.frequency = std::atof(w[8].c_str()); j.seed = std::strtoull(w[9].c_str(), nullptr, 10); j.cold = w[10] == "1"; bytes = std::strtoull(w[11].c_str(), nullptr, 10); }
            else if (w[0] == "tok" && w.size() == 3) { j.id = std::atoll(w[1].c_str()); bytes = std::strtoull(w[2].c_str(), nullptr, 10); } else { fprintf(stderr, "bad command\n"); break; }
            j.text.resize(bytes); if (bytes && fread(j.text.data(), 1, bytes, stdin) != bytes) break;
            { std::lock_guard<std::mutex> g(mu); jobs.push_back(std::move(j)); } cv.notify_one();
        }
        if (current >= 0) stopped = current.load(); { std::lock_guard<std::mutex> g(mu); closed = true; } cv.notify_one();
    }

    // Picks a token from the scores after the context so far.
    struct Sampler {
        const Job& j; std::mt19937_64 rng; std::unordered_map<int, int> seen; std::vector<int> id; std::vector<double> p;
        explicit Sampler(const Job& job) : j(job), rng(job.seed) {}
        bool greedy() const { return j.temp <= 0 && j.presence == 0 && j.frequency == 0; }
        int pick(const float* l, int n, std::vector<float>& own) {
            if (j.presence != 0 || j.frequency != 0) { own.assign(l, l + n); for (auto& [t, c] : seen) own[t] -= float(j.presence + j.frequency * c); l = own.data(); }
            if (j.temp <= 0) return int(std::max_element(l, l + n) - l);
            const float best = *std::max_element(l, l + n), low = best - float(25 * j.temp); id.clear(); for (int i = 0; i < n; i++) if (l[i] >= low) id.push_back(i);  // below that a token has less than 1e-10 of the best one's chance
            const int k = std::min(int(id.size()), j.top_k > 0 ? j.top_k : INT32_MAX); std::partial_sort(id.begin(), id.begin() + k, id.end(), [&](int a, int b) { return l[a] != l[b] ? l[a] > l[b] : a < b; });
            p.resize(k); double s = 0; for (int i = 0; i < k; i++) s += p[i] = std::exp(double(l[id[i]] - l[id[0]]) / j.temp); double c = 0; int m = 0; while (m < k && (m == 0 || (c < j.top_p * s && p[m] >= j.min_p * p[0]))) c += p[m++];
            double r = std::uniform_real_distribution<double>(0, c)(rng); for (int i = 0; i < m; i++) if ((r -= p[i]) <= 0) return id[i]; return id[0];
        }
    };

    void save_mark() {
        const int at = int(have.size()); if (o.marks < 1 || at < 64 || (!marks.empty() && at - marks.back().pos < 64)) return; std::shared_ptr<B4aMark> m(M->mark(e, 0, err, sizeof err), M->unmark); if (!m) throw std::runtime_error(err); marks.push_back({at, std::move(m)});
        if (int(marks.size()) > o.marks) { size_t best = 1; int gap = INT32_MAX; for (size_t i = 1; i + 1 < marks.size(); i++) if (marks[i + 1].pos - marks[i - 1].pos < gap) { gap = marks[i + 1].pos - marks[i - 1].pos; best = i; } marks.erase(marks.begin() + (marks.size() > 2 ? best : 0)); }
    }
    // How much of t a conversation already holds: all of it, when t continues it, or up to its last checkpoint before they part.
    static int usable(const std::vector<int>& h, const std::vector<Mark>& k, const std::vector<int>& t) {
        size_t same = 0; while (same < h.size() && same < t.size() && h[same] == t[same]) same++; if (same == h.size() && same < t.size()) return int(same);
        for (size_t i = k.size(); i--;) if (k[i].pos <= int(same) && k[i].pos < int(t.size())) return k[i].pos; return 0;
    }
    // Copies the conversation to system RAM, so that another can have the context and this one can come back without being read again.
    void park() {
        const uint64_t need = M->bytes(e), most = uint64_t(o.park_gib * 1073741824.0); if (need > most) return; uint64_t used = 0; for (auto& p : parked) used += p.bytes; while (!parked.empty() && used + need > most) { used -= parked.front().bytes; parked.erase(parked.begin()); }
        MEMORYSTATUSEX ms{}; ms.dwLength = sizeof ms; if (!GlobalMemoryStatusEx(&ms) || ms.ullAvailPhys < need + (4ull << 30)) { parked.clear(); return; }
        std::shared_ptr<B4aMark> m(M->mark(e, 1, err, sizeof err), M->unmark); if (!m) throw std::runtime_error(err); parked.push_back({have, marks, std::move(m), need});
    }
    // Makes the context a prefix of t, keeping as much of it as it can. At least one token of t is left to feed.
    int rewind(const std::vector<int>& t, bool cold) {
        int best = cold ? 0 : usable(have, marks, t), from = -1; if (!cold) for (size_t i = 0; i < parked.size(); i++) if (const int u = usable(parked[i].have, parked[i].marks, t); u > best + 256) { best = u; from = int(i); }
        if (from < 0 && best && best == int(have.size())) return best;
        Parked p; if (from >= 0) { p = std::move(parked[from]); parked.erase(parked.begin() + from); }  // out of the list first, so that park() cannot drop it
        if (int(have.size()) - (from >= 0 ? 0 : best) >= 4096) park();
        if (from >= 0) { must(M->rewind(e, p.all.get(), err, sizeof err)); have = std::move(p.have); marks = std::move(p.marks); if (best == int(have.size())) return best; }
        while (!marks.empty() && marks.back().pos > best) marks.pop_back();
        if (!best) { M->reset(e); have.clear(); marks.clear(); return 0; }
        must(M->rewind(e, marks.back().m.get(), err, sizeof err)); have.resize(best); return best;
    }

    void generate(const Job& j) {
        auto gone = [&] { return stopped == j.id; }; const double t0 = now(); std::vector<int> t = tok.encode(j.text); const double t1 = now(); B4aStatus st{}; M->status(e, &st); const int P = int(t.size());
        if (t.empty()) { say("{\"ev\":\"end\",\"id\":%lld,\"reason\":\"empty\"}", j.id); return; } if (P >= st.context) { say("{\"ev\":\"end\",\"id\":%lld,\"reason\":\"too_long\",\"prompt\":%d,\"context\":%d}", j.id, P, st.context); return; }
        const int kept = rewind(t, j.cold); say("{\"ev\":\"start\",\"id\":%lld,\"prompt\":%d,\"cached\":%d,\"tokenize_ms\":%.1f}", j.id, P, kept, (t1 - t0) * 1e3);
        // Checkpoints belong where later prompts are likely to part from this one: where the first message after the system prompt starts,
        // and where the last message (the reply to come) starts, since the chat template rewrites the reply's thinking afterwards.
        std::vector<int> cuts; const int turn = tok.find("<|im_start|>"); int nth = 0, last = -1; for (int i = 0; i < P; i++) if (t[i] == turn) { if (++nth == 2) cuts.push_back(i); last = i; } if (last > 0 && (cuts.empty() || last > cuts.back())) cuts.push_back(last);
        auto feed = [&](int n, bool whole) { if (whole) must(M->read(e, t.data() + have.size(), n, err, sizeof err)); else { int nx; must(M->eval(e, t.data() + have.size(), n, &nx, nullptr, err, sizeof err)); } const size_t at = have.size(); have.insert(have.end(), t.begin() + at, t.begin() + at + n); };
        const int big = o.batch; bool stop = gone();
        auto read_to = [&](int end) { while (big && !stop && end - int(have.size()) >= 32) { feed(std::min(big, (end - int(have.size())) / 32 * 32), true); say("{\"ev\":\"read\",\"id\":%lld,\"pos\":%zu}", j.id, have.size()); stop = gone(); } };
        for (int c : cuts) if (c > int(have.size())) { read_to(c); if (!stop) save_mark(); } read_to(P - 1);
        while (!stop && int(have.size()) < P - 1) { feed(std::min(4, P - 1 - int(have.size())), false); stop = gone(); }
        // The prompt's last token is fed by the first step below, which also yields the first new one.
        const double t2 = now(); double t3 = t2; int made = 0; const char* why = "cancel"; Sampler s(j); std::vector<float> own; long long rounds = 0, right = 0; int next = t[P - 1]; const bool greedy = s.greedy(); bool go = !stop;
        while (go) {
            int got[8], n = 0, k = 0; const int size = std::min(o.draft, 7);
            if (int(have.size()) + 1 > st.context) { why = "length"; break; }
            if (greedy) { if (size > 0) { must(M->draft(e, next, size, got, &n, err, sizeof err)); } else { must(M->eval(e, &next, 1, got, nullptr, err, sizeof err)); n = 1; } have.push_back(next); for (int i = 0; i + 1 < n; i++) have.push_back(got[i]); k = n - 1; }
            else {
                int g[8]; const float* l = nullptr; must(M->propose(e, next, size, g, &k, &l, err, sizeof err)); for (n = 0; n <= k; n++) { const int x = got[n] = s.pick(l + size_t(n) * vocab, vocab, own); s.seen[x]++; if (n == k || x != g[n + 1] || tok.is_end(x)) { n++; break; } }
                must(M->accept(e, n, err, sizeof err)); have.push_back(next); for (int i = 0; i + 1 < n; i++) have.push_back(got[i]); k = n - 1; }
            rounds++; right += k; if (!made) t3 = now(); std::string out; int sent = 0;
            for (int i = 0; i < n && go; i++) { if (tok.is_end(got[i])) { why = "stop"; go = false; break; } out += tok.decode(got[i]); sent++; if (++made >= j.max) { why = "length"; go = false; } }
            if (sent) say("{\"ev\":\"text\",\"id\":%lld,\"n\":%d,\"hex\":\"%s\"}", j.id, sent, hex(out).c_str()); next = got[n - 1]; if (go && gone()) { why = "cancel"; go = false; }
        }
        // Drafted tokens past the end of the reply can be in the context too. rewind() compares tokens, so that is harmless.
        const double t4 = now(); say("{\"ev\":\"end\",\"id\":%lld,\"reason\":\"%s\",\"prompt\":%d,\"cached\":%d,\"made\":%d,\"read_ms\":%.1f,\"first_ms\":%.1f,\"write_ms\":%.1f,\"rounds\":%lld,\"drafted\":%lld}", j.id, why, P, kept, made, (t2 - t1) * 1e3, (t3 - t0) * 1e3, (t4 - t3) * 1e3, rounds, right); status();
    }

public:
    Server(const B4aModule* m, B4aEngine* en, const Tokenizer& t, int v, ServeOptions op) : M(m), e(en), tok(t), vocab(v), o(op) {}
    int run(const Gguf& g, const char* name) {
        _setmode(_fileno(stdin), _O_BINARY); auto f = [&](const char* k, double d) { auto it = g.floats.find(k); return it == g.floats.end() ? d : double(it->second); }; auto title = g.strs.find("general.name"); auto k = g.ints.find("general.sampling.top_k");
        say("{\"ev\":\"ready\",\"module\":\"%s\",\"name\":\"%s\",\"trained_context\":%lld,\"draft\":%d,\"batch\":%d,\"temperature\":%g,\"top_p\":%g,\"top_k\":%d,\"template\":\"%s\"}", name, hex(title == g.strs.end() ? name : title->second).c_str(), (long long)g.arch_int("context_length", 0), o.draft, o.batch, f("general.sampling.temp", 1.0), f("general.sampling.top_p", 0.95), k == g.ints.end() ? 20 : int(k->second), hex(tok.chat_template).c_str()); status();
        std::thread ear([&] { listen(); });
        for (;;) { Job j; { std::unique_lock<std::mutex> l(mu); cv.wait(l, [&] { return closed || !jobs.empty(); }); if (closed) break; j = std::move(jobs.front()); jobs.pop_front(); }
            try { if (j.kind == "tok") say("{\"ev\":\"count\",\"id\":%lld,\"n\":%zu}", j.id, tok.encode(j.text).size()); else { current = j.id; generate(j); current = -1; } }
            catch (std::exception& x) { say("{\"ev\":\"fatal\",\"id\":%lld,\"hex\":\"%s\"}", j.id, hex(x.what()).c_str()); fprintf(stderr, "ERROR: %s\n", x.what()); fflush(nullptr); std::_Exit(4); } }  // after a GPU error nothing in the engine can be trusted
        ear.join(); return 0;
    }
};
} // namespace b4a
