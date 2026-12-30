// Where the experts of a .strata model live (Hy4 Flash, Ling): too many for VRAM, and for RAM as well. The most used ones, by the file's own ranking or a
// measured profile, stay in VRAM. The rest of the VRAM has places for guests: an expert that is needed comes in, and the one of its size used longest
// ago gives way. The next most used wait in RAM that the card can read; how much of that is safe, see most_shared(). After them, ordinary RAM is filled as far as
// it may be. The others are read from the file each time; Windows keeps those read lately in whatever RAM is free. An expert that waits in RAM either comes to
// the card or is computed on the CPU where it lies; both go on at the same time and are given as much as lets them end together.
#pragma once
#include "cancel.hpp"
#include "kernels_expert.hpp"
#include "loader.hpp"
#include <condition_variable>
#include <functional>
namespace b4a {
class ExpertStore {
public:
    struct Kind { int gu = 0, dn = 0; uint32_t bytes = 0, down = 0; };  // formats of the two matrices (3 to 8, as in S3_K), size, and where the second one starts
    struct Shape { int gu_rows, gu_cols, dn_rows, dn_cols, scales; };    // scales: bytes before the first matrix
    struct Come { int e; uint8_t* at; };                                // an expert of the layer at hand, ready in VRAM
    std::vector<Kind> kinds; int layers = 0, per = 0, hot = 0, pinned_n = 0; std::vector<uint32_t> uses; uint64_t asked = 0, found = 0, from_ram = 0, from_file = 0; double file_s = 0; uint64_t on_cpu = 0; double cpu_rate = 15e9;  // cpu_rate: bytes of experts a second, measured
    static constexpr double CARD_RATE = 9e9; static double load(size_t bytes, int uses) { return double(bytes) * (1 + 0.45 * (uses - 1)); }  // more tokens for one expert cost less than more experts
    std::function<void(bool)> waiting_for_drive;  // told when the file is read during a pass, and when that is over
    // For speed tests on a computer with too little RAM (B4A_PRETEND_RAM=1): experts that would be read from the file use the bytes of others that are in RAM. The text is nonsense then.
    bool pretend = [] { const char* s = std::getenv("B4A_PRETEND_RAM"); return s && *s == '1'; }();
    static constexpr int LOT = 16;  // experts that come together
private:
    enum : uint8_t { AWAY, COMING, HERE };
    struct One { uint8_t kind = 0; uint64_t at = 0; uint8_t *vram = nullptr, *home = nullptr; int guest = -1; uint64_t last = 0; bool shared = false; }; std::vector<One> all; std::vector<int> order; std::vector<std::atomic<uint8_t>> state;
    struct Guest { int id = -1; uint64_t used = 0; uint8_t* at = nullptr; }; std::vector<std::vector<Guest>> guests; std::vector<std::vector<Slot>> guest_slots; std::vector<std::pair<int, Slot>> hot_slots; Slot raw_slot{}, list_slot{};
    sycl::queue& q; const Gguf& file; VramArenas& vram; Shape shape; size_t biggest = 0; uint8_t *raw = nullptr, *port = nullptr; uint8_t **src = nullptr, **dst = nullptr, **lists = nullptr; std::vector<void*> pinned; std::vector<std::unique_ptr<uint8_t[]>> plain; uint64_t clock_ = 0, vram_bytes = 0, home_bytes = 0, shared_bytes = 0; sycl::event sent[4]; int turn = 0;
    std::thread loader; std::mutex gate; std::condition_variable news; std::atomic<bool> stop{false}; std::atomic<double> needed{0}; std::atomic<int> loaded{0}; std::string trouble; std::vector<int> to_load;
    static double secs() { return Model::secs(); }
    static uint64_t free_commit() {
#ifdef _WIN32
        MEMORYSTATUSEX m{}; m.dwLength = sizeof m; GlobalMemoryStatusEx(&m); return m.ullAvailPageFile;
#else
        return ~uint64_t(0) / 2;
#endif
    }
    template <class T> T* pin(size_t n) { auto* p = sycl::aligned_alloc_host<T>(4096, n, q); if (!p) throw BudgetError("could not pin " + fmt_gib(n * sizeof(T)) + " of system RAM"); pinned.push_back(p); return p; }
    const Kind& kind(int id) const { return kinds[all[id].kind]; }
    size_t size(int id) const { return (kind(id).bytes + 63) & ~size_t(63); }
    // Reads what will stay in VRAM or RAM without leaving a second copy in Windows' file cache, which then has room for the experts that are only in the file.
#ifdef _WIN32
    HANDLE direct = INVALID_HANDLE_VALUE;
#endif
    void read_once(uint64_t at, uint8_t* to, uint64_t n) const {
#ifdef _WIN32
        constexpr uint64_t A = 4096, P = 8 * MiB; if (direct != INVALID_HANDLE_VALUE) { struct Buf { uint8_t* p = static_cast<uint8_t*>(VirtualAlloc(nullptr, P + 2 * A, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)); ~Buf() { if (p) VirtualFree(p, 0, MEM_RELEASE); } }; thread_local Buf b; if (b.p) { while (n) {
            const uint64_t from = at / A * A, skip = at - from, k = std::min(n, P), want = (skip + k + A - 1) / A * A; OVERLAPPED o{}; o.Offset = DWORD(from); o.OffsetHigh = DWORD(from >> 32); DWORD got = 0; if (!ReadFile(direct, b.p, DWORD(want), &got, &o) || got < skip + k) break; std::memcpy(to, b.p + skip, k); at += k; to += k; n -= k; } if (!n) return; } }
#endif
        file.read(at, to, n);
    }
    // Reads the experts list[a .. b) into their homes, those that nobody has claimed yet. What lies side by side in the file and in RAM is read in one go.
    void load_some(const int* list, int n) {
        std::vector<int> mine; { std::lock_guard g(gate); for (int i = 0; i < n; i++) { uint8_t want = AWAY; if (state[list[i]].compare_exchange_strong(want, COMING)) mine.push_back(list[i]); } }
        try { for (size_t a = 0; a < mine.size();) { size_t b = a + 1; while (b < mine.size() && all[mine[b]].at - all[mine[a]].at == uint64_t(all[mine[b]].home - all[mine[a]].home) && all[mine[b]].home > all[mine[a]].home) b++; const One &x = all[mine[a]], &y = all[mine[b - 1]]; read_once(x.at, x.home, y.at - x.at + kind(mine[b - 1]).bytes); a = b; } }
        catch (std::exception& x) { std::lock_guard g(gate); trouble = x.what(); news.notify_all(); throw; }
        { std::lock_guard g(gate); for (int id : mine) { state[id] = HERE; loaded++; } } news.notify_all();
    }
    std::vector<std::vector<uint8_t>> samples; const uint8_t* sample(int k) { if (samples.empty()) { samples.resize(kinds.size()); for (size_t i = all.size(); i--;) if (auto& s = samples[all[i].kind]; s.empty()) { s.resize(kinds[all[i].kind].bytes); file.read(all[i].at, s.data(), s.size()); } } return samples[k].data(); }
    void at_home(int id) { if (state[id] == HERE) return; needed = secs(); load_some(&id, 1); needed = secs(); std::unique_lock l(gate); news.wait(l, [&] { return state[id] == HERE || !trouble.empty(); }); if (state[id] != HERE) throw std::runtime_error(trouble); }
    // Those in ordinary RAM are copied from there by the driver, without a stop in pinned RAM (see loader.hpp). B4A_DIRECT=0: with one.
    bool straight = [] { const char* s = std::getenv("B4A_DIRECT"); return !s || *s != '0'; }(); bool is_plain(int id, const uint8_t* from) const { return straight && !all[id].shared && all[id].home && from == all[id].home; }
    // Sends n experts to places in VRAM. from[]: where their bytes are, in pinned RAM or at home in ordinary RAM.
    void take_in(const int* ids, uint8_t* const* from, uint8_t* const* to, int n) {
        const int s = turn++ % 4; sent[s].wait(); uint8_t** l = lists + s * 6 * LOT; std::vector<int> by(n); std::iota(by.begin(), by.end(), 0); std::stable_sort(by.begin(), by.end(), [&](int a, int b) { return all[ids[a]].kind != all[ids[b]].kind ? all[ids[a]].kind < all[ids[b]].kind : is_plain(ids[a], from[a]) < is_plain(ids[b], from[b]); });
        for (int i = 0; i < n; i++) { l[i] = from[by[i]]; l[2 * LOT + i] = raw + i * biggest; l[4 * LOT + i] = to[by[i]]; } uint8_t **a = src + s * 6 * LOT, **b = a + 2 * LOT, **c = a + 4 * LOT; q.memcpy(a, l, 6 * LOT * sizeof(void*));
        for (int i = 0; i < n;) { int k = i + 1; while (k < n && all[ids[by[k]]].kind == all[ids[by[i]]].kind) k++; const Kind& d = kind(ids[by[i]]); int m = i; while (m < k && !is_plain(ids[by[m]], from[by[m]])) m++; if (m > i) sent[s] = experts_in(q, m - i, a + i, b + i, size(ids[by[i]])); for (; m < k; m++) sent[s] = q.memcpy(raw + m * biggest, from[by[m]], d.bytes);
            const int scales = shape.scales; q.parallel_for(sycl::range<1>(size_t(k - i) * (scales / 4)), [=](sycl::id<1> x) { const size_t e = x / (scales / 4), w = x % (scales / 4); reinterpret_cast<uint32_t*>(c[i + e])[w] = reinterpret_cast<const uint32_t*>(b[i + e])[w]; });
            with_mfmt(1000 + d.gu, [&]<MFmt F> { if constexpr (m_strata<F>()) expert_pack<F>(q, k - i, b + i, c + i, scales, shape.gu_rows, shape.gu_cols); }); with_mfmt(1000 + d.dn, [&]<MFmt F> { if constexpr (m_strata<F>()) expert_pack<F>(q, k - i, b + i, c + i, d.down, shape.dn_rows, shape.dn_cols); }); i = k; }
    }
public:
    ExpertStore(sycl::queue& q_, const Gguf& f, VramArenas& v, Shape s) : q(q_), file(f), vram(v), shape(s) {
        const Json &a = f.strata.at("n_moe_layers"), &b = f.strata.at("n_experts_per_layer"); layers = int(a.i); per = int(b.i); all.resize(size_t(layers) * per); uses.assign(all.size(), 0); state = std::vector<std::atomic<uint8_t>>(all.size());
        for (int r = 0; r < per; r++) for (int l = 0; l < layers; l++) { const StrataExpert& x = f.strata_experts[size_t(l) * per + r]; const int id = l * per + x.id; int k = 0; while (k < int(kinds.size()) && (kinds[k].gu != x.gu || kinds[k].dn != x.dn)) k++; if (k == int(kinds.size())) { kinds.push_back({x.gu, x.dn, x.bytes, x.down}); }
            if (kinds[k].bytes != x.bytes || kinds[k].down != x.down) throw std::runtime_error(f.path + ": experts of one format differ in size"); all[id].kind = uint8_t(k); all[id].at = f.strata_bodies + x.offset; order.push_back(id); biggest = std::max(biggest, size(id)); }
        for (auto& k : kinds) if (k.down < size_t(s.scales) + size_t(s.gu_rows) * s.gu_cols / 256 * (k.gu == 8 ? 262 : k.gu * 32 + 6) || k.bytes < k.down + size_t(s.dn_rows) * s.dn_cols / 256 * (k.dn == 8 ? 262 : k.dn * 32 + 6)) throw std::runtime_error(f.path + ": experts of an unexpected shape");
    }
    ~ExpertStore() { stop = true; if (loader.joinable()) loader.join(); try { q.wait(); } catch (...) {} for (void* p : pinned) sycl::free(p, q);
#ifdef _WIN32
        if (direct != INVALID_HANDLE_VALUE) CloseHandle(direct);
#endif
    }
    ExpertStore(const ExpertStore&) = delete; ExpertStore& operator=(const ExpertStore&) = delete;
    // Shares out the VRAM that is left. After everything else is planned, before vram.commit().
    void plan(const LoadOptions& o) {
        if (!o.profile.empty()) { std::unique_ptr<FILE, int (*)(FILE*)> f(fopen(o.profile.c_str(), "rb"), [](FILE* p) { return p ? fclose(p) : 0; }); uint32_t magic = 0; std::vector<uint32_t> c(all.size()); if (!f || fread(&magic, 4, 1, f.get()) != 1 || magic != 0x50453451u || fread(c.data(), 4, c.size(), f.get()) != c.size()) throw std::runtime_error(o.profile + ": not an expert profile for this model"); std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return c[a] > c[b]; }); }
        raw_slot = vram.plan(size_t(LOT) * biggest, "a landing place for experts"); list_slot = vram.plan(4 * 6 * LOT * sizeof(void*), "lists of experts"); const uint64_t room = vram.budget() > vram.planned() ? vram.budget() - vram.planned() : 0; std::vector<double> weight(kinds.size()); double sum = 0;
        size_t skip = size_t(double(room) * 0.45 / double(biggest)); for (size_t i = skip; i < order.size(); i++) { const double w = double(size(order[i])) / double(i / layers + 20); weight[all[order[i]].kind] += w; sum += w; } guest_slots.resize(kinds.size()); guests.resize(kinds.size());
        for (size_t k = 0; k < kinds.size(); k++) { const size_t s = (kinds[k].bytes + 63) & ~63u; const int n = std::max(2 * LOT, int(double(room) * 0.55 * weight[k] / sum / double(s))); for (int i = 0; i < n; i++) { auto p = vram.try_plan(s); if (!p) { if (i < LOT) throw BudgetError("too little VRAM is free for the experts"); break; } guest_slots[k].push_back(*p); vram_bytes += s; } }
        size_t i = 0; for (; i < order.size(); i++) { auto p = vram.try_plan(size(order[i])); if (!p) break; hot_slots.push_back({order[i], *p}); vram_bytes += size(order[i]); } hot = int(i);
        const uint64_t fr = free_ram(), keep = o.ram_reserve + 2 * GiB, commit = free_commit(), taken = vram.planned() + 5 * GiB; const uint64_t room_ram = std::min(fr > keep ? fr - keep : 0, commit > taken ? commit - taken : 0), most = std::min(most_shared() - 1 * GiB, room_ram); for (; i < order.size() && home_bytes + size(order[i]) <= room_ram; i++) { const int id = order[i]; to_load.push_back(id); home_bytes += size(id); if (home_bytes <= most) { all[id].shared = true; shared_bytes = home_bytes; } } pinned_n = int(to_load.size());
    }
    void fill() {  // after vram.commit(). Those that stay in VRAM are read now, the ones for RAM in the background
#ifdef _WIN32
        direct = CreateFileA(file.path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, nullptr);
#endif
        raw = vram.ptr(raw_slot); src = reinterpret_cast<uint8_t**>(vram.ptr(list_slot)); for (size_t k = 0; k < kinds.size(); k++) for (auto& s : guest_slots[k]) guests[k].push_back({-1, 0, vram.ptr(s)}); port = pin<uint8_t>(size_t(4) * LOT * biggest); lists = pin<uint8_t*>(4 * 6 * LOT);
        auto by_file = [&](int a, int b) { return all[a].at < all[b].at; }; std::sort(hot_slots.begin(), hot_slots.end(), [&](auto& a, auto& b) { return by_file(a.first, b.first); }); std::sort(to_load.begin(), to_load.end(), [&](int a, int b) { return all[a].shared != all[b].shared ? all[a].shared : by_file(a, b); });
        for (size_t i = 0; i < to_load.size();) { size_t k = i, bytes = 0; const bool sh = all[to_load[i]].shared; while (k < to_load.size() && all[to_load[k]].shared == sh && bytes + size(to_load[k]) <= 512 * MiB) bytes += size(to_load[k++]); uint8_t* p; if (sh) p = pin<uint8_t>(bytes); else { plain.push_back(std::make_unique_for_overwrite<uint8_t[]>(bytes)); p = plain.back().get(); } for (; i < k; i++) { all[to_load[i]].home = p; p += size(to_load[i]); } }
        for (size_t i = 0; i < hot_slots.size(); i += LOT) { const int n = int(std::min<size_t>(LOT, hot_slots.size() - i)), h = turn % 4; sent[h].wait(); int ids[LOT]; uint8_t *from[LOT], *to[LOT]; for (int k = 0; k < n; k++) { ids[k] = hot_slots[i + k].first; to[k] = all[ids[k]].vram = vram.ptr(hot_slots[i + k].second); from[k] = port + (size_t(h) * LOT + k) * biggest; }
            for (int k = 0; k < n; k++) if (pretend) std::memcpy(from[k], sample(all[ids[k]].kind), kind(ids[k]).bytes); else read_once(all[ids[k]].at, from[k], kind(ids[k]).bytes); take_in(ids, from, to, n); } q.wait_and_throw();
        if (pretend) { std::vector<std::vector<uint8_t*>> own(kinds.size()); std::vector<size_t> next(kinds.size()); parallel_for(int(to_load.size()), [&](int i) { const int id = to_load[i]; std::memcpy(all[id].home, sample(all[id].kind), kind(id).bytes); state[id] = HERE; }, 8); for (int id : to_load) if (all[id].shared) own[all[id].kind].push_back(all[id].home); for (auto& x : all) if (!x.vram && !x.home) { auto& o = own[x.kind]; if (o.empty()) { x.home = const_cast<uint8_t*>(sample(x.kind)); state[&x - all.data()] = HERE; continue; } x.home = o[next[x.kind]++ % o.size()]; x.shared = true; state[&x - all.data()] = HERE; } loaded = pinned_n; return; }
        loader = std::thread([this] { const double a = secs(); try { for (size_t i = 0; i < to_load.size() && !stop; i += 4) { while (!stop && secs() - needed < 0.3) std::this_thread::sleep_for(std::chrono::milliseconds(20)); load_some(&to_load[i], int(std::min<size_t>(4, to_load.size() - i))); } } catch (...) {}
            if (!stop) fprintf(stderr, "%s\n", trouble.empty() ? ("[loading] " + fmt_gib(home_bytes) + " of experts are in RAM, after " + std::to_string(int(secs() - a)) + " s").c_str() : ("[loading] stopped: " + trouble).c_str()); });
    }
    // Runs `run` with the experts of a layer, in lots: first those that are in VRAM, meanwhile the others are fetched. list: each expert once. counts: how many tokens want each.
    // cpu: gets the experts that should be computed where they lie, with their addresses in RAM, or is empty; it returns when they are done.
    template <class Fn> void visit(int layer, const std::vector<int>& list, const std::vector<int>& counts, Fn&& run, const std::function<void(const std::vector<Come>&)>& cpu = nullptr) {
        struct Miss { int id, uses; uint64_t last; }; std::vector<Come> here; std::vector<Miss> ram, gone; clock_++; for (size_t i = 0; i < list.size(); i++) { const int id = layer * per + list[i]; One& x = all[id]; const uint64_t before = x.last; x.last = clock_; uses[id] += uint32_t(counts[i]); asked += counts[i];
            if (x.vram) here.push_back({list[i], x.vram}); else if (x.guest >= 0) { Guest& g = guests[x.kind][x.guest]; g.used = clock_; here.push_back({list[i], g.at}); } else { (x.home && state[id] == HERE ? ram : gone).push_back({id, counts[i], before}); continue; } found += counts[i]; }
        if (!here.empty()) run(here); std::vector<Come> stay; std::vector<int> card, late;
        if (cpu) {  // the card gets those with the most tokens, and among equals those that were wanted last
            std::sort(ram.begin(), ram.end(), [](auto& a, auto& b) { return a.uses != b.uses ? a.uses > b.uses : a.last > b.last; }); double tc = 0, tp = 0; for (int i = 0, j = int(ram.size()) - 1; i <= j;) { const double p = double(kind(ram[i].id).bytes) / CARD_RATE, c = load(kind(ram[j].id).bytes, ram[j].uses) / cpu_rate; if (tp + p <= tc + c) { tp += p; card.push_back(ram[i++].id); } else { tc += c; stay.push_back({ram[j].id - layer * per, all[ram[j].id].home}); j--; } }
        } else for (auto& m : ram) card.push_back(m.id);
        for (auto& m : gone) late.push_back(m.id); std::sort(late.begin(), late.end(), [&](int a, int b) { return all[a].at < all[b].at; }); fetch(layer, card, run);
        if (!stay.empty()) { double work = 0; for (auto& c : stay) work += load(kind_of(layer, c.e).bytes, counts[size_t(std::lower_bound(list.begin(), list.end(), c.e) - list.begin())]); const double t = secs(); cpu(stay); cpu_rate = std::clamp(0.95 * cpu_rate + 0.05 * work / (secs() - t), 1e9, 100e9); on_cpu += stay.size(); }
        fetch(layer, late, run);
    }
private:
    template <class Fn> void fetch(int layer, const std::vector<int>& miss, Fn&& run) {
        for (size_t a = 0; a < miss.size(); a += LOT) { may_stop(); const int n = int(std::min<size_t>(LOT, miss.size() - a)), h = turn % 4; sent[h].wait(); clock_++; uint8_t *from[LOT], *to[LOT]; std::vector<Come> lot; std::vector<int> read, copy;
            for (int k = 0; k < n; k++) { const int id = miss[a + k]; One& x = all[id]; from[k] = x.home && (x.shared || straight) ? x.home : port + (size_t(h) * LOT + k) * biggest; if (x.home) { from_ram++; if (state[id] != HERE) read.push_back(k); if (!x.shared && !straight) copy.push_back(k); } else { read.push_back(k); from_file++; }
                auto& gs = guests[x.kind]; int g = 0; for (int j = 1; j < int(gs.size()); j++) if (gs[j].used < gs[g].used) g = j; Guest& v = gs[g]; if (v.used == clock_) throw std::logic_error("too few places for guests"); if (v.id >= 0) all[v.id].guest = -1; v.id = id; v.used = clock_; x.guest = g; to[k] = v.at; lot.push_back({id - layer * per, v.at}); }
            if (!read.empty()) { const double t = secs(); needed = t; if (waiting_for_drive) waiting_for_drive(true); struct Over { ExpertStore& s; ~Over() { if (s.waiting_for_drive) s.waiting_for_drive(false); } } over{*this}; try { parallel_for(int(read.size()), [&](int i) { const int k = read[i], id = miss[a + k]; if (all[id].home) at_home(id); else file.read(all[id].at, from[k], kind(id).bytes); }, 4); } catch (...) { forget(); throw; } needed = secs(); file_s += needed - t; }
            if (!copy.empty()) parallel_for(int(copy.size()), [&](int i) { const int k = copy[i], id = miss[a + k]; std::memcpy(from[k], all[id].home, kind(id).bytes); }, 4);
            take_in(&miss[a], from, to, n); run(lot); }
    }
public:
    std::vector<int> not_in_vram() const { std::vector<int> r; for (size_t i = order.size(); i--;) if (!all[order[i]].vram) r.push_back(order[i]); return r; }  // least used first
    std::vector<int> only_in_file() const { std::vector<int> r; for (size_t i = order.size(); i--;) if (!all[order[i]].vram && !all[order[i]].home) r.push_back(order[i]); return r; }  // least used first
    void forget() { for (auto& gs : guests) for (auto& g : gs) { if (g.id >= 0) all[g.id].guest = -1; g.id = -1; g.used = 0; } }
    const Kind& kind_of(int layer, int e) const { return kinds[all[size_t(layer) * per + e].kind]; }
    uint64_t in_vram() const { return vram_bytes; }
    uint64_t in_ram() const { return home_bytes; }
    uint64_t in_shared() const { return shared_bytes; }
    int places() const { int n = 0; for (auto& g : guests) n += int(g.size()); return n; }
    int waiting() const { return pinned_n - loaded; }
    double used_in_ram() const { double n = 0; for (size_t i = 0; i < all.size(); i++) if (!all[i].vram) n += uses[i]; return n; }
    void save_profile(const std::string& path) const { FILE* f = fopen(path.c_str(), "wb"); const uint32_t magic = 0x50453451u; bool ok = f && fwrite(&magic, 4, 1, f) == 1 && fwrite(uses.data(), 4, uses.size(), f) == uses.size(); if (f) ok = fclose(f) == 0 && ok; if (!ok) throw std::runtime_error("could not write " + path); }
};
} // namespace b4a
