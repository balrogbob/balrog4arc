// Builds one model module: compile with -DB4A_CONFIG="\"../modules/<name>/config.hpp\"" into a DLL.
#include B4A_CONFIG
#ifdef B4A_CPU  // for the processor: a module of its own, without SYCL (build_module.bat puts it into bin\modules\cpu)
#include "engine_cpu.hpp"
#elif defined(B4A_ENGINE)  // a model family with its own engine
#include B4A_ENGINE
#else
#include "engine.hpp"
#endif
#include "module_api.h"
#include "cancel.hpp"
using namespace b4a;

struct B4aEngine { std::unique_ptr<Engine<Config>> e; std::string text; };

static void say(char* err, int n, const char* s) { if (err && n > 0) snprintf(err, size_t(n), "%s", s); }
template <class Fn> static int guard(char* err, int n, Fn&& f) { try { f(); return 0; } catch (std::exception& x) { say(err, n, x.what()); return 1; } catch (...) { say(err, n, "unknown error"); return 1; } }

static B4aInfo info() { return {B4A_API_VERSION, Config::name, Config::arch, Config::signature, Config::VOCAB}; }
#ifdef B4A_CPU
static B4aEngine* open(const char* gguf, const B4aOptions* o, char* err, int n, int* refused) {
    if (refused) *refused = 0;
    try {
        if (o->kv && *o->kv && std::string(o->kv) != "int8") throw std::runtime_error("on the processor this model's cache is always int8, not " + std::string(o->kv)); if (o->mtp && *o->mtp) throw std::runtime_error("this model has no drafter");
        const double trained = double(Gguf(gguf).arch_int("context_length", 262144)); auto r = std::make_unique<B4aEngine>(); r->e = std::make_unique<Engine<Config>>(gguf, o->context, o->rope_scale > 0 ? o->rope_scale : std::max(1.0, std::ceil(o->context / trained)), o->batch); return r.release();
    } catch (BudgetError& x) { if (refused) *refused = 1; say(err, n, x.what()); } catch (std::exception& x) { say(err, n, x.what()); }
    return nullptr;
}
#else
static B4aEngine* open(const char* gguf, const B4aOptions* o, char* err, int n, int* refused) {
    if (refused) *refused = 0;
    try {
        sycl::device dev; bool found = false;
#ifdef B4A_ANY  // for the card or the graphics unit inside the processor: B4A_DEVICE says which, or else the card if there is room
        const char* wish = std::getenv("B4A_DEVICE"); const std::string on = wish ? wish : "auto"; if (on != "auto" && on != "arc" && on != "xe") throw std::runtime_error("B4A_DEVICE must be auto, arc or xe");
        for (const bool card : {true, false}) for (auto& p : sycl::platform::get_platforms()) if (p.get_backend() == sycl::backend::ext_oneapi_level_zero) for (auto& d : p.get_devices()) {
            if (found || !d.is_gpu() || d.has(sycl::aspect::ext_intel_matrix) != card || on == (card ? "xe" : "arc")) continue;
            if (card && on == "auto" && free_vram(sycl::queue(d)) < Gguf(gguf).file_size + 3 * GiB) continue; dev = d; found = true; }
        if (!found) throw std::runtime_error("no Intel graphics unit with room for this model found");
#elif defined(B4A_XE)  // for the graphics unit inside a processor, which has no XMX
        for (auto& p : sycl::platform::get_platforms()) if (p.get_backend() == sycl::backend::ext_oneapi_level_zero) for (auto& d : p.get_devices()) if (!found && d.is_gpu() && !d.has(sycl::aspect::ext_intel_matrix)) { dev = d; found = true; }
        if (!found) throw std::runtime_error("no Intel graphics unit inside the processor found; it may be disabled in the BIOS or have no driver");
#else
        for (auto& p : sycl::platform::get_platforms()) if (p.get_backend() == sycl::backend::ext_oneapi_level_zero) for (auto& d : p.get_devices()) if (!found && d.has(sycl::aspect::ext_intel_matrix)) { dev = d; found = true; }
        if (!found) throw std::runtime_error("no Arc GPU found");
#endif
        sycl::queue q(dev, [](sycl::exception_list l) { for (auto& e : l) std::rethrow_exception(e); }, sycl::property::queue::in_order{});
        LoadOptions lo; lo.limit = uint64_t(o->vram_limit_gib * double(GiB)); lo.reserve = uint64_t(o->reserve_gib * double(GiB)); if (o->profile) lo.profile = o->profile; if (o->mtp) lo.mtp = o->mtp;
        const KvPair& kv = find_kv(o->kv ? o->kv : "int8");
        const double trained = double(Gguf(gguf).arch_int("context_length", 262144)), scale = o->rope_scale > 0 ? o->rope_scale : std::max(1.0, std::ceil(o->context / trained));
        auto r = std::make_unique<B4aEngine>();
        // How much Windows really leaves us varies from start to start. Step down, by what was too much, until it all stays in VRAM; a limit set by the user is where that starts.
        // Cache in VRAM beats experts in VRAM (results-placement-a770m.txt), so only what cannot fit goes to system RAM.
        int keep = o->kv_in_vram > 0 ? o->kv_in_vram : o->context;
        bool hint = o->vram_try_gib > 0 && !(o->vram_limit_gib > 0); if (hint) lo.limit = uint64_t(o->vram_try_gib * double(GiB));
        for (int tries = 0;;) {
            try { r->e = std::make_unique<Engine<Config>>(q, gguf, lo, o->context, keep, scale, kv, !o->fixed_experts, std::min(o->batch, o->context / 32 * 32)); break; }
            catch (FitError&) { if (o->kv_in_vram > 0 || keep <= o->context / 16) throw; keep -= o->context / 16; }
            catch (SpillError& x) { if (tries++ == 9) throw; lo.limit = x.budget - (tries <= 4 ? std::clamp<uint64_t>(x.out, 64 * MiB, 1024 * MiB) : 512 * MiB); hint = false; fprintf(stderr, "[%s] %s; trying again with %.2f GiB\n", Config::name, x.what(), gib(lo.limit)); }
            catch (BudgetError&) { if (!hint) throw; hint = false; lo.limit = 0; }  // less is free than last time
        }
        return r.release();
    } catch (BudgetError& x) { if (refused) *refused = 1; say(err, n, x.what()); } catch (std::exception& x) { say(err, n, x.what()); }
    return nullptr;
}
#endif
static int eval(B4aEngine* e, const int* t, int n, int* next, float* logits, char* err, int en) { return guard(err, en, [&] { if (n <= 0) throw std::runtime_error("no tokens"); int x = e->e->eval(t, n, logits); if (next) *next = x; }); }
static void reset(B4aEngine* e) { guard(nullptr, 0, [&] { e->e->reset(); }); }
static int seek(B4aEngine* e, int c, int p, char* err, int n) { return guard(err, n, [&] { e->e->seek(c, p); }); }
static int draft(B4aEngine* e, int t, int size, int* out, int* n, char* err, int en) { return guard(err, en, [&] { *n = e->e->draft(t, size, out); }); }
static int session(B4aEngine* e, const char* p, int save, int* next, char* err, int en) { return guard(err, en, [&] { const int x = e->e->session(p, save != 0); if (next) *next = x; }); }
static int save(B4aEngine* e, const char* p) { return guard(nullptr, 0, [&] { e->e->save_profile(p); }); }
static int trace(B4aEngine* e, int t, char* err, int n) { return guard(err, n, [&] { e->e->trace(t); }); }
static const char* stats(B4aEngine* e) { if (guard(nullptr, 0, [&] { e->text = e->e->stats(); })) e->text = "unavailable"; return e->text.c_str(); }
static void close(B4aEngine* e) { delete e; }
using EngineT = Engine<Config>; struct B4aMark { std::unique_ptr<EngineT::Mark> m; };
#if defined(B4A_ENGINE) && !defined(B4A_CPU)
// The functions below look for what an engine can do, and a private member looks like none at all. So a leave_out that is there but out of reach stops the build.
struct SameName { int leave_out; }; template <class T> struct Both : T, SameName {}; template <class T> constexpr bool has_leave_out = !requires { &Both<T>::leave_out; };
template <class T> constexpr bool reaches_leave_out = requires(T& x) { x.leave_out(1); } || requires(T& x) { x.tune(0, 0); };
static_assert(!has_leave_out<EngineT> || reaches_leave_out<EngineT>, "leave_out must be public");
#endif
static int read(B4aEngine* e, const int* t, int n, char* err, int en) { return guard(err, en, [&] { e->e->read(t, n); }); }
static int propose(B4aEngine* e, int token, int size, int* t, int* n, const float** l, char* err, int en) { return guard(err, en, [&] { *n = e->e->propose(token, size, t, l); }); }
static int accept(B4aEngine* e, int keep, char* err, int en) { return guard(err, en, [&] { e->e->accept(keep); }); }
static uint64_t bytes(B4aEngine* e) { return e->e->mark_bytes(true); }
static B4aMark* mark(B4aEngine* e, int whole, char* err, int en) { B4aMark* r = nullptr; guard(err, en, [&] { auto k = std::make_unique<B4aMark>(); k->m.reset(e->e->mark(whole != 0)); r = k.release(); }); return r; }
static int feed(B4aEngine* e, const int* t, int n, const float* rows, const int* at, int then, char* err, int en) { return guard(err, en, [&] { e->e->feed(t, n, rows, at, then); }); }
static int rewind_to(B4aEngine* e, B4aMark* k, char* err, int en) { return guard(err, en, [&] { e->e->rewind(*k->m); }); }
static void unmark(B4aMark* k) { delete k; }
static void pack(B4aMark* k, const void** h, uint64_t* hn, const void** d, uint64_t* n) { *h = static_cast<EngineT::MarkTop*>(k->m.get()); *hn = sizeof(EngineT::MarkTop); *d = k->m->data.get(); *n = k->m->size; }
static B4aMark* unpack(B4aEngine* e, const void* h, uint64_t hn, void** d, uint64_t n, char* err, int en) { B4aMark* r = nullptr; guard(err, en, [&] { auto k = std::make_unique<B4aMark>(); k->m.reset(e->e->unpack(h, hn, n)); *d = k->m->data.get(); r = k.release(); }); return r; }
static void status(B4aEngine* e, B4aStatus* s) { guard(nullptr, 0, [&] { auto a = e->e->status(); const double cpu = s->experts_cpu; *s = {a.pos, a.ctx, a.resident, a.experts, a.experts_ram, a.lodging, int(e->e->mark_bytes(false) >> 20), a.planned, a.runtime, a.dense, a.hot, a.free, a.uses, a.uses_ram, a.copied, cpu}; [&](auto& x) { if constexpr (requires { x.cpu_done(); }) s->experts_cpu = double(x.cpu_done()); }(*e->e); }); }  // in a template: elsewhere an engine without it does not compile

// Not every module has it: tokens that will be read next, all of them, before the first read(). For what can be fetched from a drive meanwhile.
extern "C" B4A_EXPORT void b4a_ahead(B4aEngine* e, const int* t, int n) { guard(nullptr, 0, [&] { [&](auto& x) { if constexpr (requires { x.ahead(t, n); }) x.ahead(t, n); }(*e->e); }); }
// Guesses for the next draft() or propose(), from echo.hpp. Returns how many will be checked; g = NULL asks for the most (0: this engine cannot),
// or with n = -1 for the tokens that a pass with guesses must bring to pay, in hundredths (0: not known).
extern "C" B4A_EXPORT int b4a_hint(B4aEngine* e, const int* g, int n) { int r = 0; if (!g && n < 0) return []<class T>(T*) { if constexpr (requires { T::HINT_PAYS; }) return int(T::HINT_PAYS); else return 0; }(static_cast<EngineT*>(nullptr)); guard(nullptr, 0, [&] { [&](auto& x) { if constexpr (requires { x.hint(g, n); }) r = x.hint(g, n); }(*e->e); }); return r; }
// asked: says whether the request at work was cancelled. Engines whose batches can be slow ask it between layers; read(), eval() or feed() then fail with
// the message "cancelled", and the caller must go back to a checkpoint or reset.
extern "C" B4A_EXPORT void b4a_cancel(bool (*asked)()) { cancel_asked = asked; }
// Only small models that speak have it: feeds a token, or if row is given that row in its place, and gives the state after the last norm. 0 = ok, 1 = failed, 2 = this engine cannot.
extern "C" B4A_EXPORT int b4a_state(B4aEngine* e, int token, const float* row, float* out, char* err, int en) { int able = 0; const int r = guard(err, en, [&] { [&](auto& x) { if constexpr (requires { x.state(token, row, out); }) { able = 1; x.state(token, row, out); } }(*e->e); }); return able ? r : 2; }
// Leaves out this many percent of the experts that are not in VRAM, the least used first; 0 brings them all back. Returns how many, or -1: this engine cannot, or it failed.
extern "C" B4A_EXPORT int b4a_thin(B4aEngine* e, const int* wish) { int r = -1; char why[256] = ""; guard(why, sizeof why, [&] { [&](auto& x) { if constexpr (requires { x.leave_out(wish); }) r = x.leave_out(wish); }(*e->e); }); if (*why) std::fprintf(stderr, "leaving out experts: %s\n", why); return r; }
extern "C" B4A_EXPORT int b4a_prune(B4aEngine* e, int percent) { int r = -1; guard(nullptr, 0, [&] { [&](auto& x) { if constexpr (requires { x.leave_out(percent); }) r = x.leave_out(percent); }(*e->e); }); return r; }
// Goes back to the first n tokens of the conversation, for guide.hpp. 1 = done, 0 = this engine cannot.
extern "C" B4A_EXPORT int b4a_back(B4aEngine* e, int n) { int r = 0; guard(nullptr, 0, [&] { [&](auto& x) { if constexpr (requires { x.back(n); }) r = x.back(n); }(*e->e); }); return r; }
// Several conversations at once (B4A_SEATS). b4a_seats: how many there are; 1: this engine has one only. b4a_sit: all other calls then work on that one. b4a_crew: one token each for n of
// them, in rising order and in one pass; next and logits get a row for each. At most b4a_crew(e, 0, ...) rows.
extern "C" B4A_EXPORT int b4a_seats(B4aEngine* e) { int r = 1; guard(nullptr, 0, [&] { [&](auto& x) { if constexpr (requires { x.crew(nullptr, nullptr, 0, nullptr, nullptr); }) r = int(x.seats.size()); }(*e->e); }); return r; }
extern "C" B4A_EXPORT int b4a_sit(B4aEngine* e, int s, char* err, int en) { return guard(err, en, [&] { [&](auto& x) { if constexpr (requires { x.sit(s); }) x.sit(s); else if (s) throw std::runtime_error("this model has one conversation at a time"); }(*e->e); }); }
extern "C" B4A_EXPORT int b4a_crew(B4aEngine* e, const int* who, const int* tokens, int n, int* next, const float** logits, char* err, int en) {
    if (!n) { int w = 1; [&]<class T>(T*) { if constexpr (requires { T::MOST_CREW; }) w = T::MOST_CREW; }(static_cast<EngineT*>(nullptr)); return w; }
    return guard(err, en, [&] { [&](auto& x) { if constexpr (requires { x.crew(who, tokens, n, next, logits); }) x.crew(who, tokens, n, next, logits); else throw std::runtime_error("this model has one conversation at a time"); }(*e->e); }); }
// How the experts that are not in VRAM are shared out, for tune.hpp. 0: this model has no such choice.
extern "C" B4A_EXPORT int b4a_tune(B4aEngine* e, int split, int moves) { int r = 0; guard(nullptr, 0, [&] { [&](auto& x) { if constexpr (requires { x.tune(split, moves); }) r = x.tune(split, moves); }(*e->e); }); return r; }
extern "C" B4A_EXPORT const B4aModule* b4a_module(void) { static const B4aModule m = {info, open, eval, reset, seek, draft, session, save, trace, stats, close, read, propose, accept, mark, bytes, rewind_to, unmark, status, pack, unpack, feed}; return &m; }
