// --tune: finds how a model runs fastest on this computer, and keeps the result in tuning/<module>.txt, which later starts read. For models whose missing
// experts the CPU computes: how many percent of those cross the bus instead (B4A_SPLIT), and how many experts move into VRAM after a token (B4A_SWAPS).
// Drafted text differs from run to run, and with it the speed. So the model writes a few texts first, and every setting is then timed on these same tokens.
// Each setting meets each text once, in turns, so that neither a warm computer nor experts still in place favour one of them.
#pragma once
#include <cstdio>
#include <filesystem>
#include <functional>
#include <map>
#include <string>
#include <vector>
#include "module_api.h"
#include "tokenizer.hpp"

namespace b4a::tuning {
struct Setting { int split = 12, moves = 8; bool operator<(const Setting& o) const { return split != o.split ? split < o.split : moves < o.moves; } bool operator==(const Setting& o) const { return split == o.split && moves == o.moves; } };
inline std::string name(const Setting& s) { return std::to_string(s.split) + "% over the bus, " + std::to_string(s.moves) + " moves"; }

// Hands the settings in the file to the module, which reads them when it loads. What the environment says already wins.
inline void apply(const std::filesystem::path& file, const char* model) {
    FILE* f = _wfopen(file.c_str(), L"r"); if (!f) return; char line[256], key[32]; int v; std::string said;
    while (std::fgets(line, sizeof line, f)) if (line[0] != '#' && std::sscanf(line, "%31s %d", key, &v) == 2) { const std::string k = key; const char* env = k == "split" ? "B4A_SPLIT" : k == "moves" ? "B4A_SWAPS" : nullptr; if (!env || v < 0 || v > 100 || std::getenv(env)) continue; _putenv_s(env, std::to_string(v).c_str()); said += " " + k + " " + std::to_string(v); }
    std::fclose(f); if (!said.empty()) std::fprintf(stderr, "[%s] tuned for this computer:%s\n", model, said.c_str());
}

using Set = int (*)(B4aEngine*, int, int);  // the module's b4a_tune; 0: this model has nothing to tune
struct Text { std::vector<int> prompt, body; };
inline int run(const B4aModule* M, B4aEngine* e, const Tokenizer& tok, Set set, const std::filesystem::path& file, const char* model, int drafts, const std::function<double()>& now) {
    char err[1024] = ""; auto must = [&](int r) { if (r) throw std::runtime_error(err); }; const Setting usual;
    if (!set || !set(e, usual.split, usual.moves)) { std::printf("nothing to tune: this model does not compute experts on the CPU\n"); return 0; }
    static const char* const ASK[] = {"Write a Python module with a class for a priority queue on a binary heap, with docstrings and unit tests.", "Write a long story about a clockmaker who finds a letter inside an old clock.",
        "Write a small HTTP server in C with sockets that serves files from a folder. Comment the code.", "Explain in detail how a bill of exchange, a cheque and a bank transfer differ, with an example for each."};
    const int per = drafts > 0 ? drafts + 1 : 1, want = drafts > 0 ? 58 * per : 128; std::vector<Text> texts;
    std::printf("writing %d texts to measure with ...\n", int(std::size(ASK)));
    for (const char* a : ASK) { Text t; const std::string bar = "\xEF\xBD\x9C"; t.prompt = tok.encode(tok.find("<" + bar + "Assistant" + bar + ">") >= 0 ? "<" + bar + "User" + bar + ">" + a + "<" + bar + "Assistant" + bar + "></think>" : std::string("<|im_start|>user\n") + a + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"); M->reset(e); int next = 0; must(M->eval(e, t.prompt.data(), int(t.prompt.size()), &next, nullptr, err, sizeof err));
        while (int(t.body.size()) < want && !tok.is_end(next)) { int out[16], k = 1; if (drafts > 0) must(M->draft(e, next, drafts, out, &k, err, sizeof err)); else must(M->eval(e, &next, 1, out, nullptr, err, sizeof err)); t.body.push_back(next); for (int i = 0; i + 1 < k; i++) t.body.push_back(out[i]); next = out[k - 1]; }
        t.body.resize(t.body.size() / per * per); if (int(t.body.size()) >= 24 * per) texts.push_back(std::move(t)); }
    if (texts.size() < 2) throw std::runtime_error("the model's texts are too short to measure with");
    auto time = [&](const Text& t, const Setting& s) {  // milliseconds a pass; the first quarter only settles things
        set(e, s.split, s.moves); int next; M->reset(e); must(M->eval(e, t.prompt.data(), int(t.prompt.size()), &next, nullptr, err, sizeof err)); const int n = int(t.body.size()) / per, skip = n / 4; double a = 0; for (int i = 0; i < n; i++) { if (i == skip) a = now(); must(M->eval(e, t.body.data() + size_t(i) * per, per, &next, nullptr, err, sizeof err)); } return (now() - a) * 1e3 / (n - skip); };
    auto compare = [&](const std::vector<Setting>& all) {
        std::map<Setting, double> sum; const int K = int(texts.size()), N = int(all.size()); std::vector<std::vector<double>> ms(N, std::vector<double>(K));
        for (int r = 0; r < K; r++) for (int j = 0; j < N; j++) { const int i = r % 2 ? N - 1 - j : j, k = (i + r) % K; sum[all[i]] += (ms[i][k] = time(texts[k], all[i])) / K; std::printf("."); }
        std::printf("\n"); for (int i = 0; i < N; i++) { std::printf("  %-34s %6.1f ms a pass  (", name(all[i]).c_str(), sum[all[i]]); for (int k = 0; k < K; k++) std::printf("%s%.1f", k ? " " : "", ms[i][k]); std::printf(")\n"); } return sum; };
    auto best = [](const std::map<Setting, double>& m) { auto b = m.begin(); for (auto i = m.begin(); i != m.end(); ++i) if (i->second < b->second) b = i; return b->first; };
    std::printf("a pass handles %d token%s; the four numbers are the texts\nhow many of the missing experts cross the bus:\n", per, per > 1 ? "s" : ""); std::vector<Setting> list; for (int s : {0, 4, 8, 12, 18, 26, 40}) list.push_back({s, usual.moves}); const Setting first = best(compare(list));
    std::printf("how many experts move into VRAM after a token:\n"); list.clear(); for (int m : {0, 3, 8, 16, 32}) list.push_back({first.split, m}); if (!(first == usual)) list.push_back(usual); auto second = compare(list); Setting pick = best(second); const double gain = second.at(usual) / second.at(pick) - 1;
    if (gain < 0.04) {  // the same setting came out 3.4% apart in two rounds
        pick = usual; std::printf("nothing is at least 4%% faster than the usual setting\n"); }
    std::filesystem::create_directories(file.parent_path()); FILE* f = _wfopen(file.c_str(), L"w"); if (!f) throw std::runtime_error("cannot write " + file.string());
    std::fprintf(f, "# Made by --tune for %s: %.1f ms a pass of %d, %.1f with the usual setting (split %d, moves %d). Delete this file to go back to that.\nsplit %d\nmoves %d\n", model, second.at(pick), per, second.at(usual), usual.split, usual.moves, pick.split, pick.moves); std::fclose(f);
    std::printf("best: %s, %.1f%% faster than the usual setting. Later starts use it: %s\n", name(pick).c_str(), pick == usual ? 0.0 : gain * 100, file.string().c_str()); return 0;
}
} // namespace b4a::tuning
