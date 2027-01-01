// Saved conversations: which files stay. Runs without a graphics card: test_keep FOLDER (an empty one of its own).
#define NOMINMAX
#include <windows.h>
#include "../src/keep.hpp"
#include <thread>
using namespace b4a;
static int bad = 0; static void check(const char* what, bool ok) { printf("%s %s\n", ok ? "ok    " : "FAILED", what); bad += !ok; }
int main(int n, char** a) {
    if (n != 2) return 2; const std::string dir = a[1]; std::vector<char> data(1 << 20, 7); const char head[4] = {1, 2, 3, 4}; const double MIB = 1.0 / 1024;
    auto chat = [&](int id, int size) { std::vector<int> t(size); for (int i = 0; i < size; i++) t[i] = id * 100000 + i; return t; };
    auto save = [&](Keeper& k, int id, int size = 2000) { std::this_thread::sleep_for(std::chrono::milliseconds(20)); return k.write(chat(id, size), {}, {{head, data.data(), 4, data.size()}}); };
    auto has = [&](Keeper& k, int id) { return std::any_of(k.list.begin(), k.list.end(), [&](auto& x) { return x.have[0] == id * 100000; }); };
    { Keeper k; k.open(dir + "/size", "m", 3.5 * MIB); for (int i = 1; i <= 5; i++) save(k, i); check("the size alone: the three newest", k.list.size() == 3 && !has(k, 2) && has(k, 3) && has(k, 5)); }
    { Keeper k; k.open(dir + "/few", "m", 3.5 * MIB, 5); for (int i = 1; i <= 7; i++) save(k, i); check("the five newest in any case", k.list.size() == 5 && !has(k, 2) && has(k, 3) && has(k, 7));
      check("one that goes on takes the place of the old", save(k, 7, 3000) && k.list.size() == 5 && has(k, 3)); check("nothing new, nothing written", !save(k, 7, 2500));
      Keeper again; again.open(dir + "/few", "m", 3.5 * MIB, 5); check("found again after a restart", again.list.size() == 5 && has(again, 7)); Keeper other; other.open(dir + "/few", "n", 3.5 * MIB, 5); check("not for another model", other.list.empty()); }
    { Keeper k; k.open(dir + "/tiny", "m", 0.5 * MIB); check("larger than the limit", !save(k, 1)); Keeper l; l.open(dir + "/tiny", "m", 0.5 * MIB, 2); check("larger, but it must stay", save(l, 1)); }
    printf(bad ? "%d failed\n" : "all checks pass\n", bad); return bad != 0;
}
