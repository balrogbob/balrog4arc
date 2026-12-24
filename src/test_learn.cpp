// Checks of the learned expert profile. Needs no GPU.
#include "learn.hpp"
#include <cstdlib>
using b4a::Learned; namespace fs = std::filesystem; static int bad = 0; static void check(const char* n, bool ok) { printf("%s %s\n", ok ? "ok  " : "FAIL", n); bad += !ok; }
static void put(const fs::path& p, const std::vector<uint32_t>& c) { FILE* f = fopen(p.string().c_str(), "wb"); fwrite(&Learned::MAGIC, 4, 1, f); fwrite(c.data(), 4, c.size(), f); fclose(f); }
int main() {
    const fs::path d = fs::temp_directory_path() / "b4a-learn-test"; fs::create_directories(d); const auto file = d / "m.bin", ship = d / "ship.bin"; std::error_code ec; fs::remove(file, ec); std::vector<uint32_t> now(4);
    auto save = [&](const std::string& p) { put(p, now); return true; };
    { Learned l; check("nothing known: no profile", l.begin(file, "", true).empty()); now = {5, 0, 1, 0}; l.step(1000, false, save); check("first use is kept as it is", Learned::read(file) == now); now = {9, 0, 1, 0}; l.step(1010, false, save); check("not saved again within two minutes", Learned::read(file)[0] == 5); l.step(1011, true, save); check("saved at the end", Learned::read(file)[0] == 9); }
    { Learned l; check("loaded from what was learned", l.begin(file, "", true) == file.string()); now = {1, 1, 1, 1}; l.step(1000, true, save); check("added to what was there", Learned::read(file) == std::vector<uint32_t>{10, 1, 2, 1}); l.step(5000, true, save); check("the same counts are not added twice", Learned::read(file)[0] == 10); }
    { put(file, {4000000000u, 0, 0, 0}); Learned l; l.begin(file, "", true); now = {0, 200000, 0, 0}; l.step(1000, true, save); auto c = Learned::read(file); check("old work fades", c[0] == 80000 && c[1] == 200000); }
    { fs::remove(file, ec); put(ship, {1, 3, 0, 0}); Learned l; check("begins with the shipped profile", l.begin(file, ship.string(), true) == ship.string()); now = {10, 0, 0, 0}; l.step(1000, true, save); auto c = Learned::read(file); check("a short talk does not outweigh it", c[0] == 4010 && c[1] == 12000); check("the shipped file is untouched", Learned::read(ship) == std::vector<uint32_t>{1, 3, 0, 0}); }
    { put(file, {1, 2, 3}); Learned l; check("a profile of another size is ignored", l.begin(file, ship.string(), true) == ship.string()); FILE* f = fopen(file.string().c_str(), "wb"); fputs("junk", f); fclose(f); Learned k; check("a broken one, too", k.begin(file, ship.string(), true) == ship.string()); }
    { fs::remove(file, ec); Learned l; l.begin(file, "", false); l.step(1000, true, save); check("--no-save-profile writes nothing", !fs::exists(file)); Learned k; k.begin(file, "", true); k.step(1000, true, [](const std::string&) { return false; }); check("no experts: off, no file", !k.on() && !fs::exists(file)); }
    fs::remove_all(d, ec); printf(bad ? "%d checks failed\n" : "all checks pass\n", bad); return bad != 0;
}
