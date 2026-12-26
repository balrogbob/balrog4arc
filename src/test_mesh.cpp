// The mesh behind the 3D engine, on voxels that "pixal --raw FILE" left behind. Needs no graphics card.
// Usage: test_mesh check     flat walls, where every merge costs the same, must still go down to the wanted number
//        test_mesh voxels.safetensors RESOLUTION OUT [triangles, more than one after commas] [size 2048] [seal] [narrow 8] [deep 3]; writes OUT.TRIANGLES
#include <array>
#include <cstdio>
#include <map>
#include "mesh_pixal.hpp"
using namespace b4a; using namespace b4a::pixal;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
// A box of N x N squares a side, a little crooked where asked.
static Shell box(int N, float crooked) {
    Shell m; std::map<std::array<int, 3>, int> have; const auto corner = [&](std::array<int, 3> p) { const auto [i, fresh] = have.try_emplace(p, int(m.at.size())); if (fresh) { const float j = crooked * float(std::rand() % 1000) / 1000 / N; m.at.push_back({float(p[0]) / N - 0.5f + j, float(p[1]) / N - 0.5f - j, float(p[2]) / N - 0.5f + j}); } return i->second; };
    for (int a = 0; a < 3; a++) for (int side = 0; side < 2; side++) for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) { const auto at = [&](int x, int y) { std::array<int, 3> p{}; p[a] = side * N; p[(a + 1) % 3] = x; p[(a + 2) % 3] = y; return corner(p); }; const int q[4] = {at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)}; if (side) { m.tri.push_back({q[0], q[1], q[2]}); m.tri.push_back({q[0], q[2], q[3]}); } else { m.tri.push_back({q[0], q[2], q[1]}); m.tri.push_back({q[0], q[3], q[2]}); } }
    return m;
}
static int check() {
    int bad = 0; for (float crooked : {0.0f, 0.02f, 0.3f}) for (size_t want : {1000, 100}) { Shell m = box(200, crooked); const size_t first = m.tri.size(); Reducer::run(m, want); const bool ok = m.tri.size() <= want && m.tri.size() > want / 2; bad += !ok; printf("box of %zu triangles, crooked by %.2f: %zu of %zu wanted  %s\n", first, crooked, m.tri.size(), want, ok ? "ok" : "BAD"); }
    return bad ? 1 : 0;
}
int main(int argc, char** argv) try {
    if (argc > 1 && std::string(argv[1]) == "check") return check();
    if (argc < 4) return 2; SafeTensors f(argv[1]); Solid s; s.resolution = std::stoi(argv[2]); auto& t = f.at("at"); std::vector<int> v(t.count()); f.read(t, v.data(), 0, t.bytes); for (size_t i = 0; i < v.size(); i += 3) s.at.key.push_back(Voxels::of(v[i], v[i + 1], v[i + 2])); s.shape = f.floats("shape"); s.colour = f.floats("colour");
    const std::string list = argc > 4 ? argv[4] : "300000"; const int size = argc > 5 ? std::stoi(argv[5]) : 2048, seal = argc > 6 ? std::stoi(argv[6]) : -1, narrow = argc > 7 ? std::stoi(argv[7]) : 8, deep = argc > 8 ? std::stoi(argv[8]) : 3; Mesher m(s);
    double t0 = now(); const Shell skin = m.surface(seal, narrow, deep); printf("seal %d, narrow %d, %zu voxels, skin of %zu triangles in %.2f s\n", m.sealed, narrow, s.at.size(), skin.tri.size(), now() - t0); fflush(stdout);
    for (size_t at = 0; at < list.size();) { const size_t end = std::min(list.find(',', at), list.size()); const std::string one = list.substr(at, end - at); at = end + 1; Shell h = skin; drop_crumbs(h, 1e-4); t0 = now(); int rounds = 0; Reducer::run(h, std::stoul(one), [&](float) { rounds++; return true; }); const double t1 = now(); const Model o = Painter3D::run(h, m, size);
        printf("%s: %zu triangles, %zu corners after %d rounds in %.2f s; %d charts, %zu rows, %.0f %% of the picture used, %.2f s, heights up to %.4f, %zu dots found farther off, %zu not at all\n", one.c_str(), h.tri.size(), h.at.size(), rounds, t1 - t0, o.charts, o.at.size(), o.filled * 100, now() - t1, o.deep, o.lost, o.none); fflush(stdout); std::ofstream f2(std::string(argv[3]) + "." + one, std::ios::binary); f2 << "{" << about(o) << "}\n"; write(f2, o); }
    return 0;
} catch (const std::exception& e) { fprintf(stderr, "error: %s\n", e.what()); return 1; }
