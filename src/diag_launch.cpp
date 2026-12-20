// Where does the cost of launching a small kernel come from? Separates host submission from GPU time.
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/experimental/graph.hpp>
#include <sycl/ext/oneapi/experimental/enqueue_functions.hpp>
#include <chrono>
#include <cstdio>
namespace ex = sycl::ext::oneapi::experimental;
static double now() { using c = std::chrono::steady_clock; return std::chrono::duration<double>(c::now().time_since_epoch()).count() * 1e6; }
template <int SLM> struct Body { float* y; const float* x; void operator()(sycl::nd_item<1> it) const { auto sg = it.get_sub_group(); size_t i = it.get_global_linear_id(); float s = sycl::reduce_over_group(sg, x[i & 1023], sycl::plus<float>()); if constexpr (SLM) { sycl::multi_ptr<float[16], sycl::access::address_space::local_space> m = sycl::ext::oneapi::group_local_memory_for_overwrite<float[16]>(it.get_group()); (*m)[sg.get_group_linear_id()] = s; sycl::group_barrier(it.get_group()); s = (*m)[0]; } if (sg.get_local_linear_id() == 0) y[i >> 4] = s; } auto get(ex::properties_tag) const { return ex::properties{ex::sub_group_size<16>}; } };
int main() {
    sycl::device dev; for (auto& p : sycl::platform::get_platforms()) if (p.get_backend() == sycl::backend::ext_oneapi_level_zero) for (auto& d : p.get_devices()) if (d.has(sycl::aspect::ext_intel_matrix)) dev = d;
    const int N = 1000;
    auto run = [&](const char* name, sycl::queue q) {
        float* y = sycl::malloc_device<float>(65536, q); float* x = sycl::malloc_device<float>(1024, q); q.fill(x, 1.0f, 1024).wait(); printf("%s\n", name);
        auto t = [&](const char* what, auto f) { double hs = 1e9, to = 1e9; for (int r = 0; r < 7; r++) { q.wait(); double a = now(); f(); double b = now(); q.wait(); double c = now(); if (c - a < to) { to = c - a; hs = b - a; } } printf("  %-46s total %5.1f us each, host submit %5.1f us\n", what, to / N, hs / N); };
        for (size_t g : {size_t(256), size_t(4096), size_t(65536)}) { sycl::nd_range<1> R(g, 256); char s[80]; snprintf(s, 80, "%zu threads", g / 16);
            t((std::string(s) + ", parallel_for").c_str(), [&] { for (int i = 0; i < N; i++) q.parallel_for(R, Body<0>{y, x}); });
            t((std::string(s) + ", parallel_for, local memory").c_str(), [&] { for (int i = 0; i < N; i++) q.parallel_for(R, Body<1>{y, x}); });
            t((std::string(s) + ", enqueue without events").c_str(), [&] { for (int i = 0; i < N; i++) ex::nd_launch(q, R, Body<0>{y, x}); });
            if (dev.has(sycl::aspect::ext_oneapi_limited_graph)) { ex::command_graph G{q.get_context(), q.get_device(), {ex::property::graph::assume_buffer_outlives_graph{}}}; G.begin_recording(q); for (int i = 0; i < N; i++) q.parallel_for(R, Body<0>{y, x}); G.end_recording(q); auto E = G.finalize(); t((std::string(s) + ", recorded once, replayed").c_str(), [&] { q.ext_oneapi_graph(E); }); } }
        sycl::free(x, q); sycl::free(y, q); };
    printf("graph support: full %d, limited %d\n", dev.has(sycl::aspect::ext_oneapi_graph), dev.has(sycl::aspect::ext_oneapi_limited_graph));
    run("immediate command lists", sycl::queue(dev, {sycl::property::queue::in_order{}, sycl::ext::intel::property::queue::immediate_command_list{}}));
    run("batched command lists", sycl::queue(dev, {sycl::property::queue::in_order{}, sycl::ext::intel::property::queue::no_immediate_command_list{}}));
    run("default queue", sycl::queue(dev, {sycl::property::queue::in_order{}}));
}
