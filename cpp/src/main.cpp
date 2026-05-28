// C++ benchmark — mirrors python/bench.py so numbers are directly comparable.
//
// Usage:
//   bench <model.onnx> <X_test.bin> <n_features> <n_test> [n_hot=1000]
//
// X_test.bin is a raw float32 row-major dump of the test matrix
// (produced by python/dump_xtest.py). We keep the format dumb so the
// C++ side has no Python coupling at runtime.

#include "IModel.hpp"
#include "ModelFactory.hpp"

#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#else
#include <sys/resource.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <vector>

extern "C" void onnx_bench_register_ort();  // anchor

namespace {

std::vector<float> LoadFloats(const std::string& path, std::size_t expected) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::vector<float> buf(expected);
    f.read(reinterpret_cast<char*>(buf.data()),
           static_cast<std::streamsize>(expected * sizeof(float)));
    if (static_cast<std::size_t>(f.gcount()) != expected * sizeof(float)) {
        throw std::runtime_error("short read from " + path);
    }
    return buf;
}

std::size_t PeakRssBytes() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc{};
    GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc));
    return pmc.PeakWorkingSetSize;
#else
    struct rusage r{};
    getrusage(RUSAGE_SELF, &r);
    return static_cast<std::size_t>(r.ru_maxrss) * 1024;
#endif
}

std::size_t CurrentRssBytes() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc{};
    GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc));
    return pmc.WorkingSetSize;
#else
    return PeakRssBytes();
#endif
}

struct Stats {
    double mean_ms, p50_ms, p95_ms, min_ms, cold_ms;
};

Stats Summarize(double cold_ms, std::vector<double>& xs) {
    std::sort(xs.begin(), xs.end());
    double sum = 0;
    for (double x : xs) sum += x;
    auto pct = [&](double p) {
        std::size_t i = static_cast<std::size_t>(p * (xs.size() - 1));
        return xs[i];
    };
    return {sum / xs.size(), pct(0.5), pct(0.95), xs.front(), cold_ms};
}

void RunOne(const std::string& label, IModel& m, const float* x,
            std::size_t batch, int n_hot, int n_warmup) {
    using clock = std::chrono::steady_clock;

    auto t0 = clock::now();
    auto out0 = m.Predict(x, batch);
    auto cold_ms = std::chrono::duration<double, std::milli>(clock::now() - t0).count();

    for (int i = 0; i < n_warmup; ++i) (void)m.Predict(x, batch);

    std::size_t rss_before = CurrentRssBytes();
    std::vector<double> times;
    times.reserve(n_hot);
    for (int i = 0; i < n_hot; ++i) {
        auto a = clock::now();
        auto out = m.Predict(x, batch);
        auto b = clock::now();
        times.push_back(std::chrono::duration<double, std::milli>(b - a).count());
        // Touch result to prevent dead-code elimination.
        if (!out.empty() && std::isnan(out[0])) std::abort();
    }
    auto s = Summarize(cold_ms, times);
    std::size_t rss_peak = PeakRssBytes();

    std::printf("%-22s cold=%.4f mean=%.4f p50=%.4f p95=%.4f min=%.4f "
                "rss_before=%.2fMB rss_peak=%.2fMB\n",
                label.c_str(), s.cold_ms, s.mean_ms, s.p50_ms, s.p95_ms, s.min_ms,
                rss_before / 1048576.0, rss_peak / 1048576.0);
}

}  // namespace

int main(int argc, char** argv) {
    onnx_bench_register_ort();

    if (argc < 5) {
        std::fprintf(stderr,
            "usage: %s <model.onnx> <X_test.bin> <n_features> <n_test> [n_hot=1000]\n",
            argv[0]);
        return 1;
    }
    std::string model_path = argv[1];
    std::string x_path = argv[2];
    std::size_t n_features = std::stoul(argv[3]);
    std::size_t n_test = std::stoul(argv[4]);
    int n_hot = (argc >= 6) ? std::stoi(argv[5]) : 1000;
    int n_warmup = 50;

    auto x = LoadFloats(x_path, n_features * n_test);

    auto model = ModelFactory::Instance().Create("ort", model_path);
    std::printf("Loaded %s: n_features=%zu n_outputs=%zu\n",
                model->Name().c_str(), model->NumFeatures(), model->NumOutputs());
    std::printf("Registered kinds:");
    for (const auto& k : ModelFactory::Instance().RegisteredKinds()) std::printf(" %s", k.c_str());
    std::printf("\n");

    RunOne("ort_batch1", *model, x.data(), 1, n_hot, n_warmup);
    RunOne("ort_batchN", *model, x.data(), n_test, n_hot, n_warmup);

    return 0;
}
