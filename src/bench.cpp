// Compares Atlas against exact brute-force search: recall@10 and speed.
#include <chrono>
#include <cstdio>
#include <set>
#include "hnsw.hpp"
using namespace atlas;
using Clock = std::chrono::steady_clock;

int main() {
    const int N = 20000, Q = 200, D = 64, K = 10, C = 100;
    std::mt19937 rng(7);
    std::normal_distribution<float> g(0, 1);
    std::vector<Vec> centres(C, Vec(D));
    for (auto& c : centres) for (auto& x : c) x = g(rng);
    auto sample = [&] {
        Vec v = centres[rng() % C];
        for (auto& x : v) x += 0.6f * g(rng);
        return v;
    };
    std::vector<Vec> base(N), query(Q);
    for (auto& v : base) v = sample();
    for (auto& v : query) v = sample();

    for (bool diverse : {false, true}) {
    std::printf("\n== %s neighbour selection ==\n", diverse ? "diverse" : "nearest-only");
    HNSW index(16, 100, diverse);
    auto t0 = Clock::now();
    for (auto& v : base) index.add(v);
    std::printf("build: %.1f s for %d vectors (dim %d)\n",
                std::chrono::duration<double>(Clock::now() - t0).count(), N, D);

    std::vector<std::set<int>> truth(Q);
    t0 = Clock::now();
    for (int i = 0; i < Q; ++i) {
        std::vector<Hit> all;
        for (int j = 0; j < N; ++j) all.push_back({dist(query[i], base[j]), j});
        std::partial_sort(all.begin(), all.begin() + K, all.end());
        for (int k = 0; k < K; ++k) truth[i].insert(all[k].second);
    }
    double brute = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / Q;
    std::printf("brute force: %.3f ms/query\n", brute);

    std::printf("ef | recall@10 | ms/query | speedup\n");
    for (int ef : {10, 20, 50, 100, 200}) {
        std::vector<std::vector<Hit>> res(Q);
        t0 = Clock::now();
        for (int i = 0; i < Q; ++i) res[i] = index.search(query[i], K, ef);
        double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / Q;
        int ok = 0;
        for (int i = 0; i < Q; ++i) for (auto& h : res[i]) ok += truth[i].count(h.second);
        std::printf("%d | %.3f | %.3f | %.1fx\n", ef, double(ok) / (Q * K), ms, brute / ms);
    }
    }
}
