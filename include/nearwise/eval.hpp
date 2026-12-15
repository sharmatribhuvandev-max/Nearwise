// Evaluation: synthetic clustered data, recall@k and an HNSW ef sweep.
#pragma once
#include "brute_force.hpp"
#include "hnsw.hpp"
#include "kd_tree.hpp"
#include <chrono>
#include <random>
#include <set>

namespace nearwise {

// =====================================================================
//  EVALUATION — synthetic data, recall, and an HNSW recall sweep.
//  Used by bench.cpp (CLI) and the /api/bench/recall endpoint (web UI).
// =====================================================================

namespace eval {

// Gaussian-blob dataset: each point = random cluster center + N(0, spread).
// Clustered data resembles real embeddings far better than uniform noise.
inline std::vector<std::vector<float>> makeClustered(
    int count, int dim, const std::vector<std::vector<float>>& centers,
    float spread, std::mt19937& rng)
{
    std::normal_distribution<float> noise(0.0f, spread);
    std::uniform_int_distribution<int> pick(0, (int)centers.size() - 1);
    std::vector<std::vector<float>> out(count, std::vector<float>(dim));
    for (auto& v : out) {
        auto& ctr = centers[pick(rng)];
        for (int j = 0; j < dim; j++) v[j] = ctr[j] + noise(rng);
    }
    return out;
}

inline std::vector<std::vector<float>> makeCenters(int clusters, int dim, std::mt19937& rng) {
    std::uniform_real_distribution<float> U(-1.0f, 1.0f);
    std::vector<std::vector<float>> c(clusters, std::vector<float>(dim));
    for (auto& v : c) for (auto& x : v) x = U(rng);
    return c;
}

// Fraction of the true k nearest neighbours present in `got`.
inline double recallAt(const std::vector<std::pair<float,int>>& got,
                       const std::vector<int>& truth)
{
    if (truth.empty()) return 1.0;
    std::set<int> t(truth.begin(), truth.end());
    int hit = 0;
    for (auto& pr : got) hit += (int)t.count(pr.second);
    return (double)hit / truth.size();
}

struct SweepPoint { int ef; double recall, latencyUs, distPerQuery; };

struct SweepResult {
    int n, dim, queries, k;
    std::string metric;
    double bruteUs = 0;                       // exact search latency
    double kdOldRecall = -1, kdFixedRecall = -1;  // -1 = not applicable
    double buildSimpleS = 0, buildHeuristicS = 0;
    std::vector<SweepPoint> simple, heuristic;
};

// Build both HNSW variants on the same data and sweep ef_search.
inline SweepResult recallSweep(int n, int dim, const std::string& metric,
                               int queries = 100, int k = 10,
                               std::vector<int> efs = {10, 20, 40, 80, 160},
                               int M = 16, int efBuild = 100, int clusters = 50,
                               float spread = 0.25f, unsigned seed = 1234)
{
    using Clock = std::chrono::high_resolution_clock;
    auto secs = [](Clock::time_point t) {
        return std::chrono::duration<double>(Clock::now() - t).count();
    };
    DistFn dist = getDistFn(metric);
    std::mt19937 rng(seed);
    auto centers = makeCenters(clusters, dim, rng);
    auto data    = makeClustered(n, dim, centers, spread, rng);
    auto qs      = makeClustered(queries, dim, centers, spread, rng);

    SweepResult R;
    R.n = n; R.dim = dim; R.queries = queries; R.k = k; R.metric = metric;

    BruteForce bf;
    for (int i = 0; i < n; i++) bf.insert({i, "", "", data[i]});
    std::vector<std::vector<int>> truth(queries);
    // Warm-up (untimed): the first passes over freshly allocated memory are
    // dominated by page faults / cold caches and would inflate the timing.
    for (int q = 0; q < std::min(10, queries); q++) bf.knn(qs[q], k, dist);
    // Latency = fastest of kPasses full passes. Interference from other
    // processes only ever adds time, so the minimum is the most stable estimate.
    constexpr int kPasses = 3;
    auto t = Clock::now();
    for (int q = 0; q < queries; q++)
        for (auto& pr : bf.knn(qs[q], k, dist)) truth[q].push_back(pr.second);
    double best = secs(t);
    for (int pass = 1; pass < kPasses; pass++) {
        t = Clock::now();
        for (int q = 0; q < queries; q++) bf.knn(qs[q], k, dist);
        best = std::min(best, secs(t));
    }
    R.bruteUs = best * 1e6 / queries;

    if (!supportsAxisPruning(metric)) {
        KDTree kd(dim);
        for (int i = 0; i < n; i++) kd.insert({i, "", "", data[i]});
        double a = 0, b = 0;
        for (int q = 0; q < queries; q++) {
            a += recallAt(kd.knn(qs[q], k, dist, true),  truth[q]);
            b += recallAt(kd.knn(qs[q], k, dist, false), truth[q]);
        }
        R.kdOldRecall = a / queries; R.kdFixedRecall = b / queries;
    }

    for (auto mode : {NeighborSelect::Simple, NeighborSelect::Heuristic}) {
        HNSW h(M, efBuild, mode);
        t = Clock::now();
        for (int i = 0; i < n; i++) h.insert({i, "", "", data[i]}, dist);
        double build = secs(t);
        auto& pts = (mode == NeighborSelect::Simple) ? R.simple : R.heuristic;
        (mode == NeighborSelect::Simple ? R.buildSimpleS : R.buildHeuristicS) = build;
        for (int q = 0; q < std::min(10, queries); q++) h.knn(qs[q], k, efs.front(), dist);  // warm-up
        for (int ef : efs) {
            h.distCalls = 0;
            double rec = 0, s = 1e30;
            for (int pass = 0; pass < kPasses; pass++) {   // recall is identical every pass
                rec = 0;
                t = Clock::now();
                for (int q = 0; q < queries; q++) rec += recallAt(h.knn(qs[q], k, ef, dist), truth[q]);
                s = std::min(s, secs(t));
            }
            pts.push_back({ef, rec / queries, s * 1e6 / queries, (double)h.distCalls / kPasses / queries});
        }
    }
    return R;
}

} // namespace eval

} // namespace nearwise
