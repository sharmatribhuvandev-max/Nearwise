// bench.cpp — recall / latency benchmark for the Nearwise indexes.
//
// Generates clustered synthetic embeddings (Gaussian blobs, which resemble
// real embedding distributions far better than uniform noise), computes the
// exact top-k with brute force as ground truth, then measures every index:
//
//   * recall@k    fraction of the true k nearest neighbours returned
//   * latency     mean microseconds per query, and QPS
//   * dist/query  distance computations per query (hardware-independent cost)
//
// Build:  cmake --build build --target bench   (or see README)
// Run:    ./bench --n 20000 --dim 128 --queries 200 --metric cosine
//         ./bench --help

#include "nearwise/nearwise.hpp"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

using namespace nearwise;
using Clock = std::chrono::high_resolution_clock;
static double secondsSince(Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now() - t).count();
}

struct Config {
    int n = 20000, dim = 128, queries = 200, k = 10, clusters = 50;
    int M = 16, efBuild = 100;
    float spread = 0.25f;
    std::string metric = "cosine";
    std::string csv;
    std::vector<int> efs = {10, 20, 40, 80, 160, 320};
    bool skipKd = false;
};

static void usage() {
    std::cout <<
"Usage: bench [options]\n"
"  --n N           number of vectors              (default 20000)\n"
"  --dim D         dimensions                     (default 128)\n"
"  --queries Q     number of queries              (default 200)\n"
"  --k K           neighbours per query           (default 10)\n"
"  --clusters C    gaussian clusters in the data  (default 50)\n"
"  --spread S      cluster std-dev                (default 0.25)\n"
"  --metric m      cosine | euclidean | manhattan (default cosine)\n"
"  --M m           HNSW max neighbours per layer  (default 16)\n"
"  --efc e         HNSW ef_construction           (default 100)\n"
"  --ef a,b,c      HNSW ef_search sweep           (default 10,20,40,80,160,320)\n"
"  --csv file      also write results as CSV\n"
"  --skip-kd       skip KD-Tree (slow in high dimensions)\n";
}

static Config parseArgs(int argc, char** argv) {
    Config c;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::cerr << "missing value for " << a << "\n"; std::exit(1); }
            return argv[++i];
        };
        if      (a == "--n")        c.n        = std::stoi(next());
        else if (a == "--dim")      c.dim      = std::stoi(next());
        else if (a == "--queries")  c.queries  = std::stoi(next());
        else if (a == "--k")        c.k        = std::stoi(next());
        else if (a == "--clusters") c.clusters = std::stoi(next());
        else if (a == "--spread")   c.spread   = std::stof(next());
        else if (a == "--metric")   c.metric   = next();
        else if (a == "--M")        c.M        = std::stoi(next());
        else if (a == "--efc")      c.efBuild  = std::stoi(next());
        else if (a == "--csv")      c.csv      = next();
        else if (a == "--skip-kd")  c.skipKd   = true;
        else if (a == "--ef") {
            c.efs.clear();
            std::stringstream ss(next()); std::string t;
            while (std::getline(ss, t, ',')) c.efs.push_back(std::stoi(t));
        }
        else if (a == "--help" || a == "-h") { usage(); std::exit(0); }
        else { std::cerr << "unknown option " << a << "\n"; usage(); std::exit(1); }
    }
    return c;
}

using eval::recallAt;   // shared with the server's /api/bench/recall endpoint

struct Row {
    std::string index, param;
    double recall, latencyUs, qps, distPerQuery;
};

static void printRow(const Row& r) {
    std::cout << "| " << std::left << std::setw(31) << r.index
              << " | " << std::setw(8)  << r.param << std::right
              << " | " << std::setw(7)  << std::fixed << std::setprecision(3) << r.recall
              << " | " << std::setw(10) << std::setprecision(1) << r.latencyUs
              << " | " << std::setw(9)  << std::setprecision(0) << r.qps
              << " | " << std::setw(10) << std::setprecision(0) << r.distPerQuery << " |\n";
}

int main(int argc, char** argv) {
    Config cfg = parseArgs(argc, argv);
    DistFn dist = getDistFn(cfg.metric);
    std::mt19937 rng(1234);

    // ── data ───────────────────────────────────────────────────────────
    auto centers = eval::makeCenters(cfg.clusters, cfg.dim, rng);
    auto data    = eval::makeClustered(cfg.n, cfg.dim, centers, cfg.spread, rng);
    auto queries = eval::makeClustered(cfg.queries, cfg.dim, centers, cfg.spread, rng);

    std::cout << "# Nearwise benchmark\n\n"
              << "n=" << cfg.n << "  dim=" << cfg.dim << "  queries=" << cfg.queries
              << "  k=" << cfg.k << "  metric=" << cfg.metric
              << "  clusters=" << cfg.clusters << "  M=" << cfg.M
              << "  ef_construction=" << cfg.efBuild << "\n\n";

    // ── ground truth (brute force) ──────────────────────────────────────
    BruteForce bf;
    for (int i = 0; i < cfg.n; i++) bf.insert({i, "", "", data[i]});

    std::vector<Row> rows;
    std::vector<std::vector<int>> truth(cfg.queries);
    {
        // Untimed warm-up: first passes over fresh memory pay page-fault costs.
        for (int q = 0; q < std::min(10, cfg.queries); q++) bf.knn(queries[q], cfg.k, dist);
        auto t = Clock::now();
        for (int q = 0; q < cfg.queries; q++)
            for (auto& [d, id] : bf.knn(queries[q], cfg.k, dist)) truth[q].push_back(id);
        double s = secondsSince(t);
        rows.push_back({"Brute force (exact)", "-", 1.0, s * 1e6 / cfg.queries,
                        cfg.queries / s, (double)cfg.n});
    }

    // ── KD-Tree ────────────────────────────────────────────────────────
    if (!cfg.skipKd) {
        KDTree kd(cfg.dim);
        for (int i = 0; i < cfg.n; i++) kd.insert({i, "", "", data[i]});
        auto runKd = [&](bool prune, const std::string& name) {
            double rec = 0; auto t = Clock::now();
            uint64_t calls = 0;
            DistFn counted = [&](const std::vector<float>& a, const std::vector<float>& b) {
                ++calls; return dist(a, b);
            };
            for (int q = 0; q < cfg.queries; q++)
                rec += recallAt(kd.knn(queries[q], cfg.k, counted, prune), truth[q]);
            double s = secondsSince(t);
            rows.push_back({name, "-", rec / cfg.queries, s * 1e6 / cfg.queries,
                            cfg.queries / s, (double)calls / cfg.queries});
        };
        if (supportsAxisPruning(cfg.metric)) {
            runKd(true, "KD-Tree");
        } else {
            // Show why pruning is disabled for cosine: compare unsafe vs exact search.
            runKd(true,  "KD-Tree (cosine, pruned)");
            runKd(false, "KD-Tree (cosine, exact)");
        }
    }

    // ── HNSW: simple vs heuristic neighbour selection ───────────────────
    struct Built { std::string name; HNSW* h; double buildS; };
    std::vector<Built> built;
    for (auto mode : {NeighborSelect::Simple, NeighborSelect::Heuristic}) {
        auto* h = new HNSW(cfg.M, cfg.efBuild, mode);
        auto t = Clock::now();
        for (int i = 0; i < cfg.n; i++) h->insert({i, "", "", data[i]}, dist);
        double s = secondsSince(t);
        std::string name = mode == NeighborSelect::Simple ? "HNSW simple"
                                                          : "HNSW heuristic";
        for (int q = 0; q < std::min(10, cfg.queries); q++)            // warm-up
            h->knn(queries[q], cfg.k, cfg.efs.front(), dist);
        built.push_back({name, h, s});
    }

    auto runHnsw = [&](HNSW& h, const std::string& name, int ef,
                       const std::vector<std::vector<int>>& gt,
                       const std::vector<std::vector<float>>& qs) -> Row {
        double rec = 0;
        h.distCalls = 0;
        auto t = Clock::now();
        for (size_t q = 0; q < qs.size(); q++)
            rec += recallAt(h.knn(qs[q], cfg.k, ef, dist), gt[q]);
        double s = secondsSince(t);
        return {name, "ef=" + std::to_string(ef), rec / qs.size(), s * 1e6 / qs.size(),
                qs.size() / s, (double)h.distCalls / qs.size()};
    };

    for (auto& b : built)
        for (int ef : cfg.efs) rows.push_back(runHnsw(*b.h, b.name, ef, truth, queries));

    // ── print main table ────────────────────────────────────────────────
    std::cout << "## Search quality vs speed (recall@" << cfg.k << ")\n\n"
              << "| Index                           | Param    | Recall  | Latency us | QPS       | Dist/query |\n"
              << "|---------------------------------|----------|---------|------------|-----------|------------|\n";
    for (auto& r : rows) printRow(r);

    std::cout << "\n## Build time\n\n";
    for (auto& b : built)
        std::cout << "- " << b.name << ": " << std::fixed << std::setprecision(2)
                  << b.buildS << " s (" << std::setprecision(0) << cfg.n / b.buildS
                  << " inserts/s)\n";

    // ── deletion + graph repair ────────────────────────────────────────
    // Delete 10% of vectors, recompute ground truth, re-measure recall.
    HNSW& heur = *built.back().h;
    {
        int delCount = cfg.n / 10;
        std::vector<int> ids(cfg.n);
        for (int i = 0; i < cfg.n; i++) ids[i] = i;
        std::shuffle(ids.begin(), ids.end(), rng);
        std::set<int> deleted(ids.begin(), ids.begin() + delCount);

        auto t = Clock::now();
        for (int id : deleted) heur.remove(id, dist);
        double delS = secondsSince(t);

        BruteForce bf2;
        for (int i = 0; i < cfg.n; i++) if (!deleted.count(i)) bf2.insert({i, "", "", data[i]});
        std::vector<std::vector<int>> truth2(cfg.queries);
        for (int q = 0; q < cfg.queries; q++)
            for (auto& [d, id] : bf2.knn(queries[q], cfg.k, dist)) truth2[q].push_back(id);

        int ef = cfg.efs.size() > 2 ? cfg.efs[2] : cfg.efs.back();
        Row r = runHnsw(heur, "HNSW heuristic", ef, truth2, queries);
        std::cout << "\n## Deletion with graph repair\n\n"
                  << "Deleted " << delCount << " vectors in " << std::setprecision(2) << delS
                  << " s. Recall@" << cfg.k << " afterwards (ef=" << ef << "): "
                  << std::setprecision(3) << r.recall << "\n";
        rows.push_back({"HNSW heuristic after 10% delete", "ef=" + std::to_string(ef),
                        r.recall, r.latencyUs, r.qps, r.distPerQuery});

        // ── persistence round-trip ──────────────────────────────────────
        const char* path = "bench_index.bin";
        t = Clock::now();
        { std::ofstream o(path, std::ios::binary); heur.save(o); }
        double saveS = secondsSince(t);
        HNSW loaded;
        t = Clock::now();
        { std::ifstream i(path, std::ios::binary); loaded.load(i); }
        double loadS = secondsSince(t);
        std::ifstream sz(path, std::ios::binary | std::ios::ate);
        double mb = sz.tellg() / 1048576.0; sz.close();

        bool same = true;
        for (int q = 0; q < cfg.queries && same; q++)
            same = heur.knn(queries[q], cfg.k, ef, dist) == loaded.knn(queries[q], cfg.k, ef, dist);
        std::remove(path);

        std::cout << "\n## Persistence\n\n"
                  << "Saved " << loaded.size() << " nodes (" << std::setprecision(1) << mb
                  << " MB) in " << std::setprecision(3) << saveS << " s, loaded in " << loadS
                  << " s (vs " << std::setprecision(2) << built.back().buildS
                  << " s to rebuild). Loaded index returns identical results: "
                  << (same ? "YES" : "NO") << "\n";
    }

    if (!cfg.csv.empty()) {
        std::ofstream f(cfg.csv);
        f << "index,param,recall,latency_us,qps,dist_per_query,n,dim,metric\n";
        for (auto& r : rows)
            f << '"' << r.index << "\"," << r.param << ',' << r.recall << ',' << r.latencyUs
              << ',' << r.qps << ',' << r.distPerQuery << ',' << cfg.n << ',' << cfg.dim
              << ',' << cfg.metric << '\n';
        std::cout << "\nCSV written to " << cfg.csv << "\n";
    }

    for (auto& b : built) delete b.h;
    return 0;
}
