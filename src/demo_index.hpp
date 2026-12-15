// DemoIndex: small in-memory collection searchable by all three indexes,
// used by the Explore view to compare algorithms side by side.
#pragma once
#include "nearwise/nearwise.hpp"
#include "text.hpp"
#include <chrono>
#include <map>
#include <mutex>
#include <unordered_map>

namespace nearwise {

class DemoIndex {
public:
    static constexpr const char* kMetrics[] = {"cosine", "euclidean", "manhattan"};

    explicit DemoIndex(int dims) : dims_(dims), kd_(dims) {
        // An HNSW graph is only navigable under the metric it was built
        // with, so keep one graph per metric instead of searching a cosine
        // graph with Euclidean distance.
        for (const char* m : kMetrics) graphs_.emplace(m, HNSW(8, 100));
    }

    int dims() const { return dims_; }

    int insert(const std::string& text, const std::string& category, const std::vector<float>& emb) {
        std::lock_guard<std::mutex> lk(mu_);
        VectorItem v{nextId_++, text, category, emb};
        items_[v.id] = v;
        bf_.insert(v);
        kd_.insert(v);
        for (auto& [m, g] : graphs_) g.insert(v, getDistFn(m));
        return v.id;
    }

    void seed() {
        for (const auto& s : text::seedItems()) insert(s.text, s.topic, text::embedDemo(s.text));
    }

    bool remove(int id) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!items_.erase(id)) return false;
        bf_.remove(id);
        for (auto& [m, g] : graphs_) g.remove(id, getDistFn(m));
        std::vector<VectorItem> rest;
        for (auto& [i, v] : items_) rest.push_back(v);
        kd_.rebuild(rest);   // KD-Trees don't support deletion; rebuild (tiny set)
        return true;
    }

    struct Hit { VectorItem item; float dist; };
    struct Result { std::vector<Hit> hits; double micros; };

    Result search(const std::vector<float>& q, int k, const std::string& metric, const std::string& algo) {
        std::lock_guard<std::mutex> lk(mu_);
        DistFn dist = getDistFn(metric);
        auto t0 = std::chrono::steady_clock::now();
        std::vector<std::pair<float, int>> raw;
        if (algo == "bruteforce")  raw = bf_.knn(q, k, dist);
        else if (algo == "kdtree") raw = kd_.knn(q, k, dist, supportsAxisPruning(metric));
        else                       raw = graph(metric).knn(q, k, 50, dist);
        double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        Result r{{}, us};
        for (auto& [d, id] : raw) {
            auto it = items_.find(id);
            if (it != items_.end()) r.hits.push_back({it->second, d});
        }
        return r;
    }

    // Microseconds per index for the same query (median of `reps` runs).
    std::map<std::string, double> timeAll(const std::vector<float>& q, int k, const std::string& metric,
                                          int reps = 15) {
        std::lock_guard<std::mutex> lk(mu_);
        DistFn dist = getDistFn(metric);
        auto median = [&](auto&& fn) {
            std::vector<double> t;
            for (int i = 0; i < reps; i++) {
                auto t0 = std::chrono::steady_clock::now();
                fn();
                t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
            }
            std::sort(t.begin(), t.end());
            return t[t.size() / 2];
        };
        return {
            {"bruteforce", median([&] { bf_.knn(q, k, dist); })},
            {"kdtree",     median([&] { kd_.knn(q, k, dist, supportsAxisPruning(metric)); })},
            {"hnsw",       median([&] { graph(metric).knn(q, k, 50, dist); })},
        };
    }

    std::vector<VectorItem> all() {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<VectorItem> r;
        for (auto& [id, v] : items_) r.push_back(v);
        std::sort(r.begin(), r.end(), [](auto& a, auto& b) { return a.id < b.id; });
        return r;
    }

    HNSW::GraphInfo graphInfo(const std::string& metric = "cosine") {
        std::lock_guard<std::mutex> lk(mu_);
        return graph(metric).getInfo();
    }

    size_t size() {
        std::lock_guard<std::mutex> lk(mu_);
        return items_.size();
    }

private:
    HNSW& graph(const std::string& metric) {
        auto it = graphs_.find(metric);
        return it != graphs_.end() ? it->second : graphs_.at("cosine");
    }

    int dims_;
    std::mutex mu_;
    int nextId_ = 1;
    std::unordered_map<int, VectorItem> items_;
    BruteForce bf_;
    KDTree kd_;
    std::map<std::string, HNSW> graphs_;
};

} // namespace nearwise
