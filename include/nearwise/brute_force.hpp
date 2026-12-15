// Exact k-NN by linear scan; the ground truth for every benchmark.
#pragma once
#include "core.hpp"
#include <algorithm>

namespace nearwise {

// =====================================================================
//  BRUTE FORCE
// =====================================================================

class BruteForce {
public:
    std::vector<VectorItem> items;

    void insert(const VectorItem& v) { items.push_back(v); }

    std::vector<std::pair<float,int>> knn(
        const std::vector<float>& q, int k, DistFn dist) const
    {
        std::vector<std::pair<float,int>> r;
        r.reserve(items.size());
        for (auto& v : items) r.push_back({dist(q, v.emb), v.id});
        k = std::min(k, (int)r.size());
        std::partial_sort(r.begin(), r.begin() + k, r.end());
        r.resize(k);
        return r;
    }

    void remove(int id) {
        items.erase(std::remove_if(items.begin(), items.end(),
            [id](const VectorItem& v){ return v.id == id; }), items.end());
    }

    void clear() { items.clear(); }
};

} // namespace nearwise
