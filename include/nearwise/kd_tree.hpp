// KD-Tree: exact k-NN with axis-aligned space partitioning.
#pragma once
#include "core.hpp"
#include <algorithm>
#include <queue>

namespace nearwise {

// =====================================================================
//  KD-TREE
// =====================================================================

struct KDNode {
    VectorItem item;
    KDNode* left  = nullptr;
    KDNode* right = nullptr;
    explicit KDNode(const VectorItem& v) : item(v) {}
};

class KDTree {
    KDNode* root = nullptr;
    int dims;

    void destroy(KDNode* n) {
        if (!n) return;
        destroy(n->left); destroy(n->right); delete n;
    }

    KDNode* ins(KDNode* n, const VectorItem& v, int d) {
        if (!n) return new KDNode(v);
        int ax = d % dims;
        if (v.emb[ax] < n->item.emb[ax]) n->left  = ins(n->left,  v, d+1);
        else                              n->right = ins(n->right, v, d+1);
        return n;
    }

    void knn(KDNode* n, const std::vector<float>& q, int k, int d, DistFn& dist,
             bool prune, std::priority_queue<std::pair<float,int>>& heap)
    {
        if (!n) return;
        float dn = dist(q, n->item.emb);
        if ((int)heap.size() < k || dn < heap.top().first) {
            heap.push({dn, n->item.id});
            if ((int)heap.size() > k) heap.pop();
        }
        int ax = d % dims;
        float diff = q[ax] - n->item.emb[ax];
        KDNode* closer  = diff < 0 ? n->left  : n->right;
        KDNode* farther = diff < 0 ? n->right : n->left;
        knn(closer, q, k, d+1, dist, prune, heap);
        // Skip the far side only when the axis gap provably exceeds the
        // current k-th best distance (valid for L1/L2 metrics only).
        if (!prune || (int)heap.size() < k || std::abs(diff) < heap.top().first)
            knn(farther, q, k, d+1, dist, prune, heap);
    }

public:
    explicit KDTree(int d) : dims(d) {}
    ~KDTree() { destroy(root); }
    KDTree(const KDTree&) = delete;
    KDTree& operator=(const KDTree&) = delete;

    void insert(const VectorItem& v) { root = ins(root, v, 0); }

    // prune=false makes the search exact for any metric (visits every node).
    std::vector<std::pair<float,int>> knn(
        const std::vector<float>& q, int k, DistFn dist, bool prune = true)
    {
        std::priority_queue<std::pair<float,int>> heap;
        knn(root, q, k, 0, dist, prune, heap);
        std::vector<std::pair<float,int>> r;
        while (!heap.empty()) { r.push_back(heap.top()); heap.pop(); }
        std::sort(r.begin(), r.end());
        return r;
    }

    void rebuild(const std::vector<VectorItem>& items) {
        destroy(root); root = nullptr;
        for (auto& v : items) insert(v);
    }
};

} // namespace nearwise
