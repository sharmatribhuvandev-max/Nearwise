// Hierarchical Navigable Small World graph: approximate k-NN.
#pragma once
#include "core.hpp"
#include "serialize.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <queue>
#include <random>
#include <set>
#include <unordered_map>
#include <unordered_set>

namespace nearwise {

// =====================================================================
//  HNSW — Hierarchical Navigable Small World
//  Malkov & Yashunin, "Efficient and robust approximate nearest neighbor
//  search using Hierarchical Navigable Small World graphs" (2016/2018)
// =====================================================================

enum class NeighborSelect {
    Simple,     // keep the M closest candidates            (paper Alg. 3)
    Heuristic   // keep candidates closer to q than to any
                // already-selected neighbor (diversity)     (paper Alg. 4)
};

class HNSW {
    struct Node {
        VectorItem item;
        int maxLyr;
        std::vector<std::vector<int>> nbrs;
    };

    std::unordered_map<int, Node> G;
    int    M, M0, ef_build;
    float  mL;
    int    topLayer = -1;
    int    entryPt  = -1;
    NeighborSelect mode;
    std::mt19937 rng;

    int randLevel() {
        std::uniform_real_distribution<float> u(0.0f, 1.0f);
        float r = std::max(u(rng), 1e-9f);   // avoid log(0)
        return (int)std::floor(-std::log(r) * mL);
    }

    float d(const std::vector<float>& a, const std::vector<float>& b, DistFn& dist) {
        ++distCalls;
        return dist(a, b);
    }

    // Greedy best-first search in one layer (paper Alg. 2).
    // Returns up to ef nearest nodes found, sorted ascending by distance.
    std::vector<std::pair<float,int>> searchLayer(
        const std::vector<float>& q, int ep, int ef, int lyr, DistFn& dist)
    {
        std::unordered_set<int> vis;
        std::priority_queue<std::pair<float,int>,
            std::vector<std::pair<float,int>>, std::greater<>> cands;   // min-heap
        std::priority_queue<std::pair<float,int>> found;                // max-heap

        float d0 = d(q, G.at(ep).item.emb, dist);
        vis.insert(ep);
        cands.push({d0, ep});
        found.push({d0, ep});

        while (!cands.empty()) {
            auto [cd, cid] = cands.top(); cands.pop();
            if ((int)found.size() >= ef && cd > found.top().first) break;
            const Node& cn = G.at(cid);
            if (lyr >= (int)cn.nbrs.size()) continue;
            for (int nid : cn.nbrs[lyr]) {
                if (!vis.insert(nid).second) continue;
                auto it = G.find(nid);
                if (it == G.end()) continue;
                float nd = d(q, it->second.item.emb, dist);
                if ((int)found.size() < ef || nd < found.top().first) {
                    cands.push({nd, nid});
                    found.push({nd, nid});
                    if ((int)found.size() > ef) found.pop();
                }
            }
        }

        std::vector<std::pair<float,int>> res;
        res.reserve(found.size());
        while (!found.empty()) { res.push_back(found.top()); found.pop(); }
        std::sort(res.begin(), res.end());
        return res;
    }

    // cands must be sorted ascending by distance to the base point.
    std::vector<int> selectNbrs(const std::vector<std::pair<float,int>>& cands,
                                int maxM, DistFn& dist)
    {
        std::vector<int> r;
        if (mode == NeighborSelect::Simple) {
            for (int i = 0; i < std::min((int)cands.size(), maxM); i++)
                r.push_back(cands[i].second);
            return r;
        }
        // Heuristic (Alg. 4): accept candidate e only if it is closer to the
        // base point than to every neighbor already accepted. This spreads
        // edges across directions instead of clustering them, which keeps
        // the graph navigable between clusters.
        for (auto& [de, e] : cands) {
            if ((int)r.size() >= maxM) break;
            const auto& ee = G.at(e).item.emb;
            bool good = true;
            for (int s : r)
                if (d(ee, G.at(s).item.emb, dist) < de) { good = false; break; }
            if (good) r.push_back(e);
        }
        return r;
    }

    // Shrink a node's neighbor list at layer lc back down to maxM.
    void shrink(int nid, int lc, int maxM, DistFn& dist) {
        auto& conn = G.at(nid).nbrs[lc];
        if ((int)conn.size() <= maxM) return;
        const auto& base = G.at(nid).item.emb;
        std::vector<std::pair<float,int>> ds;
        for (int c : conn)
            if (G.count(c)) ds.push_back({d(base, G.at(c).item.emb, dist), c});
        std::sort(ds.begin(), ds.end());
        conn = selectNbrs(ds, maxM, dist);
    }

public:
    uint64_t distCalls = 0;   // distance computations (for benchmarking)

    HNSW(int m = 16, int efBuild = 200, NeighborSelect sel = NeighborSelect::Heuristic,
         unsigned seed = 42)
        : M(m), M0(2*m), ef_build(efBuild),
          mL(1.0f / std::log((float)m)), mode(sel), rng(seed) {}

    void insert(const VectorItem& item, DistFn dist) {
        int id  = item.id;
        if (G.count(id)) remove(id, dist);
        int lvl = randLevel();
        G[id]   = {item, lvl, std::vector<std::vector<int>>(lvl + 1)};

        if (entryPt == -1) { entryPt = id; topLayer = lvl; return; }

        int ep = entryPt;
        for (int lc = topLayer; lc > lvl; lc--) {
            auto W = searchLayer(item.emb, ep, 1, lc, dist);
            if (!W.empty()) ep = W[0].second;
        }
        for (int lc = std::min(topLayer, lvl); lc >= 0; lc--) {
            auto W   = searchLayer(item.emb, ep, ef_build, lc, dist);
            int maxM = (lc == 0) ? M0 : M;
            auto sel = selectNbrs(W, M, dist);
            G[id].nbrs[lc] = sel;

            for (int nid : sel) {
                auto& nn = G.at(nid);
                if ((int)nn.nbrs.size() <= lc) nn.nbrs.resize(lc + 1);
                nn.nbrs[lc].push_back(id);
                shrink(nid, lc, maxM, dist);
            }
            if (!W.empty()) ep = W[0].second;
        }
        if (lvl > topLayer) { topLayer = lvl; entryPt = id; }
    }

    std::vector<std::pair<float,int>> knn(
        const std::vector<float>& q, int k, int ef, DistFn dist)
    {
        if (entryPt == -1) return {};
        int ep = entryPt;
        for (int lc = topLayer; lc > 0; lc--) {
            auto W = searchLayer(q, ep, 1, lc, dist);
            if (!W.empty()) ep = W[0].second;
        }
        auto W = searchLayer(q, ep, std::max(ef, k), 0, dist);
        if ((int)W.size() > k) W.resize(k);
        return W;
    }

    // Delete a node and repair the graph: every node that pointed at the
    // deleted one gets reconnected using the deleted node's neighbors as
    // candidates, which keeps the graph well connected.
    void remove(int id, DistFn dist = cosine) {
        auto it = G.find(id);
        if (it == G.end()) return;
        std::vector<std::vector<int>> lost = it->second.nbrs;
        G.erase(it);

        for (auto& [nid, nd] : G) {
            for (int lc = 0; lc < (int)nd.nbrs.size(); lc++) {
                auto& conn = nd.nbrs[lc];
                auto pos = std::find(conn.begin(), conn.end(), id);
                if (pos == conn.end()) continue;
                conn.erase(pos);
                if (lc >= (int)lost.size()) continue;
                // candidate pool = current neighbors + deleted node's neighbors
                std::unordered_set<int> pool(conn.begin(), conn.end());
                for (int c : lost[lc]) if (c != nid && G.count(c)) pool.insert(c);
                std::vector<std::pair<float,int>> ds;
                for (int c : pool) ds.push_back({d(nd.item.emb, G.at(c).item.emb, dist), c});
                std::sort(ds.begin(), ds.end());
                conn = selectNbrs(ds, lc == 0 ? M0 : M, dist);
            }
        }

        if (entryPt == id) {
            entryPt = -1; topLayer = -1;
            for (auto& [nid, nd] : G)
                if (nd.maxLyr > topLayer) { topLayer = nd.maxLyr; entryPt = nid; }
        }
    }

    // ── Persistence: write/read the full graph so it need not be rebuilt ──

    void save(std::ostream& o) const {
        bin::put<uint32_t>(o, 0x57534E48);   // "HNSW"
        bin::put<int32_t>(o, M); bin::put<int32_t>(o, ef_build);
        bin::put<int32_t>(o, (int)mode);
        bin::put<int32_t>(o, topLayer); bin::put<int32_t>(o, entryPt);
        bin::put<uint32_t>(o, (uint32_t)G.size());
        for (auto& [id, nd] : G) {
            bin::put<int32_t>(o, id);
            bin::putStr(o, nd.item.metadata);
            bin::putStr(o, nd.item.category);
            bin::putVec(o, nd.item.emb);
            bin::put<int32_t>(o, nd.maxLyr);
            bin::put<uint32_t>(o, (uint32_t)nd.nbrs.size());
            for (auto& layer : nd.nbrs) {
                bin::put<uint32_t>(o, (uint32_t)layer.size());
                for (int n : layer) bin::put<int32_t>(o, n);
            }
        }
    }

    void load(std::istream& i) {
        if (bin::get<uint32_t>(i) != 0x57534E48) throw std::runtime_error("not an HNSW file");
        M = bin::get<int32_t>(i); M0 = 2 * M; ef_build = bin::get<int32_t>(i);
        mode = (NeighborSelect)bin::get<int32_t>(i);
        mL = 1.0f / std::log((float)M);
        topLayer = bin::get<int32_t>(i); entryPt = bin::get<int32_t>(i);
        uint32_t n = bin::get<uint32_t>(i);
        G.clear(); G.reserve(n);
        for (uint32_t k = 0; k < n; k++) {
            Node nd;
            nd.item.id       = bin::get<int32_t>(i);
            nd.item.metadata = bin::getStr(i);
            nd.item.category = bin::getStr(i);
            nd.item.emb      = bin::getVec(i);
            nd.maxLyr        = bin::get<int32_t>(i);
            nd.nbrs.resize(bin::get<uint32_t>(i));
            for (auto& layer : nd.nbrs) {
                layer.resize(bin::get<uint32_t>(i));
                for (auto& x : layer) x = bin::get<int32_t>(i);
            }
            G[nd.item.id] = std::move(nd);
        }
    }

    struct GraphInfo {
        int topLayer, nodeCount;
        std::vector<int> nodesPerLayer, edgesPerLayer;
        struct NV { int id; std::string metadata, category; int maxLyr; };
        struct EV { int src, dst, lyr; };
        std::vector<NV> nodes;
        std::vector<EV> edges;
    };

    GraphInfo getInfo() {
        GraphInfo gi;
        gi.topLayer  = topLayer;
        gi.nodeCount = (int)G.size();
        int maxL = std::max(topLayer + 1, 1);
        gi.nodesPerLayer.assign(maxL, 0);
        gi.edgesPerLayer.assign(maxL, 0);
        // Pruning can leave a link stored on only one side, so collect links
        // as unordered pairs instead of counting a single direction.
        std::vector<std::set<std::pair<int,int>>> links(maxL);
        for (auto& [id, nd] : G) {
            gi.nodes.push_back({id, nd.item.metadata, nd.item.category, nd.maxLyr});
            for (int lc = 0; lc <= nd.maxLyr && lc < maxL; lc++) {
                gi.nodesPerLayer[lc]++;
                if (lc < (int)nd.nbrs.size())
                    for (int nid : nd.nbrs[lc]) links[lc].insert({std::min(id, nid), std::max(id, nid)});
            }
        }
        for (int lc = 0; lc < maxL; lc++) {
            gi.edgesPerLayer[lc] = (int)links[lc].size();
            for (auto& [a, b] : links[lc]) gi.edges.push_back({a, b, lc});
        }
        return gi;
    }

    size_t size() const { return G.size(); }
};

} // namespace nearwise
