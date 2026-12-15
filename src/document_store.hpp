// DocumentStore: text chunks + embeddings indexed by HNSW, persisted to disk.
#pragma once
#include "nearwise/nearwise.hpp"
#include <cstdio>
#include <fstream>
#include <mutex>
#include <optional>
#include <unordered_map>
#ifdef _WIN32
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#endif

namespace nearwise {

struct Chunk {
    int id = 0;
    std::string title;
    std::string text;
    std::vector<float> emb;
};

// Replace `to` with `from` atomically: readers see the old file or the new
// one, never a missing or half-written file.
inline bool atomicReplace(const std::string& from, const std::string& to) {
#ifdef _WIN32
    return MoveFileExA(from.c_str(), to.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
#else
    return std::rename(from.c_str(), to.c_str()) == 0;   // atomic on POSIX
#endif
}

class DocumentStore {
public:
    static constexpr uint32_t kMagic = 0x5241454E;   // "NEAR"
    static constexpr uint32_t kVersion = 1;
    static constexpr size_t kExactBelow = 64;      // tiny sets: exact scan is cheaper

    DocumentStore() : graph_(16, 200) {}

    // Adds all chunks or none. Fails if embedding sizes disagree with each
    // other or with what is already stored (e.g. after switching models).
    std::optional<std::string> insertAll(const std::vector<Chunk>& chunks, std::vector<int>& idsOut) {
        std::lock_guard<std::mutex> lk(mu_);
        size_t want = dims_ ? (size_t)dims_ : (chunks.empty() ? 0 : chunks[0].emb.size());
        for (auto& c : chunks)
            if (c.emb.empty() || c.emb.size() != want)
                return "embedding has " + std::to_string(c.emb.size()) + " dimensions, index expects " +
                       std::to_string(want) + " (did the embedding model change?)";
        for (auto c : chunks) {
            c.id = nextId_++;
            idsOut.push_back(c.id);
            VectorItem v{c.id, c.title, "doc", c.emb};
            graph_.insert(v, cosine);
            scan_.insert(v);
            chunks_[c.id] = std::move(c);
        }
        if (!dims_) dims_ = (int)want;
        return std::nullopt;
    }

    // Top-k chunks with cosine distance <= maxDist.
    std::vector<std::pair<float, Chunk>> search(const std::vector<float>& q, int k, float maxDist = 0.7f) {
        std::lock_guard<std::mutex> lk(mu_);
        if (chunks_.empty() || (int)q.size() != dims_) return {};
        auto raw = chunks_.size() < kExactBelow ? scan_.knn(q, k, cosine) : graph_.knn(q, k, 64, cosine);
        std::vector<std::pair<float, Chunk>> out;
        for (auto& [d, id] : raw)
            if (d <= maxDist) out.push_back({d, chunks_.at(id)});
        return out;
    }

    bool remove(int id) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!chunks_.erase(id)) return false;
        graph_.remove(id, cosine);
        scan_.remove(id);
        if (chunks_.empty()) dims_ = 0;
        return true;
    }

    std::vector<Chunk> all() {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<Chunk> r;
        for (auto& [id, c] : chunks_) r.push_back(c);
        std::sort(r.begin(), r.end(), [](auto& a, auto& b) { return a.id < b.id; });
        return r;
    }

    size_t size() { std::lock_guard<std::mutex> lk(mu_); return chunks_.size(); }
    int dims()    { std::lock_guard<std::mutex> lk(mu_); return dims_; }

    // ── Persistence ──────────────────────────────────────────────────
    // Chunks and the complete HNSW graph go into one versioned binary file,
    // written to <path>.tmp and then atomically swapped into place.
    bool save(const std::string& path) {
        std::lock_guard<std::mutex> lk(mu_);
        const std::string tmp = path + ".tmp";
        {
            std::ofstream o(tmp, std::ios::binary | std::ios::trunc);
            if (!o) return false;
            bin::put<uint32_t>(o, kMagic);
            bin::put<uint32_t>(o, kVersion);
            bin::put<int32_t>(o, nextId_);
            bin::put<int32_t>(o, dims_);
            bin::put<uint32_t>(o, (uint32_t)chunks_.size());
            for (auto& [id, c] : chunks_) {
                bin::put<int32_t>(o, c.id);
                bin::putStr(o, c.title);
                bin::putStr(o, c.text);
                bin::putVec(o, c.emb);
            }
            graph_.save(o);
            o.flush();
            if (!o) return false;
        }
        return atomicReplace(tmp, path);
    }

    // Number of chunks loaded; 0 if the file doesn't exist. Throws on a
    // corrupt or incompatible file and leaves the store unchanged.
    size_t load(const std::string& path) {
        std::ifstream in(path, std::ios::binary);
        if (!in) return 0;
        if (bin::get<uint32_t>(in) != kMagic)   throw std::runtime_error("not a Nearwise data file");
        if (bin::get<uint32_t>(in) != kVersion) throw std::runtime_error("unsupported file version");
        int nextId = bin::get<int32_t>(in);
        int dims = bin::get<int32_t>(in);
        uint32_t n = bin::get<uint32_t>(in);
        std::unordered_map<int, Chunk> chunks;
        BruteForce scan;
        for (uint32_t i = 0; i < n; i++) {
            Chunk c;
            c.id = bin::get<int32_t>(in);
            c.title = bin::getStr(in);
            c.text = bin::getStr(in);
            c.emb = bin::getVec(in);
            scan.insert({c.id, c.title, "doc", c.emb});
            chunks[c.id] = std::move(c);
        }
        HNSW graph;
        graph.load(in);

        std::lock_guard<std::mutex> lk(mu_);   // commit only after a full, valid read
        nextId_ = nextId; dims_ = dims;
        chunks_ = std::move(chunks); scan_ = std::move(scan); graph_ = std::move(graph);
        return chunks_.size();
    }

private:
    std::mutex mu_;
    int nextId_ = 1;
    int dims_ = 0;
    std::unordered_map<int, Chunk> chunks_;
    HNSW graph_;
    BruteForce scan_;
};

} // namespace nearwise
