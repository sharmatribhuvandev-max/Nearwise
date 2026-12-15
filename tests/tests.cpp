// Unit tests. No framework: each TEST registers itself; CHECK records
// failures with file:line and the run exits non-zero if any check failed.
#include "nearwise/nearwise.hpp"
#include "document_store.hpp"
#include "json.hpp"
#include "text.hpp"
#include <cstdio>
#include <fstream>
#include <functional>
#include <iostream>
#include <set>
#include <sstream>
#include <tuple>

using namespace nearwise;

namespace {
struct Test { const char* name; std::function<void()> fn; };
std::vector<Test>& registry() { static std::vector<Test> t; return t; }
int failures = 0;
struct Reg { Reg(const char* n, std::function<void()> f) { registry().push_back({n, std::move(f)}); } };
}

#define TEST(name) static void name(); static Reg reg_##name(#name, name); static void name()
#define CHECK(cond) do { if (!(cond)) { failures++; \
    std::cerr << "  FAIL " << __FILE__ << ":" << __LINE__ << "  " #cond "\n"; } } while (0)
#define CHECK_NEAR(a, b, eps) CHECK(std::fabs((double)(a) - (double)(b)) <= (eps))
#define CHECK_THROWS(expr) do { bool threw = false; try { (void)(expr); } catch (...) { threw = true; } \
    CHECK(threw && "expected exception: " #expr); } while (0)

// ── helpers ──────────────────────────────────────────────────────────
static std::vector<std::vector<float>> clustered(int n, int dim, unsigned seed) {
    std::mt19937 rng(seed);
    auto centers = eval::makeCenters(20, dim, rng);
    return eval::makeClustered(n, dim, centers, 0.25f, rng);
}

static double meanRecall(HNSW& h, BruteForce& bf, const std::vector<std::vector<float>>& qs,
                         int k, int ef, DistFn dist) {
    double r = 0;
    for (auto& q : qs) {
        std::vector<int> truth;
        for (auto& [d, id] : bf.knn(q, k, dist)) truth.push_back(id);
        r += eval::recallAt(h.knn(q, k, ef, dist), truth);
    }
    return r / qs.size();
}

// ── metrics ──────────────────────────────────────────────────────────
TEST(metrics_known_values) {
    std::vector<float> a{1, 0, 0}, b{0, 1, 0}, c{2, 0, 0};
    CHECK_NEAR(euclidean(a, b), std::sqrt(2.0), 1e-6);
    CHECK_NEAR(manhattan(a, b), 2.0, 1e-6);
    CHECK_NEAR(cosine(a, b), 1.0, 1e-6);      // orthogonal
    CHECK_NEAR(cosine(a, c), 0.0, 1e-6);      // same direction, different length
    CHECK_NEAR(cosine(a, {0, 0, 0}), 1.0, 1e-6);  // zero vector is defined, not NaN
}

TEST(axis_pruning_only_for_lp_metrics) {
    CHECK(supportsAxisPruning("euclidean"));
    CHECK(supportsAxisPruning("manhattan"));
    CHECK(!supportsAxisPruning("cosine"));
}

// ── brute force / KD-Tree ────────────────────────────────────────────
TEST(bruteforce_returns_sorted_k) {
    BruteForce bf;
    for (int i = 0; i < 10; i++) bf.insert({i, "", "", {(float)i}});
    auto r = bf.knn({3.2f}, 3, euclidean);
    CHECK(r.size() == 3);
    CHECK(r[0].second == 3 && r[1].second == 4 && r[2].second == 2);
    CHECK(bf.knn({0}, 50, euclidean).size() == 10);   // k > n
}

TEST(kdtree_exact_for_all_metrics) {
    auto data = clustered(1500, 8, 7), qs = clustered(60, 8, 8);
    for (std::string m : {"euclidean", "manhattan", "cosine"}) {
        DistFn dist = getDistFn(m);
        BruteForce bf; KDTree kd(8);
        for (int i = 0; i < (int)data.size(); i++) { bf.insert({i, "", "", data[i]}); kd.insert({i, "", "", data[i]}); }
        for (auto& q : qs) {
            auto a = bf.knn(q, 5, dist), b = kd.knn(q, 5, dist, supportsAxisPruning(m));
            CHECK(a.size() == b.size());
            for (size_t i = 0; i < a.size(); i++) CHECK_NEAR(a[i].first, b[i].first, 1e-5);
        }
    }
}

// Regression: axis pruning under cosine distance drops true neighbours.
TEST(kdtree_cosine_pruning_is_unsafe) {
    auto data = clustered(3000, 32, 11), qs = clustered(50, 32, 12);
    BruteForce bf; KDTree kd(32);
    for (int i = 0; i < (int)data.size(); i++) { bf.insert({i, "", "", data[i]}); kd.insert({i, "", "", data[i]}); }
    double pruned = 0;
    for (auto& q : qs) {
        std::vector<int> truth;
        for (auto& [d, id] : bf.knn(q, 10, cosine)) truth.push_back(id);
        pruned += eval::recallAt(kd.knn(q, 10, cosine, true), truth);
    }
    CHECK(pruned / qs.size() < 0.9);
}

// ── HNSW ─────────────────────────────────────────────────────────────
TEST(hnsw_heuristic_beats_simple_on_clustered_data) {
    auto data = clustered(4000, 32, 21), qs = clustered(100, 32, 22);
    BruteForce bf;
    HNSW simple(16, 100, NeighborSelect::Simple), heur(16, 100, NeighborSelect::Heuristic);
    for (int i = 0; i < (int)data.size(); i++) {
        VectorItem v{i, "", "", data[i]};
        bf.insert(v); simple.insert(v, cosine); heur.insert(v, cosine);
    }
    double rs = meanRecall(simple, bf, qs, 10, 40, cosine);
    double rh = meanRecall(heur, bf, qs, 10, 40, cosine);
    double rh2 = meanRecall(heur, bf, qs, 10, 160, cosine);
    double rs2 = meanRecall(simple, bf, qs, 10, 160, cosine);
    std::cout << "        recall@10  ef=40: simple " << rs << " heuristic " << rh
              << " | ef=160: simple " << rs2 << " heuristic " << rh2 << "\n";
    CHECK(rh > rs + 0.1);     // clearly better at the same search budget
    CHECK(rh2 > rs2);         // and still better with a larger budget
    CHECK(rh2 >= 0.95);       // more budget gets the heuristic graph to high recall
}

TEST(hnsw_handles_tiny_and_empty_graphs) {
    HNSW h;
    CHECK(h.knn({1, 2}, 3, 10, euclidean).empty());
    h.insert({7, "", "", {1, 2}}, euclidean);
    auto r = h.knn({0, 0}, 3, 10, euclidean);
    CHECK(r.size() == 1 && r[0].second == 7);
    h.remove(7, euclidean);
    CHECK(h.size() == 0 && h.knn({0, 0}, 1, 10, euclidean).empty());
}

TEST(hnsw_remove_repairs_graph) {
    auto data = clustered(3000, 16, 31), qs = clustered(80, 16, 32);
    HNSW h(16, 100);
    for (int i = 0; i < (int)data.size(); i++) h.insert({i, "", "", data[i]}, euclidean);
    std::set<int> gone;
    for (int i = 0; i < (int)data.size(); i += 4) { h.remove(i, euclidean); gone.insert(i); }  // 25%
    BruteForce bf;
    for (int i = 0; i < (int)data.size(); i++) if (!gone.count(i)) bf.insert({i, "", "", data[i]});
    for (auto& q : qs)
        for (auto& [d, id] : h.knn(q, 10, 64, euclidean)) CHECK(!gone.count(id));
    CHECK(meanRecall(h, bf, qs, 10, 64, euclidean) >= 0.9);
    CHECK(h.size() == data.size() - gone.size());
}

TEST(hnsw_reinsert_same_id_replaces) {
    HNSW h;
    h.insert({1, "", "", {0, 0}}, euclidean);
    h.insert({2, "", "", {5, 5}}, euclidean);
    h.insert({1, "", "", {10, 10}}, euclidean);   // move id 1
    CHECK(h.size() == 2);
    CHECK(h.knn({10, 10}, 1, 10, euclidean)[0].second == 1);
}

TEST(hnsw_save_load_roundtrip) {
    auto data = clustered(1000, 16, 41), qs = clustered(30, 16, 42);
    HNSW h(12, 80);
    for (int i = 0; i < (int)data.size(); i++) h.insert({i, "m" + std::to_string(i), "c", data[i]}, cosine);
    std::stringstream buf;
    h.save(buf);
    HNSW g;
    g.load(buf);
    CHECK(g.size() == h.size());
    for (auto& q : qs) CHECK(h.knn(q, 5, 40, cosine) == g.knn(q, 5, 40, cosine));
}

TEST(hnsw_info_counts_each_link_once) {
    HNSW h;
    h.insert({1, "", "", {0, 0}}, euclidean);
    h.insert({2, "", "", {1, 0}}, euclidean);
    CHECK(h.getInfo().edgesPerLayer[0] == 1);   // stored on both sides, counted once

    HNSW big(4, 40);                            // small M: pruning leaves one-sided links
    auto data = clustered(400, 8, 61);
    for (int i = 0; i < (int)data.size(); i++) big.insert({i, "", "", data[i]}, euclidean);
    auto gi = big.getInfo();
    std::set<std::tuple<int,int,int>> unique;
    for (auto& e : gi.edges) { CHECK(e.src < e.dst); unique.insert({e.src, e.dst, e.lyr}); }
    CHECK(unique.size() == gi.edges.size());
    CHECK(gi.edgesPerLayer[0] >= (int)data.size() - 1);   // enough links to connect every node
}

TEST(hnsw_load_rejects_garbage) {
    std::stringstream bad("definitely not an index");
    HNSW h;
    CHECK_THROWS(h.load(bad));
}

// ── JSON ─────────────────────────────────────────────────────────────
TEST(json_parses_nested_values) {
    auto v = json::parse(R"({"a":1.5,"b":[true,false,null],"c":{"d":"x"},"e":-2e3})");
    CHECK_NEAR(v["a"].num(), 1.5, 1e-12);
    CHECK(v["b"].arr().size() == 3 && v["b"].arr()[2].isNull());
    CHECK(v["c"]["d"].str() == "x");
    CHECK_NEAR(v["e"].num(), -2000, 1e-9);
    CHECK(v["missing"].isNull());
    CHECK(v.getInt("missing", 42) == 42);
}

TEST(json_string_escapes_and_unicode) {
    auto v = json::parse(R"({"s":"q\"uote\\ \n tab\t \u00e9 \ud83d\ude00", "title": "has \"title\" inside"})");
    CHECK(v["s"].str() == "q\"uote\\ \n tab\t \xC3\xA9 \xF0\x9F\x98\x80");
    CHECK(v["title"].str() == "has \"title\" inside");
}

// A key lookup must not be fooled by a value that equals the key name.
TEST(json_value_equal_to_key_name) {
    auto v = json::parse(R"({"text":"title","k":"oops","title":"Real"})");
    CHECK(v["title"].str() == "Real");
}

TEST(json_rejects_malformed_input) {
    for (const char* bad : {"", "{", "{\"a\":}", "[1,]", "{\"a\":1}x", "\"unterminated",
                            "{\"a\":tru}", "[1 2]", "\"\\x\"", "\"\\ud800\"", "01a"})
        CHECK_THROWS(json::parse(bad));
    std::string deep(1000, '[');
    CHECK_THROWS(json::parse(deep));   // depth limit, no stack overflow
}

TEST(json_writer_roundtrip) {
    json::Writer w;
    w.beginObject().field("s", std::string("a\"b\\c\n\x01")).field("n", 3).field("f", 0.5, 2)
     .key("v").value(std::vector<float>{1, 2}).key("e").beginArray().endArray().endObject();
    CHECK(w.str() == R"({"s":"a\"b\\c\n\u0001","n":3,"f":0.50,"v":[1.0000,2.0000],"e":[]})");
    auto back = json::parse(w.str());
    CHECK(back["s"].str() == "a\"b\\c\n\x01");
    CHECK(back.getFloats("v") == std::vector<float>({1, 2}));
}

// ── text ─────────────────────────────────────────────────────────────
TEST(chunker_overlaps_and_covers_everything) {
    std::string s;
    for (int i = 0; i < 600; i++) s += "w" + std::to_string(i) + " ";
    auto c = text::chunkWords(s, 250, 30);
    CHECK(c.size() == 3);                                  // 0-249, 220-469, 440-599
    CHECK(c[1].rfind("w220 ", 0) == 0);
    CHECK(c[2].find("w599") != std::string::npos);
    CHECK(text::chunkWords("just a few words").size() == 1);
    CHECK(text::chunkWords("   ").empty());
}

TEST(utf8_prefix_never_splits_a_character) {
    const std::string hindi = "\xE0\xA4\xA8\xE0\xA4\xAE";   // two 3-byte characters
    CHECK(text::utf8Prefix(hindi, 6) == hindi);
    for (size_t n : {3, 4, 5}) CHECK(text::utf8Prefix(hindi, n) == hindi.substr(0, 3));
    CHECK(text::utf8Prefix(hindi, 2).empty());
    CHECK(text::utf8Prefix("plain", 3) == "pla");
}

TEST(demo_embedder_groups_topics) {
    auto norm = [](const std::vector<float>& v) { float s = 0; for (float x : v) s += x * x; return std::sqrt(s); };
    auto rocket = text::embedDemo("rocket launch to orbit");
    auto galaxy = text::embedDemo("telescope sees a galaxy");
    auto piano  = text::embedDemo("piano chords");
    CHECK((int)rocket.size() == text::demoDims());
    CHECK_NEAR(norm(rocket), 1.0, 1e-5);
    CHECK(cosine(rocket, galaxy) < cosine(rocket, piano));
    CHECK(text::embedDemo("Rocket!") == text::embedDemo("rocket"));   // deterministic, case-insensitive
    CHECK(text::tokenize("Mars-rover's 2nd") == std::vector<std::string>({"mars", "rover", "s", "2nd"}));
}

// ── document store ───────────────────────────────────────────────────
TEST(document_store_rejects_mixed_dimensions_atomically) {
    DocumentStore ds;
    std::vector<int> ids;
    CHECK(!ds.insertAll({{0, "a", "x", {1, 0, 0}}}, ids));
    ids.clear();
    auto err = ds.insertAll({{0, "b", "y", {0, 1, 0}}, {0, "c", "z", {1, 1}}}, ids);
    CHECK(err.has_value());
    CHECK(ids.empty() && ds.size() == 1);   // nothing from the failed batch was stored
}

TEST(document_store_persists_and_restores) {
    const std::string path = "test_store.bin";
    std::remove(path.c_str());
    DocumentStore a;
    std::vector<int> ids;
    std::vector<Chunk> chunks;
    auto data = clustered(200, 8, 51);
    for (int i = 0; i < 200; i++) chunks.push_back({0, "t" + std::to_string(i), "body", data[i]});
    CHECK(!a.insertAll(chunks, ids));
    a.remove(ids[5]);
    CHECK(a.save(path));
    CHECK(a.save(path));   // overwriting an existing file must work too

    DocumentStore b;
    CHECK(b.load(path) == 199);
    CHECK(b.dims() == 8);
    auto hit = b.search(data[10], 1, 2.0f);
    CHECK(!hit.empty() && hit[0].second.title == "t10");
    CHECK(b.search(data[5], 1, 0.0f).empty() || b.search(data[5], 1, 0.0f)[0].second.id != ids[5]);

    { std::ofstream(path, std::ios::binary | std::ios::trunc) << "corrupt"; }
    CHECK_THROWS(b.load(path));
    CHECK(b.size() == 199);   // failed load leaves the store untouched
    std::remove(path.c_str());
    CHECK(DocumentStore().load("does_not_exist.bin") == 0);
}

int main() {
    int passed = 0;
    for (auto& t : registry()) {
        int before = failures;
        t.fn();
        bool ok = failures == before;
        passed += ok;
        std::cout << (ok ? "  ok    " : "  FAILED ") << t.name << "\n";
    }
    std::cout << "\n" << passed << "/" << registry().size() << " tests passed\n";
    return failures ? 1 : 0;
}
