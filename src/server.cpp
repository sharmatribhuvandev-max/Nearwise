// Nearwise HTTP server: REST API + static web UI.
#include "httplib.h"   // must precede <windows.h> (pulled in by document_store.hpp)
#include "demo_index.hpp"
#include "document_store.hpp"
#include "json.hpp"
#include "ollama_client.hpp"
#include "text.hpp"
#include <cstdlib>
#include <iostream>
#include <sstream>

using namespace nearwise;

namespace {

struct Config {
    std::string host = "127.0.0.1";   // loopback by default; Docker sets 0.0.0.0
    int port = 8080;
    std::string dataPath = "nearwise_docs.bin";
    std::string webDir = "web";

    static Config fromEnv() {
        Config c;
        auto env = [](const char* k) -> const char* { return std::getenv(k); };
        if (auto v = env("NEARWISE_HOST")) c.host = v;
        if (auto v = env("NEARWISE_PORT")) c.port = std::atoi(v);
        if (auto v = env("NEARWISE_DATA")) c.dataPath = v;
        if (auto v = env("NEARWISE_WEB"))  c.webDir = v;
        return c;
    }
};

// ── HTTP helpers ─────────────────────────────────────────────────────

void sendJson(httplib::Response& res, const json::Writer& w, int status = 200) {
    res.status = status;
    res.set_content(w.str(), "application/json");
}

void sendError(httplib::Response& res, int status, const std::string& message) {
    json::Writer w;
    w.beginObject().field("error", message).endObject();
    sendJson(res, w, status);
}

// Parses the request body as a JSON object, or replies 400 and returns null.
std::optional<json::Value> jsonBody(const httplib::Request& req, httplib::Response& res) {
    try {
        auto v = json::parse(req.body);
        if (v.isObject()) return v;
        sendError(res, 400, "request body must be a JSON object");
    } catch (const json::ParseError& e) {
        sendError(res, 400, std::string("invalid JSON: ") + e.what());
    }
    return std::nullopt;
}

// True if the request was sent by a page from a different host or port.
bool crossOrigin(const httplib::Request& req) {
    if (!req.has_header("Origin")) return false;   // same-origin GET, curl, scripts
    std::string origin = req.get_header_value("Origin");
    auto scheme = origin.find("://");
    return scheme == std::string::npos || origin.substr(scheme + 3) != req.get_header_value("Host");
}

// Numeric id from a route match; -1 (never a valid id) if it doesn't fit in an int.
int idFrom(const std::string& digits) {
    try { return std::stoi(digits); } catch (const std::out_of_range&) { return -1; }
}

int intParam(const httplib::Request& req, const char* key, int def, int lo, int hi) {
    int v = def;
    if (req.has_param(key)) {
        try { v = std::stoi(req.get_param_value(key)); } catch (...) {}
    }
    return std::clamp(v, lo, hi);
}

std::string metricParam(const httplib::Request& req) {
    std::string m = req.get_param_value("metric");
    return (m == "euclidean" || m == "manhattan") ? m : "cosine";
}

// Query vector from ?q=<text> (embedded server-side) or ?v=<f1,f2,...>.
std::vector<float> queryVector(const httplib::Request& req, int dims) {
    if (req.has_param("q")) return text::embedDemo(req.get_param_value("q"));
    std::vector<float> v;
    std::stringstream ss(req.get_param_value("v"));
    for (std::string t; std::getline(ss, t, ',');) {
        try { v.push_back(std::stof(t)); } catch (...) { return {}; }
    }
    return (int)v.size() == dims ? v : std::vector<float>{};
}

void writeItem(json::Writer& w, const VectorItem& v) {
    w.beginObject().field("id", v.id).field("text", v.metadata).field("category", v.category)
     .key("embedding").value(v.emb).endObject();
}

std::string ragPrompt(const std::string& question, const std::vector<std::pair<float, Chunk>>& hits) {
    std::ostringstream p;
    p << "Answer the question using only the numbered sources below. Cite sources inline "
         "like [1] or [2]. If the sources do not contain the answer, say so in one sentence "
         "instead of guessing.\n\n";
    for (size_t i = 0; i < hits.size(); i++)
        p << "[" << i + 1 << "] " << hits[i].second.title << "\n" << hits[i].second.text << "\n\n";
    p << "Question: " << question << "\nAnswer:";
    return p.str();
}

void writeSources(json::Writer& w, const std::vector<std::pair<float, Chunk>>& hits, bool withText) {
    w.key("sources").beginArray();
    for (auto& [d, c] : hits) {
        w.beginObject().field("id", c.id).field("title", c.title).field("distance", (double)d, 4);
        if (withText) w.field("text", c.text);
        w.endObject();
    }
    w.endArray();
}

} // namespace

int main() {
    std::cout.setf(std::ios::unitbuf);   // flush log lines immediately (Docker logs)
    const Config cfg = Config::fromEnv();
    OllamaClient ollama(OllamaConfig::fromEnv());
    DemoIndex demo(text::demoDims());
    demo.seed();
    DocumentStore docs;

    try {
        if (size_t n = docs.load(cfg.dataPath))
            std::cout << "Restored " << n << " chunks from " << cfg.dataPath << "\n";
    } catch (const std::exception& e) {
        std::cerr << "warning: ignoring " << cfg.dataPath << " (" << e.what() << ")\n";
    }
    auto persist = [&] {
        if (!docs.save(cfg.dataPath)) std::cerr << "warning: could not write " << cfg.dataPath << "\n";
    };

    httplib::Server svr;
    svr.set_payload_max_length(8 * 1024 * 1024);
    // The API has no login, so only pages served by this server may call it.
    // Browsers attach an Origin header to cross-site requests; without this
    // check any website open in the browser could change local documents.
    svr.set_pre_routing_handler([](const httplib::Request& req, httplib::Response& res) {
        if (!crossOrigin(req)) return httplib::Server::HandlerResponse::Unhandled;
        sendError(res, 403, "cross-origin requests are not allowed");
        return httplib::Server::HandlerResponse::Handled;
    });

    // ── Status ───────────────────────────────────────────────────────
    svr.Get("/api/status", [&](const httplib::Request&, httplib::Response& res) {
        json::Writer w;
        w.beginObject()
         .field("ollama", ollama.available())
         .field("embedModel", ollama.config().embedModel)
         .field("genModel", ollama.config().genModel)
         .field("chunks", docs.size()).field("chunkDims", docs.dims())
         .field("demoItems", demo.size()).field("demoDims", demo.dims())
         .endObject();
        sendJson(res, w);
    });

    // ── Demo collection (Explore view) ───────────────────────────────
    svr.Get("/api/demo/items", [&](const httplib::Request&, httplib::Response& res) {
        json::Writer w;
        w.beginArray();
        for (auto& v : demo.all()) writeItem(w, v);
        w.endArray();
        sendJson(res, w);
    });

    svr.Post("/api/demo/items", [&](const httplib::Request& req, httplib::Response& res) {
        auto body = jsonBody(req, res);
        if (!body) return;
        std::string txt = body->getString("text");
        std::string cat = body->getString("category", "custom");
        if (txt.empty()) return sendError(res, 400, "\"text\" is required");
        int id = demo.insert(txt, cat, text::embedDemo(txt));
        json::Writer w;
        w.beginObject().field("id", id).endObject();
        sendJson(res, w, 201);
    });

    svr.Delete(R"(/api/demo/items/(\d+))", [&](const httplib::Request& req, httplib::Response& res) {
        if (!demo.remove(idFrom(req.matches[1]))) return sendError(res, 404, "no such item");
        res.status = 204;
    });

    svr.Get("/api/demo/search", [&](const httplib::Request& req, httplib::Response& res) {
        auto q = queryVector(req, demo.dims());
        if (q.empty()) return sendError(res, 400, "provide ?q=<text> or ?v=<" + std::to_string(demo.dims()) + " floats>");
        std::string metric = metricParam(req), algo = req.get_param_value("algo");
        if (algo != "bruteforce" && algo != "kdtree") algo = "hnsw";
        auto r = demo.search(q, intParam(req, "k", 5, 1, 50), metric, algo);
        json::Writer w;
        w.beginObject().field("algo", algo).field("metric", metric)
         .field("micros", r.micros, 1).key("query").value(q).key("results").beginArray();
        for (auto& h : r.hits) {
            w.beginObject().field("id", h.item.id).field("text", h.item.metadata)
             .field("category", h.item.category).field("distance", (double)h.dist, 5).endObject();
        }
        w.endArray().endObject();
        sendJson(res, w);
    });

    svr.Get("/api/demo/timing", [&](const httplib::Request& req, httplib::Response& res) {
        auto q = queryVector(req, demo.dims());
        if (q.empty()) return sendError(res, 400, "provide ?q=<text>");
        auto t = demo.timeAll(q, intParam(req, "k", 5, 1, 50), metricParam(req));
        json::Writer w;
        w.beginObject();
        for (auto& [name, us] : t) w.field(name, us, 2);
        w.field("items", demo.size()).endObject();
        sendJson(res, w);
    });

    svr.Get("/api/demo/graph", [&](const httplib::Request& req, httplib::Response& res) {
        auto gi = demo.graphInfo(metricParam(req));
        json::Writer w;
        w.beginObject().field("topLayer", gi.topLayer).key("layers").beginArray();
        for (size_t l = 0; l < gi.nodesPerLayer.size(); l++)
            w.beginObject().field("nodes", gi.nodesPerLayer[l]).field("edges", gi.edgesPerLayer[l]).endObject();
        w.endArray().endObject();
        sendJson(res, w);
    });

    // ── Recall benchmark ─────────────────────────────────────────────
    static std::mutex benchMu;   // one sweep at a time; each one is CPU-heavy
    svr.Get("/api/bench/recall", [&](const httplib::Request& req, httplib::Response& res) {
        std::unique_lock<std::mutex> lk(benchMu, std::try_to_lock);
        if (!lk.owns_lock()) return sendError(res, 429, "a benchmark is already running");
        auto R = eval::recallSweep(intParam(req, "n", 5000, 500, 20000),
                                   intParam(req, "dim", 64, 8, 256), metricParam(req));
        auto series = [&](json::Writer& w, const char* name, const std::vector<eval::SweepPoint>& pts) {
            w.key(name).beginArray();
            for (auto& p : pts)
                w.beginObject().field("ef", p.ef).field("recall", p.recall, 4)
                 .field("micros", p.latencyUs, 1).field("distances", p.distPerQuery, 1).endObject();
            w.endArray();
        };
        json::Writer w;
        w.beginObject().field("n", R.n).field("dim", R.dim).field("queries", R.queries).field("k", R.k)
         .field("metric", R.metric).field("bruteMicros", R.bruteUs, 1)
         .field("kdPrunedRecall", R.kdOldRecall, 4).field("kdExactRecall", R.kdFixedRecall, 4)
         .field("buildSimpleS", R.buildSimpleS, 3).field("buildHeuristicS", R.buildHeuristicS, 3);
        series(w, "simple", R.simple);
        series(w, "heuristic", R.heuristic);
        w.endObject();
        sendJson(res, w);
    });

    // ── Documents + RAG ──────────────────────────────────────────────
    svr.Post("/api/docs", [&](const httplib::Request& req, httplib::Response& res) {
        auto body = jsonBody(req, res);
        if (!body) return;
        std::string title = body->getString("title"), txt = body->getString("text");
        if (title.empty() || txt.empty()) return sendError(res, 400, "\"title\" and \"text\" are required");

        auto pieces = text::chunkWords(txt, 250, 30);
        std::vector<Chunk> chunks;
        for (size_t i = 0; i < pieces.size(); i++) {     // embed everything first: all-or-nothing
            auto emb = ollama.embed(pieces[i]);
            if (!emb.error.empty()) return sendError(res, 503, "embedding failed: " + emb.error);
            std::string t = pieces.size() > 1
                ? title + " (" + std::to_string(i + 1) + "/" + std::to_string(pieces.size()) + ")" : title;
            chunks.push_back({0, t, pieces[i], std::move(emb.vec)});
        }
        std::vector<int> ids;
        if (auto err = docs.insertAll(chunks, ids)) return sendError(res, 409, *err);
        persist();
        json::Writer w;
        w.beginObject().key("ids").beginArray();
        for (int id : ids) w.value(id);
        w.endArray().field("dims", docs.dims()).endObject();
        sendJson(res, w, 201);
    });

    svr.Get("/api/docs", [&](const httplib::Request&, httplib::Response& res) {
        json::Writer w;
        w.beginArray();
        for (auto& c : docs.all()) {
            std::istringstream in(c.text);
            int words = 0;
            for (std::string s; in >> s;) words++;
            w.beginObject().field("id", c.id).field("title", c.title)
             .field("preview", c.text.size() > 160 ? text::utf8Prefix(c.text, 160) + "…" : c.text)
             .field("words", words).endObject();
        }
        w.endArray();
        sendJson(res, w);
    });

    svr.Delete(R"(/api/docs/(\d+))", [&](const httplib::Request& req, httplib::Response& res) {
        if (!docs.remove(idFrom(req.matches[1]))) return sendError(res, 404, "no such chunk");
        persist();
        res.status = 204;
    });

    svr.Post("/api/ask", [&](const httplib::Request& req, httplib::Response& res) {
        auto body = jsonBody(req, res);
        if (!body) return;
        std::string question = body->getString("question");
        int k = std::clamp(body->getInt("k", 3), 1, 10);
        if (question.empty()) return sendError(res, 400, "\"question\" is required");

        // Time each stage so the UI can show where the latency goes.
        using clock = std::chrono::steady_clock;
        auto ms = [](clock::time_point a, clock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        auto t0 = clock::now();
        auto qv = ollama.embed(question);
        if (!qv.error.empty()) return sendError(res, 503, "embedding failed: " + qv.error);
        auto t1 = clock::now();
        auto hits = docs.search(qv.vec, k);
        auto t2 = clock::now();

        std::string answer;
        if (hits.empty()) {
            answer = "No indexed document is relevant to this question. Add documents first.";
        } else {
            auto gen = ollama.generate(ragPrompt(question, hits));
            if (!gen.ok) return sendError(res, 502, gen.text);
            answer = gen.text;
        }
        auto t3 = clock::now();

        json::Writer w;
        w.beginObject().field("answer", answer).field("model", ollama.config().genModel)
         .key("timings").beginObject()
            .field("embedMs", ms(t0, t1), 1).field("searchMs", ms(t1, t2), 3).field("generateMs", ms(t2, t3), 1)
         .endObject();
        writeSources(w, hits, true);
        w.endObject();
        sendJson(res, w);
    });

    // ── Static UI ────────────────────────────────────────────────────
    if (!svr.set_mount_point("/", cfg.webDir))
        std::cerr << "warning: web directory '" << cfg.webDir << "' not found; UI disabled\n";

    std::cout << "Nearwise listening on http://" << cfg.host << ":" << cfg.port << "\n"
              << "  demo items: " << demo.size() << " (" << demo.dims() << "D)   documents: " << docs.size() << "\n"
              << "  ollama: " << (ollama.available() ? "online" : "offline") << " ("
              << ollama.config().host << ":" << ollama.config().port << ")\n";
    if (!svr.listen(cfg.host, cfg.port)) {
        std::cerr << "error: cannot listen on " << cfg.host << ":" << cfg.port << "\n";
        return 1;
    }
}
