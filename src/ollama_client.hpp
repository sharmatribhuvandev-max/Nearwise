// Thin client for a local Ollama server (https://ollama.com).
#pragma once
#include "httplib.h"
#include "json.hpp"
#include <cstdlib>
#include <optional>
#include <string>
#include <vector>

namespace nearwise {

struct OllamaConfig {
    std::string host = "127.0.0.1";
    int port = 11434;
    std::string embedModel = "nomic-embed-text";
    std::string genModel = "llama3.2";

    // OLLAMA_HOST accepts "host", "host:port" or "http://host:port/" (the
    // same variable Ollama itself reads). Models can be overridden too.
    static OllamaConfig fromEnv() {
        OllamaConfig c;
        if (const char* env = std::getenv("OLLAMA_HOST")) {
            std::string s = env;
            if (auto p = s.find("://"); p != std::string::npos) s = s.substr(p + 3);
            while (!s.empty() && s.back() == '/') s.pop_back();
            if (auto colon = s.rfind(':'); colon != std::string::npos) {
                try { c.port = std::stoi(s.substr(colon + 1)); } catch (...) {}
                s = s.substr(0, colon);
            }
            if (!s.empty()) c.host = s;
        }
        if (const char* m = std::getenv("OLLAMA_EMBED_MODEL")) c.embedModel = m;
        if (const char* m = std::getenv("OLLAMA_GEN_MODEL"))   c.genModel = m;
        return c;
    }
};

class OllamaClient {
public:
    explicit OllamaClient(OllamaConfig cfg) : cfg_(std::move(cfg)) {}
    const OllamaConfig& config() const { return cfg_; }

    bool available() const {
        httplib::Client cli(cfg_.host, cfg_.port);
        cli.set_connection_timeout(2, 0);
        auto res = cli.Get("/api/tags");
        return res && res->status == 200;
    }

    struct Embedding { std::vector<float> vec; std::string error; };   // error empty on success

    // The first call after Ollama starts must load the model into memory,
    // which can take well over a minute on a cold start, hence the long timeout.
    Embedding embed(const std::string& text) const {
        json::Writer w;
        w.beginObject().field("model", cfg_.embedModel).field("prompt", text).endObject();
        auto r = post("/api/embeddings", w.str(), 300);
        if (!r.error.empty()) return {{}, r.error};
        try {
            auto v = json::parse(r.body);
            auto vec = v.getFloats("embedding");
            if (vec.empty()) return {{}, "Ollama returned no embedding (is '" + cfg_.embedModel + "' a text-embedding model?)"};
            return {std::move(vec), ""};
        } catch (const json::ParseError& e) {
            return {{}, std::string("unexpected reply from Ollama: ") + e.what()};
        }
    }

    struct Generation { bool ok; std::string text; };

    Generation generate(const std::string& prompt) const {
        json::Writer w;
        w.beginObject().field("model", cfg_.genModel).field("prompt", prompt)
         .field("stream", false).endObject();
        auto r = post("/api/generate", w.str(), 600);   // cold load + CPU-only inference can be slow
        if (!r.error.empty()) return {false, r.error};
        try {
            auto v = json::parse(r.body);
            if (v["error"].isString()) return {false, v["error"].str()};
            return {true, v.getString("response")};
        } catch (const json::ParseError& e) {
            return {false, std::string("unexpected reply from Ollama: ") + e.what()};
        }
    }

private:
    struct Reply { std::string body; std::string error; };

    // Distinguishes "not running", "timed out" and "Ollama said no" so the
    // user sees the real cause instead of a generic failure.
    Reply post(const std::string& path, const std::string& body, int readTimeoutS) const {
        httplib::Client cli(cfg_.host, cfg_.port);
        cli.set_connection_timeout(3, 0);
        cli.set_read_timeout(readTimeoutS, 0);
        auto res = cli.Post(path, body, "application/json");
        const std::string where = cfg_.host + ":" + std::to_string(cfg_.port);
        if (!res) {
            switch (res.error()) {
                case httplib::Error::Connection:
                    return {"", "cannot reach Ollama at " + where + " (start it with: ollama serve)"};
                case httplib::Error::Read:
                    return {"", "Ollama did not answer within " + std::to_string(readTimeoutS) + " s"};
                default:
                    return {"", "request to Ollama failed: " + httplib::to_string(res.error())};
            }
        }
        if (res->status != 200) {
            std::string msg = "Ollama returned HTTP " + std::to_string(res->status);
            try {
                auto v = json::parse(res->body);
                if (v["error"].isString()) msg += ": " + v["error"].str();   // e.g. model not found
            } catch (const json::ParseError&) {}
            return {"", msg};
        }
        return {res->body, ""};
    }

    OllamaConfig cfg_;
};

} // namespace nearwise
