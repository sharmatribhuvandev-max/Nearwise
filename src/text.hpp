// Text utilities: tokenizer, overlapping chunker, and the demo embedder.
#pragma once
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

namespace text {

// Lower-cased alphanumeric tokens ("Mars-rover's!" -> ["mars", "rover", "s"]).
inline std::vector<std::string> tokenize(const std::string& s) {
    std::vector<std::string> out;
    std::string cur;
    for (unsigned char c : s) {
        if (std::isalnum(c)) cur += (char)std::tolower(c);
        else if (!cur.empty()) { out.push_back(cur); cur.clear(); }
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

// At most `maxBytes` bytes of `s`, never cutting a UTF-8 character in half.
inline std::string utf8Prefix(const std::string& s, size_t maxBytes) {
    if (s.size() <= maxBytes) return s;
    size_t end = maxBytes;
    while (end > 0 && ((unsigned char)s[end] & 0xC0) == 0x80) end--;   // back up over continuation bytes
    return s.substr(0, end);
}

// Split into windows of `size` words that overlap by `overlap` words, so a
// sentence cut at a boundary still appears whole in one of the two chunks.
inline std::vector<std::string> chunkWords(const std::string& s, int size = 250, int overlap = 30) {
    if (size <= 0) return {};
    overlap = std::clamp(overlap, 0, size - 1);
    std::istringstream in(s);
    std::vector<std::string> words;
    for (std::string w; in >> w;) words.push_back(w);
    std::vector<std::string> chunks;
    for (size_t start = 0; start < words.size(); start += size - overlap) {
        size_t end = std::min(words.size(), start + size);
        std::string c;
        for (size_t i = start; i < end; i++) { if (i > start) c += ' '; c += words[i]; }
        chunks.push_back(std::move(c));
        if (end == words.size()) break;
    }
    return chunks;
}

// ── Demo embedder ────────────────────────────────────────────────────
// A deterministic, dependency-free stand-in for a neural embedding model,
// so the Explore view works without Ollama. Each topic owns a block of
// `kBlock` dimensions; every vocabulary word maps (via FNV-1a hash) to its
// own fixed direction inside its topic's block. Items about the same topic
// therefore land near each other, but items using different words within a
// topic stay distinguishable. Stored items and queries use the same function.

struct Topic { std::string name; std::vector<std::string> words; };

inline const std::vector<Topic>& topics() {
    static const std::vector<Topic> t = {
        {"space",   {"space","planet","star","galaxy","orbit","rocket","telescope","moon","mars","nasa",
                     "astronaut","comet","nebula","solar","launch","satellite","gravity","universe","asteroid","cosmic"}},
        {"music",   {"music","guitar","piano","melody","rhythm","song","album","concert","jazz","orchestra",
                     "chord","drum","band","vinyl","symphony","singer","beat","tempo","lyrics","harmony"}},
        {"finance", {"finance","stock","market","bond","invest","portfolio","dividend","interest","inflation","bank",
                     "loan","budget","crypto","trading","equity","tax","savings","credit","fund","economy"}},
        {"health",  {"health","sleep","exercise","nutrition","vitamin","heart","protein","immune","doctor","fitness",
                     "yoga","diet","hydration","muscle","therapy","vaccine","cardio","stress","wellness","medicine"}},
    };
    return t;
}

constexpr int kBlock = 4;
inline int demoDims() { return (int)topics().size() * kBlock; }

inline uint32_t fnv1a(const std::string& s) {
    uint32_t h = 2166136261u;
    for (unsigned char c : s) { h ^= c; h *= 16777619u; }
    return h;
}

// "stars" matches "star", "tele" matches "telescope"; short fragments don't.
inline bool wordMatches(const std::string& token, const std::string& vocab) {
    if (token == vocab) return true;
    if (vocab.size() >= 4 && token.rfind(vocab, 0) == 0) return true;
    if (token.size() >= 4 && vocab.rfind(token, 0) == 0) return true;
    return false;
}

inline std::vector<float> embedDemo(const std::string& s) {
    const auto& T = topics();
    std::vector<float> v(demoDims(), 0.0f);
    bool hit = false;
    for (const auto& tok : tokenize(s)) {
        for (size_t t = 0; t < T.size(); t++) {
            for (const auto& w : T[t].words) {
                if (!wordMatches(tok, w)) continue;
                uint32_t h = fnv1a(w);
                for (int j = 0; j < kBlock; j++) {
                    // weights in [-0.2, 1.0]: mostly positive (shared topic signal) with
                    // enough spread that items within a topic stay distinguishable
                    float x = -0.2f + 1.2f * (float)((h >> (j * 8)) & 0xFF) / 255.0f;
                    v[t * kBlock + j] += x;
                }
                hit = true;
                break;
            }
        }
    }
    float base = hit ? 0.05f : 0.25f;   // unknown text sits near the centre
    for (auto& x : v) x += base;
    float n = 0;
    for (float x : v) n += x * x;
    n = std::sqrt(n);
    for (auto& x : v) x /= n;
    return v;
}

// Seed data for the Explore view: six items per topic.
struct SeedItem { const char* text; const char* topic; };
inline const std::vector<SeedItem>& seedItems() {
    static const std::vector<SeedItem> s = {
        {"Mars rover explores the red planet surface", "space"},
        {"James Webb telescope images a distant galaxy", "space"},
        {"Rocket launch puts a satellite into low orbit", "space"},
        {"Astronaut life aboard the space station", "space"},
        {"Comet tails and the solar wind", "space"},
        {"Nebulae: where new stars are born", "space"},
        {"Jazz improvisation over a walking bass and drums", "music"},
        {"Piano chord voicings for richer harmony", "music"},
        {"An orchestra performs a Beethoven symphony", "music"},
        {"The vinyl revival: why albums sound warm", "music"},
        {"Writing a guitar riff with a steady rhythm", "music"},
        {"Song lyrics and melody: building a chorus", "music"},
        {"Index fund investing for a long-term portfolio", "finance"},
        {"Central bank raises interest rates to fight inflation", "finance"},
        {"Dividend stocks for passive income", "finance"},
        {"Bond market basics: yield and credit risk", "finance"},
        {"A personal budget and emergency savings", "finance"},
        {"Crypto trading volatility explained", "finance"},
        {"Sleep and recovery: why eight hours matter", "health"},
        {"Protein intake for muscle growth", "health"},
        {"Cardio exercise strengthens the heart", "health"},
        {"Yoga and breathing to reduce stress", "health"},
        {"Vitamin D and the immune system", "health"},
        {"Hydration habits for daily fitness", "health"},
    };
    return s;
}

} // namespace text
