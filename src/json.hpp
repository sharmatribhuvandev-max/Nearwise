// Minimal JSON: a recursive-descent parser and a streaming writer.
//
// Replaces ad-hoc string searching (find("\"key\"")), which breaks on
// escaped quotes, nested objects and keys that appear inside values.
#pragma once
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace json {

struct Value;
using Object = std::map<std::string, Value>;
using Array  = std::vector<Value>;

struct Value {
    std::variant<std::nullptr_t, bool, double, std::string,
                 std::shared_ptr<Array>, std::shared_ptr<Object>> v = nullptr;

    bool isNull()   const { return std::holds_alternative<std::nullptr_t>(v); }
    bool isBool()   const { return std::holds_alternative<bool>(v); }
    bool isNumber() const { return std::holds_alternative<double>(v); }
    bool isString() const { return std::holds_alternative<std::string>(v); }
    bool isArray()  const { return std::holds_alternative<std::shared_ptr<Array>>(v); }
    bool isObject() const { return std::holds_alternative<std::shared_ptr<Object>>(v); }

    const std::string& str() const { return std::get<std::string>(v); }
    double num()             const { return std::get<double>(v); }
    const Array&  arr()      const { return *std::get<std::shared_ptr<Array>>(v); }
    const Object& obj()      const { return *std::get<std::shared_ptr<Object>>(v); }

    // Object lookup that never throws: missing key -> null value.
    const Value& operator[](const std::string& key) const {
        static const Value null;
        if (!isObject()) return null;
        auto it = obj().find(key);
        return it == obj().end() ? null : it->second;
    }

    std::string getString(const std::string& key, const std::string& def = "") const {
        const Value& x = (*this)[key];
        return x.isString() ? x.str() : def;
    }
    int getInt(const std::string& key, int def) const {
        const Value& x = (*this)[key];
        return x.isNumber() ? (int)x.num() : def;
    }
    // Numeric array -> vector<float>; empty if missing or not all numbers.
    std::vector<float> getFloats(const std::string& key) const {
        const Value& x = (*this)[key];
        std::vector<float> out;
        if (!x.isArray()) return out;
        for (auto& e : x.arr()) {
            if (!e.isNumber()) return {};
            out.push_back((float)e.num());
        }
        return out;
    }
};

class ParseError : public std::runtime_error {
public:
    ParseError(const std::string& msg, size_t pos)
        : std::runtime_error(msg + " at offset " + std::to_string(pos)) {}
};

class Parser {
    const std::string& s;
    size_t p = 0;
    int depth = 0;
    static constexpr int kMaxDepth = 64;   // guards against stack exhaustion

    [[noreturn]] void fail(const std::string& m) { throw ParseError(m, p); }
    void ws() { while (p < s.size() && (s[p] == ' ' || s[p] == '\n' || s[p] == '\r' || s[p] == '\t')) p++; }
    bool eat(char c) { ws(); if (p < s.size() && s[p] == c) { p++; return true; } return false; }
    void expect(char c) { if (!eat(c)) fail(std::string("expected '") + c + "'"); }
    void literal(const char* w) {
        for (const char* q = w; *q; q++, p++)
            if (p >= s.size() || s[p] != *q) fail(std::string("invalid literal, expected ") + w);
    }

    static void appendUtf8(std::string& out, uint32_t cp) {
        if (cp < 0x80) out += (char)cp;
        else if (cp < 0x800) { out += (char)(0xC0 | (cp >> 6)); out += (char)(0x80 | (cp & 0x3F)); }
        else if (cp < 0x10000) {
            out += (char)(0xE0 | (cp >> 12)); out += (char)(0x80 | ((cp >> 6) & 0x3F));
            out += (char)(0x80 | (cp & 0x3F));
        } else {
            out += (char)(0xF0 | (cp >> 18)); out += (char)(0x80 | ((cp >> 12) & 0x3F));
            out += (char)(0x80 | ((cp >> 6) & 0x3F)); out += (char)(0x80 | (cp & 0x3F));
        }
    }

    uint32_t hex4() {
        if (p + 4 > s.size()) fail("truncated \\u escape");
        uint32_t v = 0;
        for (int i = 0; i < 4; i++) {
            char c = s[p++]; v <<= 4;
            if (c >= '0' && c <= '9') v |= c - '0';
            else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10;
            else if (c >= 'A' && c <= 'F') v |= c - 'A' + 10;
            else fail("bad hex digit in \\u escape");
        }
        return v;
    }

    std::string string() {
        expect('"');
        std::string out;
        while (true) {
            if (p >= s.size()) fail("unterminated string");
            char c = s[p++];
            if (c == '"') return out;
            if ((unsigned char)c < 0x20) fail("control character in string");
            if (c != '\\') { out += c; continue; }
            if (p >= s.size()) fail("unterminated escape");
            switch (char e = s[p++]) {
                case '"': out += '"'; break;   case '\\': out += '\\'; break;
                case '/': out += '/'; break;   case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;  case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;  case 't': out += '\t'; break;
                case 'u': {
                    uint32_t cp = hex4();
                    if (cp >= 0xD800 && cp <= 0xDBFF) {          // surrogate pair
                        if (p + 6 > s.size() || s[p] != '\\' || s[p + 1] != 'u') fail("lone high surrogate");
                        p += 2;
                        uint32_t lo = hex4();
                        if (lo < 0xDC00 || lo > 0xDFFF) fail("invalid low surrogate");
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    }
                    appendUtf8(out, cp);
                    break;
                }
                default: (void)e; fail("invalid escape");
            }
        }
    }

    double number() {
        size_t start = p;
        if (p < s.size() && s[p] == '-') p++;
        while (p < s.size() && (isdigit((unsigned char)s[p]) || s[p] == '.' || s[p] == 'e' ||
                                s[p] == 'E' || s[p] == '+' || s[p] == '-')) p++;
        try {
            size_t used = 0;
            double d = std::stod(s.substr(start, p - start), &used);
            if (used != p - start || !std::isfinite(d)) fail("invalid number");
            return d;
        } catch (const std::logic_error&) { p = start; fail("invalid number"); }
    }

    Value value() {
        if (++depth > kMaxDepth) fail("nesting too deep");
        ws();
        if (p >= s.size()) fail("unexpected end of input");
        Value out;
        char c = s[p];
        if (c == '{') {
            p++;
            auto o = std::make_shared<Object>();
            if (!eat('}')) {
                do { ws(); std::string k = string(); expect(':'); (*o)[k] = value(); } while (eat(','));
                expect('}');
            }
            out.v = o;
        } else if (c == '[') {
            p++;
            auto a = std::make_shared<Array>();
            if (!eat(']')) {
                do { a->push_back(value()); } while (eat(','));
                expect(']');
            }
            out.v = a;
        } else if (c == '"') out.v = string();
        else if (c == 't') { literal("true");  out.v = true; }
        else if (c == 'f') { literal("false"); out.v = false; }
        else if (c == 'n') { literal("null");  out.v = nullptr; }
        else out.v = number();
        depth--;
        return out;
    }

public:
    explicit Parser(const std::string& src) : s(src) {}
    Value parse() {
        Value v = value();
        ws();
        if (p != s.size()) fail("trailing characters");
        return v;
    }
};

inline Value parse(const std::string& s) { return Parser(s).parse(); }

// ── Writer ───────────────────────────────────────────────────────────
// Builds compact JSON; commas are inserted automatically.
//   Writer w; w.beginObject().key("id").value(3).key("tags").beginArray()
//            .value("a").endArray().endObject();  w.str() -> {"id":3,"tags":["a"]}
class Writer {
    std::string out;
    std::vector<bool> first;   // per open container: no element written yet
    bool afterKey = false;

    void sep() {
        if (afterKey) { afterKey = false; return; }
        if (!first.empty()) { if (!first.back()) out += ','; first.back() = false; }
    }

public:
    static void escapeInto(std::string& o, const std::string& s) {
        o += '"';
        for (unsigned char c : s) {
            switch (c) {
                case '"':  o += "\\\""; break;
                case '\\': o += "\\\\"; break;
                case '\n': o += "\\n";  break;
                case '\r': o += "\\r";  break;
                case '\t': o += "\\t";  break;
                case '\b': o += "\\b";  break;
                case '\f': o += "\\f";  break;
                default:
                    if (c < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); o += b; }
                    else o += (char)c;
            }
        }
        o += '"';
    }

    Writer& beginObject() { sep(); out += '{'; first.push_back(true); return *this; }
    Writer& endObject()   { out += '}'; first.pop_back(); return *this; }
    Writer& beginArray()  { sep(); out += '['; first.push_back(true); return *this; }
    Writer& endArray()    { out += ']'; first.pop_back(); return *this; }
    Writer& key(const std::string& k) { sep(); escapeInto(out, k); out += ':'; afterKey = true; return *this; }

    Writer& value(const std::string& s) { sep(); escapeInto(out, s); return *this; }
    Writer& value(const char* s)        { return value(std::string(s)); }
    Writer& value(bool b)               { sep(); out += b ? "true" : "false"; return *this; }
    Writer& value(int i)                { sep(); out += std::to_string(i); return *this; }
    Writer& value(long long i)          { sep(); out += std::to_string(i); return *this; }
    Writer& value(size_t i)             { sep(); out += std::to_string(i); return *this; }
    Writer& value(double d, int precision = 6) {
        sep();
        if (!std::isfinite(d)) { out += "null"; return *this; }
        char b[48]; std::snprintf(b, sizeof b, "%.*f", precision, d); out += b;
        return *this;
    }
    Writer& value(const std::vector<float>& v, int precision = 4) {
        beginArray();
        for (float f : v) value((double)f, precision);
        return endArray();
    }

    template <class T> Writer& field(const std::string& k, const T& v) { key(k); return value(v); }
    Writer& field(const std::string& k, double d, int precision) { key(k); return value(d, precision); }

    const std::string& str() const { return out; }
};

} // namespace json
