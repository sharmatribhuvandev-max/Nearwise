// Little binary I/O helpers used for persistence.
#pragma once
#include <cstdint>
#include <istream>
#include <ostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace nearwise {

// =====================================================================
//  BINARY I/O HELPERS  (used for persistence)
// =====================================================================

namespace bin {
template <class T> void put(std::ostream& o, const T& v) {
    o.write(reinterpret_cast<const char*>(&v), sizeof(T));
}
template <class T> T get(std::istream& i) {
    T v{};
    if (!i.read(reinterpret_cast<char*>(&v), sizeof(T)))
        throw std::runtime_error("unexpected end of file");
    return v;
}
inline void putStr(std::ostream& o, const std::string& s) {
    put<uint32_t>(o, (uint32_t)s.size()); o.write(s.data(), s.size());
}
inline std::string getStr(std::istream& i) {
    uint32_t n = get<uint32_t>(i);
    std::string s(n, '\0');
    if (n && !i.read(&s[0], n)) throw std::runtime_error("unexpected end of file");
    return s;
}
inline void putVec(std::ostream& o, const std::vector<float>& v) {
    put<uint32_t>(o, (uint32_t)v.size());
    o.write(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(float));
}
inline std::vector<float> getVec(std::istream& i) {
    uint32_t n = get<uint32_t>(i);
    std::vector<float> v(n);
    if (n && !i.read(reinterpret_cast<char*>(v.data()), n * sizeof(float)))
        throw std::runtime_error("unexpected end of file");
    return v;
}
} // namespace bin

} // namespace nearwise
