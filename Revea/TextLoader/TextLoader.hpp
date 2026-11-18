#pragma once
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <map>
#include <stdexcept>

namespace Revea {

struct CharVocab {
    std::map<char, int> charToIndex;
    std::vector<char> indexToChar;

    void build(const std::string& text) {
        for (char c : text) {
            if (charToIndex.find(c) == charToIndex.end()) {
                charToIndex[c] = (int)indexToChar.size();
                indexToChar.push_back(c);
            }
        }
    }

    size_t size() const { return indexToChar.size(); }
};

inline std::string loadTextFile(const std::string& path) {
    std::ifstream file(path);
    if (!file.is_open())
        throw std::runtime_error("Could not open file: " + path);

    std::stringstream buffer;
    buffer << file.rdbuf();
    return buffer.str();
}

// Keep only printable ASCII + newline/tab; everything else becomes a space.
// Cuts vocab size down drastically and removes encoding-artifact noise.
inline std::string sanitizeText(const std::string& raw) {
    std::string clean;
    clean.reserve(raw.size());
    for (unsigned char c : raw) {
        if (c == '\n' || c == '\t' || (c >= 32 && c <= 126))
            clean += (char)c;
        else
            clean += ' ';
    }
    return clean;
}

} // namespace Revea