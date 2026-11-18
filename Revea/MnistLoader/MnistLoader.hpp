#pragma once
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <stdexcept>

namespace Revea {

struct MnistSample {
    std::vector<double> pixels; // 784 values, normalized 0-1
    int label;                  // 0-9
};

inline std::vector<MnistSample> loadMnistCsv(const std::string& path, size_t maxRows = 0) {
    std::ifstream file(path);
    if (!file.is_open())
        throw std::runtime_error("Could not open file: " + path);

    std::vector<MnistSample> samples;
    std::string line;

    while (std::getline(file, line)) {
        std::stringstream ss(line);
        std::string value;
        MnistSample sample;
        sample.pixels.reserve(784);

        std::getline(ss, value, ',');
        sample.label = std::stoi(value);

        while (std::getline(ss, value, ',')) {
            sample.pixels.push_back(std::stod(value) / 255.0);
        }

        samples.push_back(std::move(sample));
        if (maxRows != 0 && samples.size() >= maxRows)
            break;
    }

    return samples;
}

} // namespace Revea