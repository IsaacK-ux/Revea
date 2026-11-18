#pragma once
#include "Revea/Layer/Layer.hpp"
#include <vector>

namespace Revea {

class NeuralNetwork {
public:
    std::vector<Layer> layers;
    double learningRate = 0.1;

    NeuralNetwork(const std::vector<int>& topology);

    std::vector<double> forward(const std::vector<double>& input);

    // Legacy single-sample training (kept for compatibility, e.g. XOR tests)
    void backward(const std::vector<double>& target);
    void train(const std::vector<double>& input, const std::vector<double>& target);

    // Batch training
    void accumulateGradients(const std::vector<double>& input, const std::vector<double>& target);
    void applyGradients(size_t batchSize);
};

} // namespace Revea