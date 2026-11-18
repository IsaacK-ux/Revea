#include "Network.hpp"

namespace Revea {

NeuralNetwork::NeuralNetwork(const std::vector<int>& topology) {
    for (size_t i = 1; i < topology.size(); ++i) {
        bool isOutputLayer = (i == topology.size() - 1);
        layers.emplace_back(topology[i - 1], topology[i], isOutputLayer);
    }
}

std::vector<double> NeuralNetwork::forward(const std::vector<double>& input) {
    Matrix current(input.size(), 1);
    for (size_t i = 0; i < input.size(); ++i)
        current.at(i, 0) = input[i];

    for (auto& layer : layers)
        current = layer.forward(current);

    std::vector<double> result(current.numRows());
    for (size_t i = 0; i < result.size(); ++i)
        result[i] = current.at(i, 0);
    return result;
}

// ---------- Shared delta computation, used by both paths ----------
static void computeDeltas(std::vector<Layer>& layers, const std::vector<double>& target) {
    Matrix targetMat(target.size(), 1);
    for (size_t i = 0; i < target.size(); ++i)
        targetMat.at(i, 0) = target[i];

    Layer& outputLayer = layers.back();
    for (size_t n = 0; n < outputLayer.outputs.numRows(); ++n) {
        double output = outputLayer.outputs.at(n, 0);
        double t = targetMat.at(n, 0);
        outputLayer.deltas.at(n, 0) = outputLayer.useSoftmax
            ? (output - t)
            : (output - t) * sigmoidDerivative(output);
    }

    for (int l = (int)layers.size() - 2; l >= 0; --l) {
        Layer& current = layers[l];
        Layer& next = layers[l + 1];
        for (size_t n = 0; n < current.outputs.numRows(); ++n) {
            double error = 0.0;
            for (size_t k = 0; k < next.weights.numRows(); ++k)
                error += next.weights.at(k, n) * next.deltas.at(k, 0);
            current.deltas.at(n, 0) = error * sigmoidDerivative(current.outputs.at(n, 0));
        }
    }
}

// ---------- Legacy single-sample path (immediate update) ----------
void NeuralNetwork::backward(const std::vector<double>& target) {
    computeDeltas(layers, target);

    for (auto& layer : layers) {
        for (size_t n = 0; n < layer.weights.numRows(); ++n) {
            for (size_t i = 0; i < layer.weights.numCols(); ++i) {
                double grad = layer.deltas.at(n, 0) * layer.inputsCache.at(i, 0);
                layer.weights.at(n, i) -= learningRate * grad;
            }
            layer.biases.at(n, 0) -= learningRate * layer.deltas.at(n, 0);
        }
    }
}

void NeuralNetwork::train(const std::vector<double>& input, const std::vector<double>& target) {
    forward(input);
    backward(target);
}

// ---------- Batch path (accumulate, then apply once per batch) ----------
void NeuralNetwork::accumulateGradients(const std::vector<double>& input, const std::vector<double>& target) {
    forward(input);
    computeDeltas(layers, target);

    for (auto& layer : layers) {
        for (size_t n = 0; n < layer.weights.numRows(); ++n) {
            for (size_t i = 0; i < layer.weights.numCols(); ++i) {
                double grad = layer.deltas.at(n, 0) * layer.inputsCache.at(i, 0);
                layer.weightGrad.at(n, i) += grad;
            }
            layer.biasGrad.at(n, 0) += layer.deltas.at(n, 0);
        }
    }
}

void NeuralNetwork::applyGradients(size_t batchSize) {
    for (auto& layer : layers) {
        for (size_t n = 0; n < layer.weights.numRows(); ++n) {
            for (size_t i = 0; i < layer.weights.numCols(); ++i) {
                double avgGrad = layer.weightGrad.at(n, i) / (double)batchSize;
                layer.weights.at(n, i) -= learningRate * avgGrad;
            }
            double avgBiasGrad = layer.biasGrad.at(n, 0) / (double)batchSize;
            layer.biases.at(n, 0) -= learningRate * avgBiasGrad;
        }
        layer.weightGrad.zero();
        layer.biasGrad.zero();
    }
}

} // namespace Revea