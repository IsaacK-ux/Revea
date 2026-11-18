#pragma once
#include "Revea/Math/Matrix/Matrix.hpp"
#include <cmath>

namespace Revea {

inline double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }
inline double sigmoidDerivative(double y) { return y * (1.0 - y); }

class Layer {
public:
    Matrix weights;
    Matrix biases;
    Matrix outputs;
    Matrix inputsCache;
    Matrix deltas;
    Matrix weightGrad;
    Matrix biasGrad;
    bool useSoftmax = false;

    Layer(size_t numInputs, size_t numNeurons, bool softmaxOutput = false)
        : weights(numNeurons, numInputs),
          biases(numNeurons, 1),
          outputs(numNeurons, 1),
          inputsCache(numInputs, 1),
          deltas(numNeurons, 1),
          weightGrad(numNeurons, numInputs),
          biasGrad(numNeurons, 1),
          useSoftmax(softmaxOutput)
    {
        weights.randomize(-1.0, 1.0);
    }

    Matrix forward(const Matrix& input) {
        inputsCache = input;
        Matrix z = weights.multiply(input).add(biases);
        outputs = useSoftmax ? z.softmax() : z.apply(sigmoid);
        return outputs;
    }
};

} // namespace Revea