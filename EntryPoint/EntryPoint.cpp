#include "Revea/Network/Network.hpp"
#include "Revea/MnistLoader/MnistLoader.hpp"
#include <iostream>
#include <algorithm>
#include <random>

std::vector<double> oneHot(int label, int numClasses = 10) 
{
  std::vector<double> v(numClasses, 0.0);
  v[label] = 1.0;
  return v;
}

int predictedClass(const std::vector<double>& output) 
{
  return (int)std::distance(output.begin(), std::max_element(output.begin(), output.end()));
}

int main() {
  srand(42);

  std::cout << "Loading data...\n";
  auto trainData = Revea::loadMnistCsv("Assets/mnist_train.csv", 20000); // full 60,000
  auto testData  = Revea::loadMnistCsv("Assets/mnist_test.csv", 10);  // full 10,000
  std::cout << "Loaded " << trainData.size() << " training, "
            << testData.size() << " test samples\n";

  Revea::NeuralNetwork nn({784, 128, 10});
  nn.learningRate = 0.1;

  const size_t batchSize = 32;
  int epochs = 20;
  std::mt19937 rng(42);

  for (int epoch = 0; epoch < epochs; ++epoch) 
  {
    std::shuffle(trainData.begin(), trainData.end(), rng);

    for (size_t i = 0; i < trainData.size(); i += batchSize) 
    {
      size_t end = std::min(i + batchSize, trainData.size());
      for (size_t j = i; j < end; ++j) {
          auto target = oneHot(trainData[j].label);
          nn.accumulateGradients(trainData[j].pixels, target);
      }
      nn.applyGradients(end - i);
    }

    int correct = 0;
    int label = -1;
    for (auto& sample : testData) 
    {
      label = sample.label;
      auto output = nn.forward(sample.pixels);
      if (predictedClass(output) == sample.label)
        ++correct;
    }

    double accuracy = 100.0 * correct / testData.size();
    std::cout << "Epoch " << epoch + 1 <<" label " << label <<  " - Test accuracy: " << accuracy << "%\n";
  }
}