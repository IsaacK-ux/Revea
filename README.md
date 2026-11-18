# Revea

A neural network framework written **from scratch in C++**, with no external ML libraries. Everything from the matrix maths to the training loop is implemented by hand under the `Revea` namespace.

## Why this project

I built Revea to understand how neural networks actually work, instead of relying on high-level frameworks. It grew step by step: from a single neuron, to a Matrix-class multi-layer perceptron, to models that can classify images and generate text.

## Features

- Custom `Matrix` class for the linear algebra behind the network
- Multi-layer perceptron (MLP) built from modular layers
- Forward pass, backpropagation, and gradient-based training
- MNIST handwritten digit classification
- Character-level text predictor trained on *Alice in Wonderland*
- Written in plain C++ with a simple `Makefile` build

## Results

| Task | Dataset | Result |
|------|---------|--------|
| Digit classification | MNIST | ~94% test accuracy |
| Next-character prediction | *Alice in Wonderland* | Generates text character by character |

<!-- Add a screenshot or GIF of your training output here:
![Training output](images/training.png)
-->

## Project structure

```
Revea/
├── Layer/      # Network layers
├── Math/       # Matrix and math utilities
├── Mnist/      # MNIST loading and training example
├── Network/    # Network and training logic
├── TextLo/     # Text model (rename to match your folder)
├── Makefile
└── README.md
```

> Update the folder names above so they match your actual project.

## Getting started

### Requirements

- A C++17 compatible compiler (g++ or clang++)
- `make`

### Build

```bash
git clone https://github.com/IsaacK-ux/Revea.git
cd Revea
make
```

### Run

```bash
./revea
```

### MNIST data

The MNIST dataset files are not included in this repository because of their size. Download them from [yann.lecun.com/exdb/mnist](http://yann.lecun.com/exdb/mnist/) and place them in the `Mnist/` folder.

## Roadmap

- [x] Single neuron
- [x] Matrix-based MLP
- [x] MNIST classification (~94%)
- [x] Character-level text predictor
- [ ] Attention mechanism (Query / Key / Value)
- [ ] Transformer blocks for conversational output

## What I learned

- Implementing backpropagation by hand and checking it numerically
- Designing a clean C++ API for layers and networks
- Managing memory and performance in numerical code
- Going from a simple perceptron to sequence models

## Author

**Isaac Kalunga**
Software developer, Zambia
C++ · Python · Rust · JavaScript · PHP
GitHub: [@IsaacK-ux](https://github.com/IsaacK-ux)

## Images

<img width="1366" height="736" alt="Screenshot from 2026-11-18 13-20-31" src="https://github.com/user-attachments/assets/e3d33e03-4682-4fd4-b59e-46a848f83546" />

## License

All rights reserved. This code is shared for review purposes only and may not be copied, modified, or redistributed without permission.
