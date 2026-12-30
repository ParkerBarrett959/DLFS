<img width="1060" height="226" alt="image" src="https://github.com/user-attachments/assets/0a2f6cac-19ca-4c64-9512-089aac2bf07d" />

# Deep Learning from Scratch (DLFS)
Deep Learning from Scratch (DLFS) is an educational repository containing from scratch implementations of modern deep learning algorithms and architectures. It currently contains several core elements like neural network modules, backpropagation, and optimizers. The goal is to eventually build towards more complex architectures like convolutional neural networks and transformers. I am building DLFS to gain a better understanding of deep learning, however I hope the implementations and descriptions can be of some use to others.

## Core Elements
DLFS maintains a core library implementing fundamental deep learning data structures and algorithms, and examples which contains runnable training and evaluation implementations to demonstrate that the code works on real data.

The core library implements a series of modules which can be used to construct arbitrary neural network architectures. These modules include the tensor which enables automatic differentiation for backpropagation, loss functions, network layers, optimizers, data loaders and training utilities. The goal of this design is to encourage experimentation without having to rewrite major components from scratch.

The examples directory contains runnable code which uses the core library and various architectures to solve real problems. It not only demonstrates how these tools can be practically used, but also acts as verification that they actually work. Each example compares both a DLFS and Pytorch implementation.

## Run Examples
This repository uses [Nix](https://nixos.org/) for dependency management. When you enter a Nix development shell, the full set of dependencies will become available. The current set of supported examples are:
- Example 1: Linear Regression for Home Price Prediction using a synthetic dataset
- Example 2: Multinomial Classification using a Multi-Layer Perceptron on the MNIST Dataset

To run an example, use the following commands:
```
# Enter Nix development shell
nix develop

# Run example 1
python -m examples.example1.main

# Run example 2
python -m examples.example2.main
```

## Pytorch
While this repository is very helpful in building foundational knowledge, modern deep-learning research leverages popular frameworks such as [Pytorch](https://pytorch.org/) or [TensorFlow](https://www.tensorflow.org/) (among many other excellent options). My goal with this project is not to re-invent the wheel - it is to build the basics from scratch, gain a deeper understanding of how these packages operate under the hood, and compare my approaches with the top frameworks to find areas for optimization or improvement. Once this goal has been achieved, any further deep-learning research can and should leverage these rich resources.

The goal is to implement every example both from-scratch and using a Pytorch implementation on the same data, comparing accuracy of the results, speed of training and runtime inference and identifying ways to improve my solutions.

## Roadmap
The following list contains the list of outstanding items to include when building out this repository. It is loosely ordered, though implementation may follow in a different sequence.

### Core Features
- Convolutional Layers
- Recurrent Layers
- Pooling Layers
- Residual Connections
- Regularization/Dropout
- Transformers (tokenization, embedding, encodings, attention, etc.)

### Examples
- MNIST Dataset for Image Classification using CNN Architectures
- Mini-Shakespeare Dataset for Transformer Validation

### Documentation
- Core library documentation
- Writeups of example problems including tabulated results and comparisons against Pytorch implementations
