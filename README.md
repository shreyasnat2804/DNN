# DNN-Mnist: A Modular C++ Deep Learning Library

**DNN-Mnist** is a lightweight, modular, and educational deep learning library written in modern C++17. It provides a clear and extensible architecture for building, training, and evaluating neural networks, with a focus on readability and performance.

Designed from the ground up to be dependency-free (standard library only), it serves as both a robust tool for MNIST digit classification and a clean reference implementation for understanding the core mechanics of deep learning: backpropagation, gradient descent, and modular layer design.

## Key Features

*   **Modular Architecture**: Clean separation of concerns with `Neuron`, `Layer`, and `Network` abstractions.
*   **Modern C++17**: Utilizes modern language features for safety and performance.
*   **Zero Dependencies**: No external libraries required; easy to build and integrate.
*   **Extensible**: Easily add new activation functions, loss functions, or layer types.
*   **Comprehensive Testing**: Includes a suite of unit tests for every component.
*   **Educational Value**: Clear implementation of backpropagation and SGD.

## Project Structure

The project follows a standard library layout:

*   `include/`: Public header files defining the API (`network.h`, `layer.h`, etc.).
*   `src/`: Implementation of the core library logic.
*   `examples/`: Example applications demonstrating usage (e.g., `mnist_training.cpp`).
*   `tests/`: Unit tests for individual components.
*   `data/`: Directory for MNIST dataset files.

## Getting Started

### Prerequisites

*   A C++17 compliant compiler (e.g., `g++`, `clang++`).
*   `make` (optional, for easy building).

### Building the Library and Example

To build the main MNIST training example:

```bash
make
```

This will produce an executable named `mnist_training` in the root directory.

### Hardware Optimizations

**DNN-Mnist** includes optional hardware-specific optimizations to accelerate training:

*   **OpenMP Multi-threading**: Parallelizes neuron computations across CPU cores.
*   **Native Architecture Tuning**: Enables SIMD instructions (AVX/AVX2/NEON) specific to your processor.

To enable these optimizations, build with the `optimized` target:

```bash
make clean
make optimized
```

*Note: This requires a compiler with OpenMP support (e.g., `g++`, `clang++` with `libomp`).*

### Running the Training Example

Ensure you have the MNIST dataset files in the `data/` directory (unzipped).

```bash
./mnist_training
```

You should see output similar to:

```text
--- Reading Raw Data ---
Read 60000 training images.
Read 10000 test images.
...
--- Starting Training ---
Epoch 1 Batch 100 - Loss: 0.65 - Accuracy: 75.0%
...
Epoch 1/5 - Training Loss: 0.25 - Training Accuracy: 92.1%
Epoch 1/5 - Validation Loss: 0.15 - Validation Accuracy: 95.4%
```

### Running Tests

To build and run the unit tests:

```bash
make tests
./tests/network_test
./tests/neuron_test
# ... run other tests as needed
```

## Usage Example

Here's a quick snippet showing how to define and train a network using **DNN-Mnist**:

```cpp
#include "network.h"
#include "activation_functions.h"

// Initialize Network
Network net;

// Define Architecture: 784 Input -> 128 Hidden -> 10 Output
net.add_layer(128, Activations::relu, Activations::relu_derivative, 784);
net.add_layer(10, Activations::identity, Activations::identity_derivative); // Softmax handled in loss

// Forward Pass
std::vector<double> output = net.forward(input_vector);

// Backward Pass (using computed gradients)
net.backward(gradients);

// Update Weights
net.update_weights(learning_rate);
```

## License

This project is open-source and available under the MIT License.