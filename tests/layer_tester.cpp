#include "layer.h"
#include "activation_functions.h"
#include <iostream>
#include <vector>
#include <cassert>
#include <cmath>

void test_layer_forward() {
    std::cout << "Testing Layer Forward Pass..." << std::endl;
    int num_neurons = 2;
    int num_inputs = 2;
    Layer layer(num_neurons, num_inputs, Activations::relu, Activations::relu_derivative);
    
    // Set weights:
    // Neuron 0: weights {1, 0}, bias 0
    // Neuron 1: weights {0, 1}, bias 0
    layer.neurons[0].weights = {1.0, 0.0};
    layer.neurons[0].bias = 0.0;
    layer.neurons[1].weights = {0.0, 1.0};
    layer.neurons[1].bias = 0.0;
    
    std::vector<double> inputs = {2.0, 3.0};
    std::vector<double> outputs = layer.forward(inputs);
    
    assert(outputs.size() == 2);
    assert(std::abs(outputs[0] - 2.0) < 1e-9); // 1*2 + 0*3 = 2
    assert(std::abs(outputs[1] - 3.0) < 1e-9); // 0*2 + 1*3 = 3
    
    std::cout << "PASS: Layer Forward Pass" << std::endl;
}

void test_layer_backward_output() {
    std::cout << "Testing Layer Backward Pass (Output Layer)..." << std::endl;
    int num_neurons = 1;
    int num_inputs = 1;
    // Identity activation
    auto identity = [](double x) { return x; };
    auto identity_deriv = [](double x) { return 1.0; };
    
    Layer layer(num_neurons, num_inputs, identity, identity_deriv);
    layer.neurons[0].weights = {0.5};
    layer.neurons[0].bias = 0.0;
    
    std::vector<double> inputs = {2.0};
    layer.forward(inputs);
    
    // dL/da = 1.0
    std::vector<double> dL_da = {1.0};
    std::vector<double> dL_da_prev = layer.backward(dL_da); // Output layer, no next weights
    
    // delta = 1.0 * 1.0 = 1.0
    // dL/dw = 1.0 * 2.0 = 2.0
    // dL/db = 1.0
    // dL/da_prev = delta * w = 1.0 * 0.5 = 0.5
    
    assert(std::abs(layer.neurons[0].dL_dw[0] - 2.0) < 1e-9);
    assert(std::abs(dL_da_prev[0] - 0.5) < 1e-9);
    
    std::cout << "PASS: Layer Backward Pass (Output)" << std::endl;
}

int main() {
    test_layer_forward();
    test_layer_backward_output();
    std::cout << "All Layer tests passed!" << std::endl;
    return 0;
}
