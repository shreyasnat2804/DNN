
#include "../src/network.h"
#include "../src/activation_functions.h"
#include <iostream>
#include <vector>
#include <cassert>
#include <cmath>

void test_network_structure() {
    std::cout << "Testing Network Structure..." << std::endl;
    Network net;
    // Input size 2, Hidden layer 3 neurons, Output layer 1 neuron
    net.add_layer(3, Activations::relu, Activations::relu_derivative, 2);
    net.add_layer(1, Activations::sigmoid, Activations::sigmoid_derivative);
    
    assert(net.layers.size() == 2);
    assert(net.layers[0].neurons.size() == 3);
    assert(net.layers[0].neurons[0].weights.size() == 2);
    assert(net.layers[1].neurons.size() == 1);
    assert(net.layers[1].neurons[0].weights.size() == 3);
    
    std::cout << "PASS: Network Structure" << std::endl;
}

void test_network_forward() {
    std::cout << "Testing Network Forward Pass..." << std::endl;
    Network net;
    auto identity = [](double x) { return x; };
    auto identity_deriv = [](double x) { return 1.0; };
    
    net.add_layer(2, identity, identity_deriv, 2);
    net.add_layer(1, identity, identity_deriv);
    
    // Set weights manually
    // Layer 0: Identity mapping
    net.layers[0].neurons[0].weights = {1.0, 0.0};
    net.layers[0].neurons[1].weights = {0.0, 1.0};
    
    // Layer 1: Sum
    net.layers[1].neurons[0].weights = {1.0, 1.0};
    
    std::vector<double> inputs = {2.0, 3.0};
    std::vector<double> output = net.forward(inputs);
    
    // Layer 0 out: {2.0, 3.0}
    // Layer 1 out: 2.0 + 3.0 = 5.0
    
    assert(output.size() == 1);
    assert(std::abs(output[0] - 5.0) < 1e-9);
    
    std::cout << "PASS: Network Forward Pass" << std::endl;
}

int main() {
    test_network_structure();
    test_network_forward();
    std::cout << "All Network tests passed!" << std::endl;
    return 0;
}
