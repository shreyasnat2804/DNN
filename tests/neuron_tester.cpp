#include "neuron.h"
#include "activation_functions.h"
#include <iostream>
#include <vector>
#include <cassert>
#include <cmath>

void test_neuron_initialization() {
    std::cout << "Testing Neuron Initialization..." << std::endl;
    int num_inputs = 3;
    Neuron n(num_inputs, Activations::sigmoid, Activations::sigmoid_derivative);
    
    assert(n.weights.size() == static_cast<size_t>(num_inputs));
    assert(n.bias == 0.0);
    std::cout << "PASS: Neuron Initialization" << std::endl;
}

void test_neuron_forward() {
    std::cout << "Testing Neuron Forward Pass..." << std::endl;
    int num_inputs = 2;
    Neuron n(num_inputs, Activations::relu, Activations::relu_derivative);
    
    // Manually set weights and bias for predictability
    n.weights = {0.5, -0.5};
    n.bias = 0.1;
    
    std::vector<double> inputs = {1.0, 2.0};
    // z = 0.5*1.0 + (-0.5)*2.0 + 0.1 = 0.5 - 1.0 + 0.1 = -0.4
    // relu(-0.4) = 0.0
    
    double output = n.calculate_output(inputs);
    assert(std::abs(output - 0.0) < 1e-9);
    
    inputs = {2.0, 1.0};
    // z = 0.5*2.0 + (-0.5)*1.0 + 0.1 = 1.0 - 0.5 + 0.1 = 0.6
    // relu(0.6) = 0.6
    output = n.calculate_output(inputs);
    assert(std::abs(output - 0.6) < 1e-9);
    
    std::cout << "PASS: Neuron Forward Pass" << std::endl;
}

void test_neuron_backward() {
    std::cout << "Testing Neuron Backward Pass..." << std::endl;
    int num_inputs = 2;
    // Use identity activation for simplicity in gradient check: f(z)=z, f'(z)=1
    auto identity = [](double x) { return x; };
    auto identity_deriv = [](double x) { return 1.0; };
    
    Neuron n(num_inputs, identity, identity_deriv);
    n.weights = {0.5, -0.5};
    n.bias = 0.0;
    
    std::vector<double> inputs = {1.0, 2.0};
    n.calculate_output(inputs); // z = -0.5
    
    // Assume dL/da = 2.0
    double dL_da = 2.0;
    n.compute_delta(dL_da); // delta = dL/da * f'(z) = 2.0 * 1.0 = 2.0
    
    n.compute_weight_bias_gradients();
    
    // dL/dw0 = delta * x0 = 2.0 * 1.0 = 2.0
    // dL/dw1 = delta * x1 = 2.0 * 2.0 = 4.0
    // dL/db = delta = 2.0
    
    assert(std::abs(n.dL_dw[0] - 2.0) < 1e-9);
    assert(std::abs(n.dL_dw[1] - 4.0) < 1e-9);
    assert(std::abs(n.dL_db - 2.0) < 1e-9);
    
    std::cout << "PASS: Neuron Backward Pass" << std::endl;
}

int main() {
    test_neuron_initialization();
    test_neuron_forward();
    test_neuron_backward();
    std::cout << "All Neuron tests passed!" << std::endl;
    return 0;
}