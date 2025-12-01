#include "activation_functions.h"
#include <iostream>
#include <cassert>
#include <cmath>
#include <vector>

void test_sigmoid() {
    double val = Activations::sigmoid(0.0);
    assert(std::abs(val - 0.5) < 1e-9);
}

void test_relu() {
    assert(Activations::relu(1.0) == 1.0);
    assert(Activations::relu(-1.0) == 0.0);
}

void test_softmax() {
    std::vector<double> input = {1.0, 2.0, 3.0};
    std::vector<double> output = Activations::softmax(input);
    
    double sum = 0.0;
    for (double v : output) sum += v;
    
    assert(std::abs(sum - 1.0) < 1e-9);
    // exp(3) is largest, so output[2] should be largest
    assert(output[2] > output[1]);
    assert(output[1] > output[0]);
}

int main() {
    test_sigmoid();
    test_relu();
    test_softmax();
    std::cout << "All Activation tests passed!" << std::endl;
    return 0;
}
