#include "neuron.h"
#include <stdexcept>   // For std::invalid_argument
#include <numeric>     // For std::inner_product (alternative for sum, not used directly here)
#include <vector>
#include <functional>
#include <random>      // For std::random_device, std::mt19937, std::uniform_real_distribution
#include <cmath>       // For std::sqrt

Neuron::Neuron(int num_inputs,
               std::function<double(double)> act_func,
               std::function<double(double)> act_deriv_func_of_z)
    : bias(0.0),                                         // Initialized in order of declaration
      last_z(0.0),
      last_activation(0.0),
      dL_db(0.0),
      delta(0.0),
      num_inputs_val(num_inputs),                        // num_inputs_val declared before functions
      activation_func(act_func),
      activation_derivative_func(act_deriv_func_of_z)
{
    // Constructor body
    if (num_inputs <= 0) {
        throw std::invalid_argument("Neuron: Number of inputs must be positive.");
    }
    // Check if std::function objects are callable (i.e., not empty)
    if (!this->activation_func || !this->activation_derivative_func) { // 'this->' is optional but can add clarity
        throw std::invalid_argument("Neuron: Activation function and its derivative must be provided.");
    }

    // Initialize vectors. These are default-constructed before the initializer list
    // members with explicit initializers are processed, then handled here.
    weights.resize(num_inputs_val);
    dL_dw.resize(num_inputs_val, 0.0); // Initialize gradients to zero
    last_inputs.resize(num_inputs_val, 0.0); // Initialize cache

    initialize_weights_and_bias();
}

void Neuron::initialize_weights_and_bias() {
    std::random_device rd;
    std::mt19937 gen(rd());

    // Using a common variant of Xavier/Glorot initialization suitable for activations
    // that are roughly linear around 0 (like tanh, or normalized inputs for sigmoid/relu).
    // The limit helps keep initial outputs in a range where activations are not saturated.
    double limit = std::sqrt(1.0 / static_cast<double>(num_inputs_val));
    // For ReLU, He initialization (std::sqrt(2.0 / num_inputs_val)) is often preferred.
    // This can be made more sophisticated or configurable later.
    std::uniform_real_distribution<> dis(-limit, limit);

    for (int i = 0; i < num_inputs_val; ++i) {
        weights[i] = dis(gen);
    }
    bias = 0.0; // Bias is often initialized to 0 or a small constant.
}

double Neuron::calculate_output(const std::vector<double>& inputs) {
    if (inputs.size() != static_cast<size_t>(num_inputs_val)) {
        throw std::invalid_argument("Neuron: Number of inputs in calculate_output does not match neuron's expected number of inputs.");
    }

    last_inputs = inputs; // Cache inputs for backpropagation

    // Calculate weighted sum (z)
    last_z = bias; // Start with bias
    for (int i = 0; i < num_inputs_val; ++i) {
        last_z += weights[i] * last_inputs[i];
    }
    // Alternative using std::inner_product:
    // last_z = std::inner_product(weights.begin(), weights.end(), inputs.begin(), bias);

    // Apply activation function
    last_activation = activation_func(last_z);

    return last_activation;
}

void Neuron::compute_delta(double dL_da_signal) {
    // delta_j = (dL/da_j) * (da_j/dz_j)
    // dL_da_signal is dL/da_j
    // activation_derivative_func(last_z) is da_j/dz_j
    double da_dz = activation_derivative_func(last_z);
    delta = dL_da_signal * da_dz;
}

void Neuron::compute_weight_bias_gradients() {
    // Gradient for weights: dL/dw_ij = dL/dz_j * x_i = delta_j * x_i
    for (int i = 0; i < num_inputs_val; ++i) {
        dL_dw[i] = delta * last_inputs[i];
    }

    // Gradient for bias: dL/db_j = dL/dz_j * 1 = delta_j
    dL_db = delta;
}