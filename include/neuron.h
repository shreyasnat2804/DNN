#ifndef NEURON_H
#define NEURON_H

#include <vector>
#include <functional> // For std::function
#include <random>     // For weight initialization
#include <string>     // Can be used for debugging (e.g., storing activation type name)
#include <cmath>      // For std::sqrt in initialization

// Forward declaration if needed, or include specific activation functions header
// For now, we assume the std::functions are correctly provided by the caller.

class Neuron {
public:
    std::vector<double> weights;
    double bias;

    // Cached values from the last forward pass (needed for backpropagation)
    std::vector<double> last_inputs; // Inputs x_i to this neuron
    double last_z;                   // Weighted sum z = sum(w_i * x_i) + b
    double last_activation;          // Output a = activation_func(z)

    // Gradients computed during backpropagation
    std::vector<double> dL_dw; // Gradient of Loss w.r.t. weights (dL/dw_i)
    double dL_db;              // Gradient of Loss w.r.t. bias (dL/db)
    
    /**
     * The error signal for this neuron, also known as delta_j for neuron j.
     * delta_j = dL/dz_j = (dL/da_j) * (da_j/dz_j)
     * where dL/da_j is the signal received from the next layer (or loss derivative for output layer)
     * and da_j/dz_j is the derivative of this neuron's activation function w.r.t. z_j.
     */
    double delta;

private:
    int num_inputs_val; // Store the number of inputs

    // Activation function and its derivative (derivative should take z as input)
    std::function<double(double)> activation_func;           // a = func(z)
    std::function<double(double)> activation_derivative_func; // da/dz = func(z)

public:
    /**
     * @brief Constructor for Neuron.
     * @param num_inputs The number of inputs this neuron will receive (determines weight vector size).
     * @param act_func The activation function (e.g., Activations::sigmoid).
     * @param act_deriv_func_of_z The derivative of the activation function, which must take z (pre-activation sum) as input.
     * If the library derivative takes 'a' (activation output), a lambda wrapper is needed.
     * Example for sigmoid: `[](double z_val){ return Activations::sigmoid_derivative(Activations::sigmoid(z_val)); }`
     * Example for ReLU: `Activations::relu_derivative` (which already takes z).
     */
    Neuron(int num_inputs,
           std::function<double(double)> act_func,
           std::function<double(double)> act_deriv_func_of_z);

    /**
     * @brief Calculates the neuron's output given a vector of inputs.
     * Stores inputs, z (weighted sum), and a (activation output) for backpropagation.
     * @param inputs The input vector.
     * @return The neuron's activation output.
     */
    double calculate_output(const std::vector<double>& inputs);

    /**
     * @brief Computes the neuron's error signal (delta = dL/dz).
     * @param dL_da_signal The derivative of the total loss with respect to this neuron's activation (dL/da_j).
     * For output neurons, this comes from dLoss/dActivation_output.
     * For hidden neurons, this is sum_k(delta_k_next_layer * weight_jk_next_layer).
     */
    void compute_delta(double dL_da_signal);

    /**
     * @brief Computes the gradients for this neuron's weights (dL/dw) and bias (dL/db).
     * This method should be called after compute_delta().
     */
    void compute_weight_bias_gradients();

    // Note: Updating weights (e.g., `update_weights(learning_rate)`) will typically be
    // handled by an Optimizer class that accesses dL_dw and dL_db.
    // For now, the neuron is responsible for calculating and storing these gradients.

private:
    /**
     * @brief Initializes the neuron's weights randomly and bias to zero.
     * Uses a simple Xavier/Glorot-like initialization for weights.
     */
    void initialize_weights_and_bias();
};

#endif // NEURON_H