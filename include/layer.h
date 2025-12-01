#ifndef LAYER_H
#define LAYER_H

#include "neuron.h"
#include <vector>
#include <functional>

class Layer {
public:
    std::vector<Neuron> neurons;

    /**
     * @brief Constructor for Layer.
     * @param num_neurons Number of neurons in this layer.
     * @param num_inputs_per_neuron Number of inputs each neuron receives (size of previous layer).
     * @param activation_func Activation function for neurons.
     * @param activation_derivative_func Derivative of activation function.
     */
    Layer(int num_neurons, int num_inputs_per_neuron,
          std::function<double(double)> activation_func,
          std::function<double(double)> activation_derivative_func);

    /**
     * @brief Performs forward pass for the layer.
     * @param inputs Input vector.
     * @return Output vector (activations of all neurons).
     */
    std::vector<double> forward(const std::vector<double>& inputs);

    /**
     * @brief Performs backward pass for the layer.
     * Computes deltas for all neurons and returns the error signal for the previous layer.
     * @param dL_da_next_layer Gradients from the next layer (or loss gradients for output layer).
     * @param next_layer_weights Weights of the next layer (needed to propagate error back).
     *                           Empty if this is the output layer.
     * @return Error signal for the previous layer (dL/da_prev).
     */
    std::vector<double> backward(const std::vector<double>& dL_da_next_layer,
                                 const std::vector<std::vector<double>>& next_layer_weights = {});

    /**
     * @brief Updates weights and biases for all neurons.
     * @param learning_rate Learning rate for SGD.
     */
    void update_weights(double learning_rate);
};

#endif // LAYER_H
