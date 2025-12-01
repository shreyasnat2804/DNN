#ifndef NETWORK_H
#define NETWORK_H

#include "layer.h"
#include <vector>
#include <functional>

class Network {
public:
    std::vector<Layer> layers;

    /**
     * @brief Adds a layer to the network.
     * @param num_neurons Number of neurons in the new layer.
     * @param activation_func Activation function for the new layer.
     * @param activation_derivative_func Derivative of activation function.
     * @param input_size (Optional) Number of inputs for this layer. Required for the first layer.
     *                   If 0 (default), it is inferred from the previous layer's size.
     */
    void add_layer(int num_neurons,
                   std::function<double(double)> activation_func,
                   std::function<double(double)> activation_derivative_func,
                   int input_size = 0);

    /**
     * @brief Performs forward pass through the entire network.
     * @param inputs Input vector to the first layer.
     * @return Output vector from the last layer.
     */
    std::vector<double> forward(const std::vector<double>& inputs);

    /**
     * @brief Performs backward pass through the entire network.
     * @param loss_gradients Gradients of the loss function w.r.t. the network output.
     */
    void backward(const std::vector<double>& loss_gradients);

    /**
     * @brief Updates weights and biases for all layers.
     * @param learning_rate Learning rate for SGD.
     */
    void update_weights(double learning_rate);
};

#endif // NETWORK_H
