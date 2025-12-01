#include "network.h"
#include <stdexcept>
#include <iostream>

void Network::add_layer(int num_neurons,
                        std::function<double(double)> activation_func,
                        std::function<double(double)> activation_derivative_func,
                        int input_size) {
    int num_inputs_per_neuron = input_size;

    if (layers.empty()) {
        if (num_inputs_per_neuron <= 0) {
            throw std::invalid_argument("Network::add_layer: Input size must be specified and positive for the first layer.");
        }
    } else {
        if (num_inputs_per_neuron > 0) {
             // User specified input size for a non-first layer. Check consistency.
             if (num_inputs_per_neuron != static_cast<int>(layers.back().neurons.size())) {
                 throw std::invalid_argument("Network::add_layer: Specified input size does not match previous layer's output size.");
             }
        } else {
            // Infer from previous layer
            num_inputs_per_neuron = layers.back().neurons.size();
        }
    }
    
    layers.emplace_back(num_neurons, num_inputs_per_neuron, activation_func, activation_derivative_func);
}

std::vector<double> Network::forward(const std::vector<double>& inputs) {
    if (layers.empty()) {
        return inputs; // Or throw error?
    }

    std::vector<double> current_input = inputs;
    for (auto& layer : layers) {
        current_input = layer.forward(current_input);
    }
    return current_input;
}

void Network::backward(const std::vector<double>& loss_gradients) {
    if (layers.empty()) return;

    // The loss gradients are the dL/da for the last layer.
    std::vector<double> current_gradients = loss_gradients;

    // Iterate backwards from the last layer to the first
    for (int i = layers.size() - 1; i >= 0; --i) {
        // For the last layer, next_layer_weights is empty.
        // For hidden layers, we pass the weights of the layer *after* it (which is layer i+1).
        
        if (i == static_cast<int>(layers.size()) - 1) {
            // Output layer
            current_gradients = layers[i].backward(current_gradients, {});
        } else {
            // Hidden layer
            // We need to pass the weights of layer i+1.
            // Construct a vector of weight vectors from layer i+1.
            std::vector<std::vector<double>> next_weights;
            next_weights.reserve(layers[i+1].neurons.size());
            for (const auto& neuron : layers[i+1].neurons) {
                next_weights.push_back(neuron.weights);
            }
            
            current_gradients = layers[i].backward(current_gradients, next_weights);
        }
    }
}

void Network::update_weights(double learning_rate) {
    for (auto& layer : layers) {
        layer.update_weights(learning_rate);
    }
}
