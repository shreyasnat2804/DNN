#include "layer.h"
#include <iostream>

Layer::Layer(int num_neurons, int num_inputs_per_neuron,
             std::function<double(double)> activation_func,
             std::function<double(double)> activation_derivative_func) {
    for (int i = 0; i < num_neurons; ++i) {
        neurons.emplace_back(num_inputs_per_neuron, activation_func, activation_derivative_func);
    }
}

std::vector<double> Layer::forward(const std::vector<double>& inputs) {
    std::vector<double> outputs(neurons.size());
    
    #ifdef DNN_USE_OPENMP
    #pragma omp parallel for
    #endif
    for (size_t i = 0; i < neurons.size(); ++i) {
        outputs[i] = neurons[i].calculate_output(inputs);
    }
    return outputs;
}

std::vector<double> Layer::backward(const std::vector<double>& dL_da_next_layer,
                                    const std::vector<std::vector<double>>& next_layer_weights) {
    std::vector<double> dL_da_prev_layer(neurons[0].weights.size(), 0.0);

    // If output layer (next_layer_weights is empty), dL_da_next_layer contains dL/da for this layer directly.
    // If hidden layer, we need to compute dL/da for this layer from next layer's deltas and weights.
    
    // However, the standard backprop algorithm often propagates 'delta' backwards.
    // But our Neuron::compute_delta expects dL/da (the error signal w.r.t activation).
    
    // Case 1: Output Layer
    if (next_layer_weights.empty()) {
        #ifdef DNN_USE_OPENMP
        #pragma omp parallel for
        #endif
        for (size_t i = 0; i < neurons.size(); ++i) {
            neurons[i].compute_delta(dL_da_next_layer[i]);
            neurons[i].compute_weight_bias_gradients();
        }
    } 
    // Case 2: Hidden Layer
    else {
        // We need to compute dL/da_j for each neuron j in this layer.
        // dL/da_j = sum_k ( delta_k * w_jk ) where k is neuron in next layer.
        // But wait, the backward signature I designed receives dL_da_next_layer.
        // Actually, for hidden layers, it's more convenient to receive the 'deltas' from the next layer.
        // Let's assume dL_da_next_layer actually contains the 'deltas' from the next layer if it's a hidden layer?
        // No, that's confusing.
        
        // Let's stick to the definition:
        // The argument `dL_da_next_layer` should be the gradient of Loss w.r.t. the OUTPUT of THIS layer.
        // So for the output layer, it is dL/da.
        // For a hidden layer, it is also dL/da, which is computed by the *next* layer's backward pass and returned.
        
        #ifdef DNN_USE_OPENMP
        #pragma omp parallel for
        #endif
        for (size_t i = 0; i < neurons.size(); ++i) {
            neurons[i].compute_delta(dL_da_next_layer[i]);
            neurons[i].compute_weight_bias_gradients();
        }
    }

    // Now compute dL/da for the PREVIOUS layer to return.
    // dL/da_prev_i = sum_j ( delta_j * w_ji ) where j is neuron in THIS layer.
    // This is a reduction or matrix multiplication. 
    // Parallelizing this requires care to avoid race conditions on dL_da_prev_layer[i].
    // Better to parallelize over 'i' (inputs).
    
    #ifdef DNN_USE_OPENMP
    #pragma omp parallel for
    #endif
    for (size_t i = 0; i < dL_da_prev_layer.size(); ++i) { // i indexes inputs to this layer (neurons in prev layer)
        double sum = 0.0;
        // Inner loop over neurons can be vectorized but not easily parallelized with OpenMP reduction without overhead
        for (size_t j = 0; j < neurons.size(); ++j) {      // j indexes neurons in this layer
            dL_da_prev_layer[i] += neurons[j].delta * neurons[j].weights[i];
        }
    }

    return dL_da_prev_layer;
}

void Layer::update_weights(double learning_rate) {
    for (auto& neuron : neurons) {
        for (size_t i = 0; i < neuron.weights.size(); ++i) {
            neuron.weights[i] -= learning_rate * neuron.dL_dw[i];
        }
        neuron.bias -= learning_rate * neuron.dL_db;
    }
}
