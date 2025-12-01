#include "mnist_reader.h"
#include "data_processor.h"
#include "network.h"
#include "activation_functions.h"
#include "loss_functions.h"
#include <iostream>
#include <string>
#include <vector>
#include <iomanip>
#include <algorithm> // For std::shuffle
#include <random>    // For std::mt19937
#include <numeric>   // For std::iota

int main() {
    try {
        std::string train_images_path = "data/train-images-idx3-ubyte/train-images-idx3-ubyte";
        std::string train_labels_path = "data/train-labels-idx1-ubyte/train-labels-idx1-ubyte";
        std::string test_images_path = "data/t10k-images-idx3-ubyte/t10k-images-idx3-ubyte";
        std::string test_labels_path = "data/t10k-labels-idx1-ubyte/t10k-labels-idx1-ubyte";

        // --- 1. Read Raw Data ---
        std::cout << "--- Reading Raw Data ---" << std::endl;
        auto raw_train_images = read_mnist_images(train_images_path);
        auto raw_train_labels = read_mnist_labels(train_labels_path);
        auto raw_test_images = read_mnist_images(test_images_path);
        auto raw_test_labels = read_mnist_labels(test_labels_path);

        std::cout << "Read " << raw_train_images.size() << " training images." << std::endl;
        std::cout << "Read " << raw_test_images.size() << " test images." << std::endl;

        // --- 2. Process Data ---
        std::cout << "\n--- Processing Data ---" << std::endl;
        DataProcessor processor;
        auto train_images = processor.process_images(raw_train_images);
        // auto train_labels = processor.process_labels(raw_train_labels); // Not needed if we use raw labels for index
        auto test_images = processor.process_images(raw_test_images);
        // auto test_labels = processor.process_labels(raw_test_labels);

        // --- 3. Initialize Network ---
        std::cout << "\n--- Initializing Network ---" << std::endl;
        Network net;
        // 784 -> 128 -> 64 -> 10
        net.add_layer(128, Activations::relu, Activations::relu_derivative, 784);
        net.add_layer(64, Activations::relu, Activations::relu_derivative);
        // Output layer uses Identity activation. Softmax is applied to the output vector.
        net.add_layer(10, Activations::identity, Activations::identity_derivative);

        // --- 4. Training Loop ---
        std::cout << "\n--- Starting Training ---" << std::endl;
        int epochs = 5;
        int batch_size = 32;
        double learning_rate = 0.01;
        bool verbose = true; // Verbose flag
        int log_interval = 100; // Log every 100 batches

        std::vector<int> indices(train_images.size());
        std::iota(indices.begin(), indices.end(), 0);
        std::random_device rd;
        std::mt19937 g(rd());

        for (int epoch = 0; epoch < epochs; ++epoch) {
            std::shuffle(indices.begin(), indices.end(), g);
            double total_loss = 0.0;
            int correct_predictions = 0;
            int batch_count = 0;

            for (size_t i = 0; i < indices.size(); i += batch_size) {
                batch_count++;
                double batch_loss = 0.0;
                int batch_correct = 0;
                int current_batch_size = 0;

                // Mini-batch (simulated by iterating through batch)
                for (size_t j = 0; j < static_cast<size_t>(batch_size) && (i + j) < indices.size(); ++j) {
                    current_batch_size++;
                    int idx = indices[i + j];
                    
                    // Convert float input to double
                    const auto& float_input = train_images[idx];
                    std::vector<double> input(float_input.begin(), float_input.end());
                    
                    int true_label = static_cast<int>(raw_train_labels[idx]);

                    // Forward (returns logits)
                    std::vector<double> logits = net.forward(input);
                    
                    // Apply Softmax
                    std::vector<double> probs = Activations::softmax(logits);

                    // Loss
                    double loss = LossFunctions::categorical_cross_entropy_with_index(probs, true_label);
                    total_loss += loss;
                    batch_loss += loss;

                    // Accuracy
                    int predicted_label = 0;
                    double max_prob = probs[0];
                    for (int k = 1; k < 10; ++k) {
                        if (probs[k] > max_prob) {
                            max_prob = probs[k];
                            predicted_label = k;
                        }
                    }
                    if (predicted_label == true_label) {
                        correct_predictions++;
                        batch_correct++;
                    }

                    // Backward
                    // dL/dz = p - y (gradient w.r.t logits)
                    std::vector<double> dL_dz = LossFunctions::categorical_cross_entropy_softmax_derivative_with_index(probs, true_label);
                    
                    // Pass dL/dz to network. 
                    // Since last layer is Identity (derivative = 1), delta = dL/dz * 1 = dL/dz.
                    // This correctly propagates the gradients.
                    net.backward(dL_dz);
                    
                    // Update weights (SGD per sample)
                    net.update_weights(learning_rate);
                }
                
                if (verbose && (batch_count % log_interval == 0)) {
                    std::cout << "Epoch " << epoch + 1 << " Batch " << batch_count 
                              << " - Loss: " << batch_loss / current_batch_size 
                              << " - Accuracy: " << static_cast<double>(batch_correct) / current_batch_size * 100.0 << "%" << std::endl;
                }
            }

            double avg_loss = total_loss / train_images.size();
            double accuracy = static_cast<double>(correct_predictions) / train_images.size() * 100.0;
            std::cout << "Epoch " << epoch + 1 << "/" << epochs 
                      << " - Training Loss: " << avg_loss 
                      << " - Training Accuracy: " << accuracy << "%" << std::endl;

            // --- Validation Phase ---
            double val_total_loss = 0.0;
            int val_correct_predictions = 0;

            for (size_t i = 0; i < test_images.size(); ++i) {
                // Convert float input to double
                const auto& float_input = test_images[i];
                std::vector<double> input(float_input.begin(), float_input.end());
                
                int true_label = static_cast<int>(raw_test_labels[i]);

                // Forward (returns logits)
                std::vector<double> logits = net.forward(input);
                
                // Apply Softmax
                std::vector<double> probs = Activations::softmax(logits);

                // Loss
                double loss = LossFunctions::categorical_cross_entropy_with_index(probs, true_label);
                val_total_loss += loss;

                // Accuracy
                int predicted_label = 0;
                double max_prob = probs[0];
                for (int k = 1; k < 10; ++k) {
                    if (probs[k] > max_prob) {
                        max_prob = probs[k];
                        predicted_label = k;
                    }
                }
                if (predicted_label == true_label) {
                    val_correct_predictions++;
                }
            }

            double val_avg_loss = val_total_loss / test_images.size();
            double val_accuracy = static_cast<double>(val_correct_predictions) / test_images.size() * 100.0;
            std::cout << "Epoch " << epoch + 1 << "/" << epochs 
                      << " - Validation Loss: " << val_avg_loss 
                      << " - Validation Accuracy: " << val_accuracy << "%" << std::endl;
        }

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}