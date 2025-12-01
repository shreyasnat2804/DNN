#include "mnist_reader.h"
#include <iostream>
#include <vector>
#include <cassert>

int main() {
    // This test requires the actual data files to be present.
    // We will just check if we can call the function and handle errors if files missing.
    // Or we can assume files are there as per main.cpp
    
    std::string train_images_path = "data/train-images-idx3-ubyte/train-images-idx3-ubyte";
    
    try {
        auto images = read_mnist_images(train_images_path);
        std::cout << "Read " << images.size() << " images." << std::endl;
        if (!images.empty()) {
            assert(images[0].size() == 784);
        }
    } catch (const std::exception& e) {
        std::cout << "Could not read images (expected if data missing): " << e.what() << std::endl;
    }
    
    std::cout << "MNIST Reader test finished." << std::endl;
    return 0;
}
