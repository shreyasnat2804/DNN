#include "data_processor.h"
#include <iostream>
#include <vector>
#include <cassert>

int main() {
    DataProcessor processor;
    std::vector<unsigned char> raw_image(784, 255); // All white
    std::vector<std::vector<unsigned char>> raw_images = {raw_image};
    
    auto processed = processor.process_images(raw_images);
    assert(processed.size() == 1);
    assert(processed[0].size() == 784);
    assert(std::abs(processed[0][0] - 1.0) < 1e-9); // 255 -> 1.0
    
    std::cout << "Data Processor test passed!" << std::endl;
    return 0;
}
