#include "../src/loss_functions.h"
#include <iostream>
#include <cassert>
#include <cmath>
#include <vector>

void test_mse() {
    std::vector<double> pred = {1.0, 2.0};
    std::vector<double> target = {1.0, 2.0};
    assert(LossFunctions::mean_squared_error(pred, target) == 0.0);
}

void test_cross_entropy() {
    std::vector<double> pred = {0.9, 0.1};
    std::vector<double> target = {1.0, 0.0};
    // -1 * log(0.9)
    double loss = LossFunctions::categorical_cross_entropy(pred, target);
    assert(loss > 0.0);
    assert(std::abs(loss - (-std::log(0.9))) < 1e-5);
}

int main() {
    test_mse();
    test_cross_entropy();
    std::cout << "All Loss tests passed!" << std::endl;
    return 0;
}
