CXX = g++
CXXFLAGS = -std=c++17 -Iinclude -Wall -Wextra -O3
SRC_DIR = src
INCLUDE_DIR = include
EXAMPLES_DIR = examples
TESTS_DIR = tests
BUILD_DIR = build

# Source files
SRCS = $(wildcard $(SRC_DIR)/*.cpp)
OBJS = $(SRCS:$(SRC_DIR)/%.cpp=$(BUILD_DIR)/%.o)

# Targets
TARGET = mnist_training
TESTS = neuron_test layer_test network_test activation_test loss_test mnist_reader_test data_processor_test

all: $(TARGET)

# Optimized build with OpenMP and Native Architecture
optimized: CXXFLAGS += -fopenmp -march=native -DDNN_USE_OPENMP
optimized: $(TARGET)

# Main Example
$(TARGET): $(OBJS) $(EXAMPLES_DIR)/mnist_training.cpp
	$(CXX) $(CXXFLAGS) $(OBJS) $(EXAMPLES_DIR)/mnist_training.cpp -o $@

# Object files
$(BUILD_DIR)/%.o: $(SRC_DIR)/%.cpp
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

# Tests
tests: $(TESTS)

neuron_test: $(OBJS) $(TESTS_DIR)/neuron_tester.cpp
	$(CXX) $(CXXFLAGS) $(OBJS) $(TESTS_DIR)/neuron_tester.cpp -o $(TESTS_DIR)/$@

layer_test: $(OBJS) $(TESTS_DIR)/layer_tester.cpp
	$(CXX) $(CXXFLAGS) $(OBJS) $(TESTS_DIR)/layer_tester.cpp -o $(TESTS_DIR)/$@

network_test: $(OBJS) $(TESTS_DIR)/network_tester.cpp
	$(CXX) $(CXXFLAGS) $(OBJS) $(TESTS_DIR)/network_tester.cpp -o $(TESTS_DIR)/$@

activation_test: $(OBJS) $(TESTS_DIR)/activation_tester.cpp
	$(CXX) $(CXXFLAGS) $(OBJS) $(TESTS_DIR)/activation_tester.cpp -o $(TESTS_DIR)/$@

loss_test: $(OBJS) $(TESTS_DIR)/loss_tester.cpp
	$(CXX) $(CXXFLAGS) $(OBJS) $(TESTS_DIR)/loss_tester.cpp -o $(TESTS_DIR)/$@

mnist_reader_test: $(OBJS) $(TESTS_DIR)/mnist_reader_tester.cpp
	$(CXX) $(CXXFLAGS) $(OBJS) $(TESTS_DIR)/mnist_reader_tester.cpp -o $(TESTS_DIR)/$@

data_processor_test: $(OBJS) $(TESTS_DIR)/data_processor_tester.cpp
	$(CXX) $(CXXFLAGS) $(OBJS) $(TESTS_DIR)/data_processor_tester.cpp -o $(TESTS_DIR)/$@

clean:
	rm -rf $(BUILD_DIR) $(TARGET) $(TESTS_DIR)/*_test

.PHONY: all clean tests
