#include <random>
#define grid_dim 1

std::tuple<std::vector<float>, std::vector<float>, uint64_t> initialize()
{
    uint64_t n_cols = 64;
    std::vector<float> input_ptr(n_cols);
    std::vector<float> output_ptr(1); // Only one result value expected
    std::mt19937 rng(std::random_device{}());
    std::uniform_real_distribution<float> dist(-100.0f, 100.0f);
    
    // Initialize input data
    for (uint64_t i = 0; i < n_cols; i++) {
        input_ptr[i] = dist(rng); // Example initialization
    }
    
    return std::make_tuple(output_ptr, input_ptr, n_cols);
}
void cpu_reference(std::vector<float>& output_ptr, std::vector<float>& input_ptr, uint64_t n_cols)
{
    float sum = 0.0f;
    for (uint64_t i = 0; i < n_cols; i++) {
        sum += input_ptr[i];
    }
    output_ptr[0] = sum;
}
