#include <random>
#define grid_dim 1

std::tuple<std::vector<float>, std::vector<float>, std::vector<uint64_t>, uint64_t> initialize()
{
    uint64_t n_cols = 64;
    std::vector<float> output_ptr(n_cols);
    std::vector<float> softmax_output(n_cols);
    std::vector<uint64_t> row_start_ptr(n_cols);
    std::mt19937 rng(std::random_device{}());
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    
    // Initialize input vectors
    for (uint64_t i = 0; i < n_cols; i++) {
        softmax_output[i] = dist(rng);
        row_start_ptr[i] = i;
        output_ptr[i] = 0.0f;
    }
    
    return std::make_tuple(output_ptr, softmax_output, row_start_ptr, n_cols);
}
void cpu_reference(std::vector<float>& output_ptr, std::vector<float>& softmax_output, std::vector<uint64_t>& row_start_ptr, uint64_t n_cols)
{
    // Simulate the kernel logic:
    // For each index i, copy softmax_output[i] to output_ptr[row_start_ptr[i]]
    for (uint64_t i = 0; i < n_cols && i < n_cols; i++) {
        output_ptr[row_start_ptr[i]] = softmax_output[i];
    }
}
