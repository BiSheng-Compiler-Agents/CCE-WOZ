#include <random>
#define grid_dim 1

std::tuple<std::vector<float>, std::vector<float>, std::vector<float>, uint32_t> initialize()
{
    uint32_t n_cols = 64;
    std::vector<float> output_ptr(n_cols);
    std::vector<float> numerator_ptr(n_cols);
    std::vector<float> sum_val_ptr(1);
    std::mt19937 rng(std::random_device{}());
    std::uniform_real_distribution<float> dist(-100.0f, 100.0f);

    // Initialize input arrays with some test values
    for (uint32_t i = 0; i < n_cols; i++) {
        numerator_ptr[i] = dist(rng);
    }
    sum_val_ptr[0] = 2.0f; // Example sum value

    return std::make_tuple(output_ptr, numerator_ptr, sum_val_ptr, n_cols);
}
void cpu_reference(std::vector<float>& output_ptr, std::vector<float>& numerator_ptr, std::vector<float>& sum_val_ptr, uint32_t n_cols)
{
    float sum_val = sum_val_ptr[0];
    for (uint32_t i = 0; i < n_cols; i++) {
        output_ptr[i] = numerator_ptr[i] / sum_val;
    }
}
