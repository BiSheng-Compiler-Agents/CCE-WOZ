#include <random>
#define grid_dim 1

std::tuple<std::vector<float>, std::vector<float>, uint32_t> initialize()
{
    uint32_t n_cols = 32;
    std::vector<float> numerator(n_cols);
    std::vector<float> row_minus_max(n_cols);
    std::mt19937 rng(std::random_device{}());
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);

    // Initialize input arrays
    for (uint32_t i = 0; i < n_cols; i++) {
        row_minus_max[i] = dist(rng);
        numerator[i] = 0.0f;
    }

    return std::make_tuple(numerator, row_minus_max, n_cols);
}
void cpu_reference(std::vector<float>& numerator, std::vector<float>& row_minus_max, uint32_t n_cols)
{
    // Perform element-wise exp operation on CPU
    for (uint32_t i = 0; i < n_cols; i++) {
        numerator[i] = std::exp(row_minus_max[i]);
    }
}
