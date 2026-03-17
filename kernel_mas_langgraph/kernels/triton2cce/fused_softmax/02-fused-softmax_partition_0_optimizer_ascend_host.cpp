#include <random>
#define grid_dim 1

std::tuple<std::vector<float>, std::vector<float>, std::vector<uint64_t>, uint64_t, uint64_t> initialize() {
    const uint64_t n_cols = 64;
    const uint64_t row_idx = 0;
    const uint64_t row_start = 0;

    std::vector<float> input_ptr(n_cols);
    std::vector<float> output_ptr(n_cols);
    std::vector<uint64_t> row_start_ptr = {row_start};
    std::mt19937 rng(std::random_device{}());
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);

    // Initialize input data
    for (uint64_t i = 0; i < n_cols; ++i) {
        input_ptr[i] = dist(rng);
    }

    return std::make_tuple(output_ptr, input_ptr, row_start_ptr, row_idx, n_cols);
}
void cpu_reference(std::vector<float>& output_ptr, std::vector<float>& input_ptr, std::vector<uint64_t>& row_start_ptr, uint64_t row_idx, uint64_t n_cols) {
    const uint64_t total_elements = 64;
    const float fill_value = -3.402823e38f; // -FLT_MAX

    // Simulate kernel operation
    uint64_t start_pos = row_start_ptr[0];
    for (uint64_t i = 0; i < total_elements; ++i) {
        if (i < n_cols) {
            output_ptr[i] = input_ptr[start_pos + i];
        } else {
            output_ptr[i] = fill_value;
        }
    }
}

