#include <random>
#define grid_dim 1

std::tuple<std::vector<float>, std::vector<float>, std::vector<float>, uint32_t> initialize()
{
    uint32_t n_cols = 64;
    std::vector<float> output_ptr(n_cols);
    std::vector<float> input_ptr(n_cols);
    std::vector<float> max_val_ptr(1);
    std::mt19937 rng(std::random_device{}());
    std::uniform_real_distribution<float> dist(-100.0f, 100.0f);

    // Initialize input_ptr with some values
    for (uint32_t i = 0; i < n_cols; i++) {
        input_ptr[i] = dist(rng);
    }

    // Initialize max_val_ptr with some value
    max_val_ptr[0] = 32.0f;

    return std::make_tuple(output_ptr, input_ptr, max_val_ptr, n_cols);
}
void cpu_reference(std::vector<float>& output_ptr, std::vector<float>& input_ptr, std::vector<float>& max_val_ptr, uint32_t n_cols)
{
    float max_val = max_val_ptr[0];
    for (uint64_t i = 0; i < 64 && i < n_cols; i++) {
        output_ptr[i] = input_ptr[i] - max_val;
    }
}

