#include <random>
#include <cfloat>
#define grid_dim 1

std::tuple<std::vector<float>, std::vector<float>, uint32_t> initialize()
{
    uint32_t n_cols = 64;
    std::vector<float> input_ptr(n_cols);
    std::vector<float> output_ptr(1);

    // Initialize input array with random values
    std::mt19937 rng(std::random_device{}());
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    
    for (uint32_t i = 0; i < n_cols; i++) {
        input_ptr[i] = dist(rng);
    }

    return std::make_tuple(output_ptr, input_ptr, n_cols);
}
void cpu_reference(std::vector<float>& output_ptr, std::vector<float>& input_ptr, uint32_t n_cols)
{
    // Perform max reduction on CPU
    float max_val = -FLT_MAX;
    for (uint32_t i = 0; i < n_cols; i++) {
        if (i == 0) {
            max_val = input_ptr[i];
        } else {
            max_val = (max_val > input_ptr[i]) ? max_val : input_ptr[i];
        }
    }
    output_ptr[0] = max_val;
}
