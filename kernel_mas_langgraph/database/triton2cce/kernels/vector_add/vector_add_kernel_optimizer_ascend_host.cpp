#include <random>

// define grid_dim
#define grid_dim 1

// initialize function
std::tuple<std::vector<float>, std::vector<float>, std::vector<float>, uint32_t, uint32_t> initialize()
{
    uint32_t n_elements = 64;
    uint32_t block_size = 64;
    std::vector<float> x_ptr(n_elements);
    std::vector<float> y_ptr(n_elements);
    std::vector<float> output_ptr(n_elements);
    std::mt19937 rng(std::random_device{}());
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);

    // Initialize matrices A and B with some values
    for (uint32_t i = 0; i < n_elements; i++) {
        x_ptr[i] = dist(rng);
        y_ptr[i] = dist(rng);
        output_ptr[i] = 0.0;
    }

    return std::make_tuple(x_ptr, y_ptr, output_ptr, n_elements, block_size);
}

// cpu_reference function
void cpu_reference(std::vector<float>& x_ptr, std::vector<float>& y_ptr, std::vector<float>& output_ptr, uint32_t n_elements, uint32_t block_size)
{
    // Perform element-wise add on CPU
    for (uint32_t i = 0; i < n_elements; i++) {
        output_ptr[i] = x_ptr[i] + y_ptr[i];
    }
}
