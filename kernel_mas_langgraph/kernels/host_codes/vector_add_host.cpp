//----------- Host code -----------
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
        x_ptr[i] = dist(rng);;
        y_ptr[i] = dist(rng);;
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

//----------- cce code -----------
#define VL_t (256 / sizeof(float))
 
extern "C" __global__[aicore] void add_kernel(__gm__ float *x_ptr, __gm__ float *y_ptr, __gm__ float *output_ptr, uint64_t n_elements, uint64_t block_size) // observe the argument order
{
    uint64_t pid = block_idx;
    uint64_t block_start = pid * block_size;
    uint64_t num_elements_to_process = min(block_size, n_elements - block_start);

    __ubuf__ float *x_ubuf = (__ubuf__ float *)get_imm(0);
    __ubuf__ float *y_ubuf = (__ubuf__ float *)get_imm(block_size * sizeof(float));
    __ubuf__ float *output_ubuf = (__ubuf__ float *)get_imm(2 * block_size * sizeof(float));

    copy_gm_to_ubuf(x_ubuf, x_ptr + block_start, 0, 1, (num_elements_to_process * sizeof(float) + 31) / 32, 0, 0);
    copy_gm_to_ubuf(y_ubuf, y_ptr + block_start, 0, 1, (num_elements_to_process * sizeof(float) + 31) / 32, 0, 0);

    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    uint16_t inner_loopcount = (num_elements_to_process + VL_t - 1) / VL_t;

    __VEC_SCOPE__
    {
        vector_bool preg_all = pset_b32(PAT_ALL);

        for (uint16_t j = 0; j < inner_loopcount; ++j)
        {
            vector_f32 vreg_x;
            vector_f32 vreg_y;
            vector_f32 vreg_result;
            uint32_t offset = j * VL_t;

            vlds(vreg_x, x_ubuf, offset, NORM);
            vlds(vreg_y, y_ubuf, offset, NORM);
            vadd(vreg_result, vreg_x, vreg_y, preg_all, MODE_ZEROING);
            vsts(vreg_result, output_ubuf, offset, NORM_B32, preg_all);
        }
    }

    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

    copy_ubuf_to_gm(output_ptr + block_start, output_ubuf, 0, 1, (num_elements_to_process * sizeof(float) + 31) / 32, 0, 0);

    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
}