#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <fstream>
#include <iostream>
#include <memory>
#include <vector>
#include <cassert>
#include <chrono>
#include <acl/acl.h>
#include "runtime/rt.h"
#include <any>

#define VL 64
#define EPSILON 1e-1f

#define CHECK(cmd)                                              \
    do                                                          \
    {                                                           \
        rtError_t _err = (cmd);                                 \
        if (_err != RT_ERROR_NONE)                              \
        {                                                       \
            fprintf(stderr, "%s failed at %s:%d, error: %#x\n", \
                    #cmd, __FILE__, __LINE__, _err);            \
            abort();                                            \
        }                                                       \
        else                                                    \
        {                                                       \
            printf("%s success\n", #cmd);                       \
        }                                                       \
    } while (0)

template <typename T>
struct is_vector : std::false_type {};

template <typename T, typename Alloc>
struct is_vector<std::vector<T, Alloc>> : std::true_type {};

template <typename T>
auto readFile(const std::string &fileName)
{
    std::ifstream ifs(fileName.c_str(), std::ios::in | std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open file");
    using CleanType = std::decay_t<T>;
    if constexpr (is_vector<CleanType>::value) {
        using element = typename T::value_type;
        ifs.seekg(0, std::ios::end);
        auto size = ifs.tellg() / sizeof(element);
        ifs.seekg(0, std::ios::beg);

        T vec(size);
        ifs.read(reinterpret_cast<char*>(vec.data()), size * sizeof(element));

        return vec;                
    } else {
        T var;
        ifs.read(reinterpret_cast<char*>(&var), sizeof(T));

        return var;                 
    }
}

int verify(std::vector<float> output, std::vector<float> expected)
{
    if (output.size() != expected.size())
    {
        fprintf(stderr, "❌ Size mismatch: output=%zu, expected=%zu\n", output.size(), expected.size());
        return 1;
    }

    for (size_t i = 0; i < expected.size(); i++)
    {
        if (std::isnan(output[i]) || std::isnan(expected[i]))
        {
            fprintf(stderr, "❌ NaN detected at index %zu: output=%.6f, expected=%.6f\n", i, output[i], expected[i]);
            return 1;
        }

        float diff = fabsf(output[i] - expected[i]);
        if (diff > EPSILON)
        {
            fprintf(stderr, "❌ Mismatch at index %zu: output=%.6f, expected=%.6f\n", i, output[i], expected[i]);
            return 1;
        }
    }
    return 0;
}

std::tuple<std::vector<float>, std::vector<float>, int, int, int, int, int, int> readIOFiles(bool read_inputs)
{
    std::string folder;
    if (read_inputs) {
        folder = "./input_data/";
    } else {
        folder = "./golden_data/";
    }
    std::string fileName;
    std::ifstream ifs;
    std::ifstream::pos_type fileSize;

    fileName = folder + "output_ptr.data";
    std::vector<float> output_ptr = readFile<std::vector<float>>(fileName);
    fileName = folder + "input_ptr.data";
    std::vector<float> input_ptr = readFile<std::vector<float>>(fileName);
    fileName = folder + "input_row_stride.data";
    int input_row_stride = readFile<int>(fileName);
    fileName = folder + "output_row_stride.data";
    int output_row_stride = readFile<int>(fileName);
    fileName = folder + "n_rows.data";
    int n_rows = readFile<int>(fileName);
    fileName = folder + "n_cols.data";
    int n_cols = readFile<int>(fileName);
    fileName = folder + "BLOCK_SIZE.data";
    int BLOCK_SIZE = readFile<int>(fileName);
    fileName = folder + "num_stages.data";
    int num_stages = readFile<int>(fileName);

    return std::make_tuple(output_ptr, input_ptr, input_row_stride, output_row_stride, n_rows, n_cols, BLOCK_SIZE, num_stages);
}

void run_softmax_kernel(std::vector<float> &host_input, std::vector<float> &host_output, uint64_t input_row_stride, uint64_t output_row_stride, uint64_t n_rows, uint64_t n_cols, uint64_t BLOCK_SIZE, uint64_t num_stages)
{
    // === Load and register binary ===
    CHECK(rtSetDevice(0));
    CHECK(rtDeviceReset(0));
    CHECK(rtSetDevice(0));

    auto binary_data = readFile<std::vector<char>>("./fused_softmax_kernel.o");
    rtDevBinary_t binary;
    binary.magic = RT_DEV_BINARY_MAGIC_ELF;
    binary.version = 0;
    binary.data = (char *)binary_data.data();
    binary.length = binary_data.size();

    void *binHandle = nullptr;
    CHECK(rtDevBinaryRegister(&binary, &binHandle));

    std::shared_ptr<int> funcHandle = std::make_shared<int>();
    CHECK(rtFunctionRegister(binHandle, (void *)(funcHandle.get()), "softmax_kernel", "softmax_kernel", 0));

    // === Create stream ===
    rtStream_t stream = nullptr;
    CHECK(rtStreamCreate(&stream, 0));

    // === Allocate and initialize host memory ===
    size_t total_elems = n_rows * n_cols;
    float *x_host = host_input.data();
    float *y_host = host_output.data();

    // === Allocate device memory ===
    void *x_dev = nullptr, *y_dev = nullptr;
    CHECK(rtMalloc(&x_dev, total_elems * sizeof(float), RT_MEMORY_HBM | RT_MEMORY_POLICY_NONE, 0));
    CHECK(rtMalloc(&y_dev, total_elems * sizeof(float), RT_MEMORY_HBM | RT_MEMORY_POLICY_NONE, 0));

    // === Copy input to device ===
    CHECK(rtMemcpy(x_dev, total_elems * sizeof(float), x_host, total_elems * sizeof(float), RT_MEMCPY_HOST_TO_DEVICE));

    // === Kernel launch ===
    void *args[] = {y_dev, x_dev, (void *)input_row_stride, (void *)output_row_stride, (void *)n_rows, (void *)n_cols, (void *)BLOCK_SIZE, (void *)num_stages};

    CHECK(rtKernelLaunch((void *)funcHandle.get(), n_rows, args, sizeof(args), nullptr, stream));
    CHECK(rtStreamSynchronize(stream));

    // === Copy result back ===
    CHECK(rtMemcpy(y_host, total_elems * sizeof(float), y_dev, total_elems * sizeof(float), RT_MEMCPY_DEVICE_TO_HOST));

    // === Free resources ===
    CHECK(rtFree(x_dev));
    CHECK(rtFree(y_dev));
    CHECK(rtStreamDestroy(stream));
    CHECK(rtDeviceReset(0));
}

int main()
{
    std::cout << "----==== Starting fused_softmax ====----\n";

    auto [output_ptr, input_ptr, input_row_stride, output_row_stride, n_rows, n_cols, BLOCK_SIZE, num_stages] = readIOFiles(true);

    std::cout << "Output size: " << output_ptr.size() << std::endl;

    // Run kernel on Ascend device
    run_softmax_kernel(input_ptr, output_ptr, input_row_stride, output_row_stride, n_rows, n_cols, BLOCK_SIZE, num_stages);

    auto [output_ptr_copy, input_ptr_copy, input_row_stride_copy, output_row_stride_copy, n_rows_copy, n_cols_copy, BLOCK_SIZE_copy, num_stages_copy] = readIOFiles(false);

    // Verify results
    if (verify(output_ptr, output_ptr_copy))
    {
        fprintf(stderr, "❌ Output mismatch.\n");

        return 1;
    }
    
    fprintf(stdout, "✅ CCE kernel output matches Triton kernel output.\n");

    return 0;
}
