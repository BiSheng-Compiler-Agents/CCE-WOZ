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

#define EPSILON 1e-2f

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

std::tuple<std::vector<float>, std::vector<float>, std::vector<float>, int, int> readIOFiles(bool read_inputs)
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

    fileName = folder + "x_ptr.data";
    std::vector<float> x_ptr = readFile<std::vector<float>>(fileName);
    fileName = folder + "y_ptr.data";
    std::vector<float> y_ptr = readFile<std::vector<float>>(fileName);
    fileName = folder + "output_ptr.data";
    std::vector<float> output_ptr = readFile<std::vector<float>>(fileName);
    fileName = folder + "n_elements.data";
    int n_elements = readFile<int>(fileName);
    fileName = folder + "block_size.data";
    int BLOCK_SIZE = readFile<int>(fileName);

    return std::make_tuple(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE);
}

void run_add_kernel(const std::vector<float> &host_input1, const std::vector<float> &host_input2, std::vector<float> &host_output, uint64_t block_size, uint64_t num_elements)
{
    rtError_t error;
    error = rtSetDevice(0);
    assert(error == RT_ERROR_NONE && "rtSetDevice 0 failed");

    error = rtDeviceReset(0);
    assert(error == RT_ERROR_NONE && "rtDeviceReset 0 failed");

    error = rtSetDevice(0);
    assert(error == RT_ERROR_NONE && "rtSetDevice 1 failed");

    void *dev_input1;
    void *dev_input2;
    void *dev_output;
    void *block_size_arg = (void *)block_size;
    void *num_elements_arg = (void *)num_elements;
    size_t input_size = host_input1.size() * sizeof(float);

    // Allocate device memory
    error = aclrtMalloc(&dev_input1, input_size, ACL_MEM_MALLOC_NORMAL_ONLY);
    assert(error == RT_ERROR_NONE && "aclrtMalloc 1 failed");

    error = aclrtMalloc(&dev_input2, input_size, ACL_MEM_MALLOC_NORMAL_ONLY);
    assert(error == RT_ERROR_NONE && "aclrtMalloc 2 failed");

    error = aclrtMalloc(&dev_output, input_size, ACL_MEM_MALLOC_NORMAL_ONLY);
    assert(error == RT_ERROR_NONE && "aclrtMalloc 3 failed");

    error = aclrtMemcpy(dev_input1, input_size, host_input1.data(), input_size, ACL_MEMCPY_HOST_TO_DEVICE);
    assert(error == RT_ERROR_NONE && "aclrtMemcpy 1 failed");

    error = aclrtMemcpy(dev_input2, input_size, host_input2.data(), input_size, ACL_MEMCPY_HOST_TO_DEVICE);
    assert(error == RT_ERROR_NONE && "aclrtMemcpy 2 failed");

    // Load kernel binary (.o file compiled with ccec)
    void *binHandle;
    rtDevBinary_t binary;
    std::vector<char> aicoreBinStr = readFile<std::vector<char>>("./vector_add_kernel.o");
    printf("aicorebinstr len = %ld\n", aicoreBinStr.size());
    char *aicoreBinData = (char *)aicoreBinStr.data();

    binary.magic = RT_DEV_BINARY_MAGIC_ELF;
    binary.version = 0;
    binary.data = aicoreBinData;
    binary.length = aicoreBinStr.size();
    error = rtDevBinaryRegister(&binary, &binHandle);
    assert(error == RT_ERROR_NONE && "rtDevBinaryRegister failed");
    printf("=====rtDevBinaryRegister done\n");

    uint32_t func_stub = 0;
    std::string func_name = "add_kernel";
    error = rtFunctionRegister(binHandle, &func_stub, func_name.c_str(), func_name.c_str(), 0);
    assert(error == RT_ERROR_NONE && "rtFunctionRegister failed");
    printf("=====rtFunctionRegister done\n");

    // Create stream
    rtStream_t stream;
    error = rtStreamCreate(&stream, 0);
    assert(error == RT_ERROR_NONE && "rtStreamCreate failed");
    printf("=====Stream creation done\n");

    // Flatten kernel arguments into a struct (required by rtKernelLaunch)
    void *args[] = {
        dev_input1, // pointer to device pointer
        dev_input2,
        dev_output,
        num_elements_arg,
        block_size_arg};

    // Launch the kernel: blockDim = rows (one task per row)
    int block_dim = (num_elements + block_size - 1) / block_size;
    std::cout << "Block dim: " << block_dim << std::endl;
    auto start = std::chrono::high_resolution_clock::now();
    error = rtKernelLaunch(
        &func_stub,
        (uint32_t)block_dim,
        args, sizeof(args),
        NULL, // no shared memory descriptor
        stream);
    assert(error == RT_ERROR_NONE && "rtKernelLaunch failed");
    // printf("===== Kernel asynchronously launched!\n");

    // Synchronize and copy results back
    error = rtStreamSynchronize(stream);
    assert(error == RT_ERROR_NONE && "rtStreamSynchronize 1 failed");
    // printf("=====Synchronized!\n");
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> duration = end - start;
    std::cout << "Elapsed time: " << duration.count() << " seconds" << std::endl;

    error = aclrtMemcpy(host_output.data(), input_size, dev_output, input_size, ACL_MEMCPY_DEVICE_TO_HOST);
    assert(error == RT_ERROR_NONE && "aclrtMemcpy 3 failed");

    // Cleanup
    error = aclrtFree(dev_input1);
    assert(error == RT_ERROR_NONE && "aclrtFree 1 failed");

    error = aclrtFree(dev_input2);
    assert(error == RT_ERROR_NONE && "aclrtFree 2 failed");

    error = aclrtFree(dev_output);
    assert(error == RT_ERROR_NONE && "aclrtFree 3 failed");

    aclrtDestroyStream(stream);

    error = rtDeviceReset(0);
    assert(error == RT_ERROR_NONE && "rtDeviceReset 1 failed");

    aclFinalize();
}

int main()
{
    auto [x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE] = readIOFiles(true);

    // Run kernel on Ascend device
    run_add_kernel(x_ptr, y_ptr, output_ptr, BLOCK_SIZE, n_elements);

    auto [x_ptr_copy, y_ptr_copy, output_ptr_copy, n_elements_copy, BLOCK_SIZE_copy] = readIOFiles(false);

    // Verify results
    if (verify(output_ptr, output_ptr_copy))
    {
        fprintf(stderr, "❌ Output mismatch.\n");

        return 1;
    }
    
    fprintf(stdout, "✅ CCE add kernel output matches Triton kernel output.\n");
    
    return 0;
}
