#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <acl/acl.h>
#include "runtime/rt.h"
#include <fstream>
#include <vector>
#include <assert.h>
#include <iostream>
#include <chrono>

#define EPSILON 1e-2f
using namespace std;

template <typename T>
vector<T> readFile(const string &fileName)
{
    ifstream ifs(fileName.c_str(), ios::in | ios::binary | ios::ate);

    ifstream::pos_type fileSize = ifs.tellg();
    ifs.seekg(0, ios::beg);

    vector<T> bytes(fileSize / sizeof(T));
    ifs.read(reinterpret_cast<char *>(bytes.data()), fileSize);

    return bytes;
}

// Verify L2-norm difference within EPSILON tolerance
int verify(vector<float> output, vector<float> expected)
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

void run_add_kernel(const vector<float> &host_input1, const vector<float> &host_input2, vector<float> &host_output, uint64_t block_size, uint64_t num_elements)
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
    vector<char> aicoreBinStr = readFile<char>("./01-vector-add-kernel.o");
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
    string func_name = "add_kernel";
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
    cout << "Block dim: " << block_dim << endl;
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
    chrono::duration<double> duration = end - start;
    cout << "Elapsed time: " << duration.count() << " seconds" << std::endl;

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
    vector<float> input1 = readFile<float>("./input_data/input1.data");
    vector<float> input2 = readFile<float>("./input_data/input2.data");
    vector<float> expected = readFile<float>("./golden_data/expected.data");
    vector<float> output(expected.size());
    uint64_t num_elements = expected.size(); // For large arrays, has to be multiple of 64 to avoid aclrtFree errors.
    uint64_t block_size = 2048;              // has to be multiple of 64 to be correct. has to be multiple of 8 to avoid synchronization errors.
    cout << "Output size: " << expected.size() << endl;

    // Run kernel on Ascend device
    run_add_kernel(input1, input2, output, block_size, num_elements);

    // Verify results
    if (verify(output, expected))
    {
        fprintf(stderr, "❌ Output mismatch.\n");

        return 1;
    }
    
    fprintf(stdout, "✅ CCE add kernel output matches Triton kernel output.\n");
    
    return 0;
}
