#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <fstream>
#include <iostream>
#include <memory>
#include <unordered_map>
#include <vector>
#include <cassert>
#include <chrono>

#include "runtime/rt.h"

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

void run_softmax_kernel(vector<float> &host_input1, vector<float> &host_output, uint64_t M, uint64_t N)
{
    // === Load and register binary ===
    CHECK(rtSetDevice(0));
    CHECK(rtDeviceReset(0));
    CHECK(rtSetDevice(0));

    auto binary_data = readFile<char>("./02-fused-softmax.o");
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
    size_t total_elems = M * N;
    float *x_host = host_input1.data();
    float *y_host = host_output.data();

    // === Allocate device memory ===
    void *x_dev = nullptr, *y_dev = nullptr;
    CHECK(rtMalloc(&x_dev, total_elems * sizeof(float), RT_MEMORY_HBM | RT_MEMORY_POLICY_NONE, 0));
    CHECK(rtMalloc(&y_dev, total_elems * sizeof(float), RT_MEMORY_HBM | RT_MEMORY_POLICY_NONE, 0));

    // === Copy input to device ===
    CHECK(rtMemcpy(x_dev, total_elems * sizeof(float), x_host, total_elems * sizeof(float), RT_MEMCPY_HOST_TO_DEVICE));

    // === Kernel launch ===
    uint64_t m_arg = M;
    uint64_t n_arg = N;
    void *args[] = {y_dev, x_dev, (void *)m_arg, (void *)n_arg};

    CHECK(rtKernelLaunch((void *)funcHandle.get(), M, args, sizeof(args), nullptr, stream));
    CHECK(rtStreamSynchronize(stream));

    // === Copy result back ===
    CHECK(rtMemcpy(y_host, total_elems * sizeof(float), y_dev, total_elems * sizeof(float), RT_MEMCPY_DEVICE_TO_HOST));

    // === Free resources ===
    CHECK(rtFree(x_dev));
    CHECK(rtFree(y_dev));
    CHECK(rtStreamDestroy(stream));
    CHECK(rtDeviceReset(0));
}

// int verify(const vector<float>& y_host, const vector<float>& expected, uint64_t M, uint64_t N) {
//     // === Print result ===
//     bool all_pass = true;
//     bool error_printed = false;
//     printf("\n=== Softmax Output ===\n");
//     for (int i = 0; i < M; ++i) {
//         float row_sum = 0.0f;
//         for (int j = 0; j < N; ++j) {
//             float val = y_host[i * N + j];
//             float target = expected[i * N + j];
//             /*if (!error_printed && fabs(val - target) > 1e-3f) {
//                 printf("[ERROR] Value = %a, Expected = %a, Difference = %a\n", val, target, fabs(val-target));
//                 error_printed = true;
//                 all_pass = false;
//             }*/
//             row_sum += val;
//         }
//         if (!error_printed && (fabs(row_sum - 1.0f) > 1e-3f)) {
//             printf("[ERROR] Row %d softmax sum != 1.0f (diff = %a)\n", i, fabs(row_sum - 1.0f));
//             all_pass = false;
//             error_printed = true;
//         }
//     }
//     if (all_pass) {
//         cout << "✅ All scores match expected results within tolerance.\n" << endl;
//         return 1;
//     }
//     else
//         cout << "❌ Some scores mismatch.\n" << endl;
//     return 0;
// }

int main()
{
    uint64_t M = 512;
    uint64_t N = 64;
    cout << "----==== Starting fused_softmax ====----\n";

    vector<float> input1 = readFile<float>("./input_data/input1.data");
    vector<float> expected = readFile<float>("./golden_data/expected.data");
    vector<float> output(M * N);

    cout << "Output size: " << expected.size() << endl;

    // Run kernel on Ascend device
    run_softmax_kernel(input1, output, M, N);

    // Verify results
    if (verify(output, expected))
    {
        fprintf(stderr, "❌ Output mismatch.\n");

        return 1;
    }
    
    fprintf(stdout, "✅ CCE add kernel output matches Triton kernel output.\n");

    return 0;
}
