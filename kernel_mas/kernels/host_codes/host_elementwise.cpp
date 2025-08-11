 /*
 * Fixed CCE kernel for element-wise multiplication
 * Based on examples and proper CCE kernel patterns
 */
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

#define DAV_LIB_PATH "./correctness_check_kernel.o"
#define KERNEL_NAME "dot"

#define VL 64

// default small sizes for reference check
#define DEFAULT_M 64
#define DEFAULT_N 64
#define BLOCK_M 16
#define BLOCK_N 16

#define BATCH 1
#define EPSILON 1e-4f
using namespace std; 

#define CHECK(cmd)                                                \
    do {                                                          \
        rtError_t _err = (cmd);                                   \
        if (_err != RT_ERROR_NONE) {                              \
            fprintf(stderr, "%s failed at %s:%d, error: %#x\n",   \
                    #cmd, __FILE__, __LINE__, _err);              \
            abort();                                              \
        } else {                                                  \
            printf("%s success\n", #cmd);                         \
        }                                                         \
    } while (0)

template <typename T>
std::vector<T> readFile(const string &fileName)
{
    ifstream ifs(fileName.c_str(), ios::in | ios::binary | ios::ate);

    ifstream::pos_type fileSize = ifs.tellg();
    ifs.seekg(0, ios::beg);

    std::vector<T> bytes(fileSize / sizeof(T));
    ifs.read(reinterpret_cast<char*>(bytes.data()), fileSize);

    return bytes;
}

// Verify L2-norm difference within EPSILON tolerance
int verify(vector<float> output, vector<float> expected) {
    if (output.size() != expected.size()) {
        printf("❌ Size mismatch: output=%zu, expected=%zu\n", output.size(), expected.size());
        return 0;
    }

    for (size_t i = 0; i < expected.size(); i++) {
        if (std::isnan(output[i]) || std::isnan(expected[i])) {
            printf("❌ NaN detected at index %zu: output=%.6f, expected=%.6f\n", i, output[i], expected[i]);
            return 0;
        }

        float diff = fabsf(output[i] - expected[i]);
        printf("Diff is: %.6f\n", diff);
        if (diff > EPSILON) {
            printf("❌ Mismatch at index %zu: output=%.6f, expected=%.6f\n", i, output[i], expected[i]);
            return 0;
        }
    }
    return 1;
}

int run_dot_kernel(const std::vector<float>& A, const std::vector<float>& B,
    std::vector<float>& C, uint32_t M, uint32_t N) {

    // === Load and register binary ===
    CHECK(rtSetDevice(0));
    CHECK(rtDeviceReset(0));
    CHECK(rtSetDevice(0));

    printf("Using shapes: M=%u, N=%u\n", M, N);

    void* dA;
    void* dB;
    void* dC;
    size_t A_bytes = A.size() * sizeof(float);
    size_t B_bytes = B.size() * sizeof(float);
    size_t C_bytes = C.size() * sizeof(float);

    CHECK(aclrtMalloc(&dA, A_bytes, ACL_MEM_MALLOC_NORMAL_ONLY));
    CHECK(aclrtMalloc(&dB, B_bytes, ACL_MEM_MALLOC_NORMAL_ONLY));
    CHECK(aclrtMalloc(&dC, C_bytes, ACL_MEM_MALLOC_NORMAL_ONLY));

    // === Copy input to device ===
    CHECK(aclrtMemcpy(dA, A_bytes, A.data(), A_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(dB, B_bytes, B.data(), B_bytes, ACL_MEMCPY_HOST_TO_DEVICE));

    rtDevBinary_t binary;
    std::vector<char> aicoreBinStr = readFile<char>(DAV_LIB_PATH);
    printf("aicorebinstr len = %ld\n", aicoreBinStr.size());
    char* aicoreBinData = (char*)aicoreBinStr.data();
    binary.magic = RT_DEV_BINARY_MAGIC_ELF;
    binary.version = 0;
    binary.data = aicoreBinData;
    binary.length = aicoreBinStr.size();

    void* binHandle = nullptr;
    CHECK(rtDevBinaryRegister(&binary, &binHandle));

    std::shared_ptr<int> funcHandle = std::make_shared<int>();
    CHECK(rtFunctionRegister(binHandle, (void*)(funcHandle.get()), KERNEL_NAME, KERNEL_NAME, 0));

    // === Create stream ===
    rtStream_t stream = nullptr;
    CHECK(rtStreamCreate(&stream, 0));

    // pack args
    void* args[] = {
        dA, dB, dC,
        (void*)(uint64_t)N,
        (void*)(uint64_t)M,
    };

    // Launch kernel
    uint32_t grid_dim = (M + BLOCK_M - 1) / BLOCK_M * (N + BLOCK_N - 1) / BLOCK_N;
    if (grid_dim == 0) grid_dim = 1;

    // Warmup & timed launch
    auto t0 = std::chrono::high_resolution_clock::now();
    CHECK(rtKernelLaunch((void*)funcHandle.get(), grid_dim, args, sizeof(args), nullptr, stream));
    CHECK(rtStreamSynchronize(stream));
    auto t1 = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed = t1 - t0;
    printf("Elapsed time: %.6f s\n", elapsed.count());

    // === Copy result back ===
    CHECK(aclrtMemcpy(C.data(), C_bytes, dC, C_bytes, ACL_MEMCPY_DEVICE_TO_HOST));

    // === Free resources ===
    CHECK(aclrtFree(dA));
    CHECK(aclrtFree(dB));
    CHECK(aclrtFree(dC));
    CHECK(aclrtDestroyStream(stream));
    CHECK(rtDeviceReset(0));

    aclFinalize();

    return 0;
}

// Reference input and outputs
std::tuple<std::vector<float>, std::vector<float>, std::vector<float>> cpu_reference()
{
    uint32_t M = DEFAULT_M;
    uint32_t N = DEFAULT_N;
    std::vector<float> A(M * N);
    std::vector<float> B(M * N);
    std::vector<float> expected(M * N);

    // Initialize matrices A and B with some values
    for (uint32_t i = 0; i < M * N; i++) {
        A[i] = i + 1;
        B[i] = i + 1;
        expected[i] = 0.0;
    }

    // Perform element-wise multiplication on CPU
    for (uint32_t i = 0; i < M * N; i++) {
        expected[i] = A[i] * B[i];
    }

    return std::make_tuple(A, B, expected);
}

int main(int argc, char** argv) {

    uint32_t M = DEFAULT_M;
    uint32_t N = DEFAULT_N;

    auto [a, b, expected] = cpu_reference();
    std::vector<float> output(expected.size());
    uint64_t num_elements = expected.size(); 
    
    // Run kernel on Ascend device
    run_dot_kernel(a, b, output, M, N);

    // Verify results
    if (verify(output, expected)) {
        printf("✅ CCE kernel output matches reference output.\n");
    } else {
        printf("❌ Output mismatch.\n");
    }

    return 0;
}
