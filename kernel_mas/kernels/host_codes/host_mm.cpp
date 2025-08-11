 /*
 * Fixed CCE kernel for matrix multiplication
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

#define DAV_LIB_PATH "./partition_2.o"
#define KERNEL_NAME "partition_2_kernel"

#define VL 64

// default small sizes for reference check
#define DEFAULT_M 16
#define DEFAULT_N 16
#define DEFAULT_HEADDIM 16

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

int run_partition_2_kernel(const std::vector<float>& qk, const std::vector<float>& q_ub, const std::vector<float>& k_ub,
    std::vector<float>& output, uint32_t block_m, uint32_t block_n, uint32_t block_headdim) {

    // === Load and register binary ===
    CHECK(rtSetDevice(0));
    CHECK(rtDeviceReset(0));
    CHECK(rtSetDevice(0));

    printf("Using shapes: block_m=%u, block_n=%u, block_headdim=%u\n", block_m, block_n, block_headdim);

    void* dqk;
    void* dq_ub;
    void* dk_ub;
    void* doutput;
    size_t qk_bytes = qk.size() * sizeof(float);
    size_t q_ub_bytes = q_ub.size() * sizeof(float);
    size_t k_ub_bytes = k_ub.size() * sizeof(float);
    size_t output_bytes = output.size() * sizeof(float);

    CHECK(aclrtMalloc(&dqk, qk_bytes, ACL_MEM_MALLOC_NORMAL_ONLY));
    CHECK(aclrtMalloc(&dq_ub, q_ub_bytes, ACL_MEM_MALLOC_NORMAL_ONLY));
    CHECK(aclrtMalloc(&dk_ub, k_ub_bytes, ACL_MEM_MALLOC_NORMAL_ONLY));
    CHECK(aclrtMalloc(&doutput, output_bytes, ACL_MEM_MALLOC_NORMAL_ONLY));

    // === Copy input to device ===
    CHECK(aclrtMemcpy(dqk, qk_bytes, qk.data(), qk_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(dq_ub, q_ub_bytes, q_ub.data(), q_ub_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(dk_ub, k_ub_bytes, k_ub.data(), k_ub_bytes, ACL_MEMCPY_HOST_TO_DEVICE));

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
        dqk, dq_ub, dk_ub,
        (void*)(uint64_t)block_m,
        (void*)(uint64_t)block_n,
        (void*)(uint64_t)block_headdim,
    };

    // Launch kernel
    uint32_t grid_dim = 1; // Single block for simplicity

    // Warmup & timed launch
    auto t0 = std::chrono::high_resolution_clock::now();
    CHECK(rtKernelLaunch((void*)funcHandle.get(), grid_dim, args, sizeof(args), nullptr, stream));
    CHECK(rtStreamSynchronize(stream));
    auto t1 = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed = t1 - t0;
    printf("Elapsed time: %.6f s\n", elapsed.count());

    // === Copy result back ===
    CHECK(aclrtMemcpy(output.data(), output_bytes, doutput, output_bytes, ACL_MEMCPY_DEVICE_TO_HOST));

    // === Free resources ===
    CHECK(aclrtFree(dqk));
    CHECK(aclrtFree(dq_ub));
    CHECK(aclrtFree(dk_ub));
    CHECK(aclrtFree(doutput));
    CHECK(aclrtDestroyStream(stream));
    CHECK(rtDeviceReset(0));

    aclFinalize();

    return 0;
}

// Reference input and outputs
std::tuple<std::vector<float>, std::vector<float>, std::vector<float>, std::vector<float>> cpu_reference()
{
    uint32_t block_m = DEFAULT_M;
    uint32_t block_n = DEFAULT_N;
    uint32_t block_headdim = DEFAULT_HEADDIM;
    
    std::vector<float> qk(block_m * block_n);
    std::vector<float> q_ub(block_m * block_headdim);
    std::vector<float> k_ub(block_n * block_headdim);
    std::vector<float> expected(block_m * block_n);

    // Initialize matrices A and B with some values
    for (uint32_t i = 0; i < block_m * block_headdim; i++) {
        q_ub[i] = (float)(i + 1);
    }
    for (uint32_t i = 0; i < block_n * block_headdim; i++) {
        k_ub[i] = (float)(i + 1);
    }
    for (uint32_t i = 0; i < block_m * block_n; i++) {
        expected[i] = 0.0;
    }

    // Perform matrix multiplication on CPU
    for (uint32_t i = 0; i < block_m; i++) {
        for (uint32_t j = 0; j < block_n; j++) {
            float sum = 0.0f;
            for (uint32_t k = 0; k < block_headdim; k++) {
                sum += q_ub[i * block_headdim + k] * k_ub[j * block_headdim + k];
            }
            expected[i * block_n + j] = sum;
        }
    }

    return std::make_tuple(qk, q_ub, k_ub, expected);
}

int main(int argc, char** argv) {

    uint32_t block_m = DEFAULT_M;
    uint32_t block_n = DEFAULT_N;
    uint32_t block_headdim = DEFAULT_HEADDIM;

    auto [qk, q_ub, k_ub, expected] = cpu_reference();
    std::vector<float> output(expected.size());
    uint64_t num_elements = expected.size(); 
    
    // Run kernel on Ascend device
    run_partition_2_kernel(qk, q_ub, k_ub, output, block_m, block_n, block_headdim);

    // Verify results
    if (verify(output, expected)) {
        printf("✅ CCE kernel output matches reference output.\n");
    } else {
        printf("❌ Output mismatch.\n");
    }

    return 0;
}
