// flash_attn_host2.cpp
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

#define DAV_LIB_PATH "./flash_attention_kernel.o"
#define KERNEL_NAME "flash_attention_fwd_kernel"

#define VL 64

// default small sizes for reference check
#define DEFAULT_M 16
#define DEFAULT_N 16
#define DEFAULT_D 16
#define BATCH 1
#define NHEADS 1
#define EPSILON 1e-1f
using namespace std; 

#define CHECK(cmd)                                                \
    do {                                                          \
        rtError_t _err = (cmd);                                   \
        if (_err != RT_ERROR_NONE) {                              \
            fprintf(stderr, "%s failed at %s:%d, error: %#x\n",   \
                    #cmd, __FILE__, __LINE__, _err);              \
            abort();                                              \
        } else {                                                  \
            fprintf(stdout, "%s success\n", #cmd);                         \
        }                                                         \
    } while (0)

template <typename T>
vector<T> readFile(const string &fileName)
{
  ifstream ifs(fileName.c_str(), ios::in | ios::binary | ios::ate);

  ifstream::pos_type fileSize = ifs.tellg();
  ifs.seekg(0, ios::beg);

  vector<T> bytes(fileSize / sizeof(T));
  ifs.read(reinterpret_cast<char*>(bytes.data()), fileSize);

  return bytes;
}

// Verify L2-norm difference within EPSILON tolerance
int verify(vector<float> output, vector<float> expected) {
    if (output.size() != expected.size()) {
        fprintf(stderr, "❌ Size mismatch: output=%zu, expected=%zu\n", output.size(), expected.size());
        return 1;
    }

    for (size_t i = 0; i < expected.size(); i++) {
        if (std::isnan(output[i]) || std::isnan(expected[i])) {
            fprintf(stderr, "❌ NaN detected at index %zu: output=%.6f, expected=%.6f\n", i, output[i], expected[i]);
            return 1;
        }

        float diff = fabsf(output[i] - expected[i]);
        if (diff > EPSILON) {
            fprintf(stderr, "❌ Mismatch at index %zu: output=%.6f, expected=%.6f\n", i, output[i], expected[i]);
            return 1;
        }
    }
    return 0;
}

int run_flash_attention_kernel(const vector<float>& Q, const vector<float>& K, const vector<float>& V,
    vector<float>& O, uint32_t B, uint32_t H, uint32_t M, uint32_t N, uint32_t D) {

    // === Load and register binary ===
    CHECK(rtSetDevice(0));
    CHECK(rtDeviceReset(0));
    CHECK(rtSetDevice(0));

    const uint32_t BLOCK_M = M;
    const uint32_t BLOCK_N = N;
    const uint32_t BLOCK_HEADDIM = D;
    const float softmax_scale_f = 1.0f / sqrtf((float)D);
    const float* softmax_scale = &softmax_scale_f;
    uint32_t seqlen_q = M;
    uint32_t seqlen_k = N;
    uint32_t seqlen_q_rounded = ((seqlen_q + BLOCK_M - 1) / BLOCK_M) * BLOCK_M;

    fprintf(stdout, "Using shapes: B=%u, H=%u, M=%u, N=%u, D=%u, roundedM=%u\n", B, H, M, N, D, seqlen_q_rounded);

    uint64_t stride_qb = (uint64_t)H * (uint64_t)seqlen_q * (uint64_t)D;
    uint64_t stride_qh = (uint64_t)seqlen_q * (uint64_t)D;
    uint64_t stride_qm = (uint64_t)D;

    uint64_t stride_kb = (uint64_t)H * (uint64_t)seqlen_k * (uint64_t)D;
    uint64_t stride_kh = (uint64_t)seqlen_k * (uint64_t)D;
    uint64_t stride_kn = (uint64_t)D;

    uint64_t stride_vb = (uint64_t)H * (uint64_t)seqlen_k * (uint64_t)D;
    uint64_t stride_vh = (uint64_t)seqlen_k * (uint64_t)D;
    uint64_t stride_vn = (uint64_t)D;

    uint64_t stride_lb = (uint64_t)H * (uint64_t)seqlen_q_rounded;
    uint64_t stride_lh = (uint64_t)seqlen_q_rounded;
    uint64_t stride_lm = 1;

    uint64_t stride_ob = (uint64_t)H * (uint64_t)seqlen_q_rounded * (uint64_t)D;
    uint64_t stride_oh = (uint64_t)seqlen_q_rounded * (uint64_t)D;
    uint64_t stride_om = (uint64_t)D;

    void* dQ;
    void* dK;
    void* dV;
    void* dOut;
    size_t q_bytes = Q.size() * sizeof(float);
    size_t k_bytes = K.size() * sizeof(float);
    size_t v_bytes = V.size() * sizeof(float);
    size_t out_bytes = O.size() * sizeof(float);

    CHECK(aclrtMalloc(&dQ, q_bytes, ACL_MEM_MALLOC_NORMAL_ONLY));
    CHECK(aclrtMalloc(&dK, k_bytes, ACL_MEM_MALLOC_NORMAL_ONLY));
    CHECK(aclrtMalloc(&dV, v_bytes, ACL_MEM_MALLOC_NORMAL_ONLY));
    CHECK(aclrtMalloc(&dOut, out_bytes, ACL_MEM_MALLOC_NORMAL_ONLY));

    // === Copy input to device ===
    CHECK(aclrtMemcpy(dQ, q_bytes, Q.data(), q_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(dK, k_bytes, K.data(), k_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(dV, v_bytes, V.data(), v_bytes, ACL_MEMCPY_HOST_TO_DEVICE));

    rtDevBinary_t binary;
    vector<char> aicoreBinStr = readFile<char>(DAV_LIB_PATH);
    fprintf(stdout, "aicorebinstr len = %ld\n", aicoreBinStr.size());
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
        dQ, dK, dV, dOut,
        (void*)stride_qb, (void*)stride_qh, (void*)stride_qm,
        (void*)stride_kb, (void*)stride_kh, (void*)stride_kn,
        (void*)stride_vb, (void*)stride_vh, (void*)stride_vn,
        (void*)stride_ob, (void*)stride_oh, (void*)stride_om,
        (void*)(uint64_t)H,
        (void*)(uint64_t)seqlen_k,
        (void*)(uint64_t)softmax_scale,
        (void*)(uint64_t)BLOCK_HEADDIM, (void*)(uint64_t)BLOCK_M, (void*)(uint64_t)BLOCK_N
    };

    // Launch kernel: choose gridDim = seqlen_q_rounded / BLOCK_M (blocks), here often 1
    uint32_t grid_dim = (seqlen_q_rounded + BLOCK_M - 1) / BLOCK_M * B * H;
    if (grid_dim == 0) grid_dim = 1;

    // Warmup & timed launch
    auto t0 = std::chrono::high_resolution_clock::now();
    CHECK(rtKernelLaunch((void*)funcHandle.get(), grid_dim, args, sizeof(args), nullptr, stream));
    CHECK(rtStreamSynchronize(stream));
    auto t1 = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed = t1 - t0;
    fprintf(stdout, "Elapsed time: %.6f s\n", elapsed.count());

    // === Copy result back ===
    CHECK(aclrtMemcpy(O.data(), out_bytes, dOut, out_bytes, ACL_MEMCPY_DEVICE_TO_HOST));

    // === Free resources ===
    CHECK(aclrtFree(dQ));
    CHECK(aclrtFree(dK));
    CHECK(aclrtFree(dV));
    CHECK(aclrtFree(dOut));
    CHECK(aclrtDestroyStream(stream));
    CHECK(rtDeviceReset(0));

    aclFinalize();

    return 0;
}

int main(int argc, char** argv) {

    uint32_t B = BATCH;
    uint32_t H = NHEADS;
    uint32_t M = DEFAULT_M;
    uint32_t N = DEFAULT_N;
    uint32_t D = DEFAULT_D;
    bool add_residual = true;

    if (argc >= 4) {
        M = (uint32_t)atoi(argv[1]);
        N = (uint32_t)atoi(argv[2]);
        D = (uint32_t)atoi(argv[3]);
    }
    if (argc >= 5) {
        add_residual = (atoi(argv[4]) != 0);
    }

    vector<float> q = readFile<float>("./input_data/q.data");
    vector<float> k = readFile<float>("./input_data/k.data");
    vector<float> v = readFile<float>("./input_data/v.data");  
    vector<float> expected = readFile<float>("./golden_data/expected.data");
    vector<float> output(expected.size());
    uint64_t num_elements = expected.size(); 
    
    // Run kernel on Ascend device
    run_flash_attention_kernel(q, k, v, output, B, H, M, N, D);

    // Verify results
    if (verify(output, expected)) {
        fprintf(stderr, "❌ Output mismatch.\n");
        return 1;
    } 

    fprintf(stdout, "✅ CCE flash attention kernel output matches Triton kernel output.\n");

    //     // hOut_ref has size B*H*M*D ; kernel wrote B*H*seqlen_q_rounded*D
    // // compare only first (B*H*M*D) entries
    // size_t compare_elems = (size_t)B*H*M*D;
    // double max_abs = 0.0, max_rel = 0.0;
    // for (size_t i=0;i<compare_elems;++i) {
    //     double a = (double)hOut[i];
    //     double b = (double)hOut_ref[i];
    //     double abs_e = fabs(a - b);
    //     double rel_e = abs_e / (fabs(b) + 1e-9);
    //     if (abs_e > max_abs) max_abs = abs_e;
    //     if (rel_e > max_rel) max_rel = rel_e;
    // }
    // printf("Max abs error (Out) vs CPU ref: %.6e\n", max_abs);
    // printf("Max rel error (Out) vs CPU ref: %.6e\n", max_rel);
    // printf("Max abs error (LSE) vs CPU ref: %.6e\n", max_abs_lse);

    return 0;
}

