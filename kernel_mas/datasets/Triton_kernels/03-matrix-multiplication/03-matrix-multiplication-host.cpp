#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <acl/acl.h>
#include "runtime/rt.h"
#include <fstream>
#include <vector>
#include <assert.h>
#include <iostream>

#define EPSILON 1e-3f
using namespace std; 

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
    for (size_t i = 0; i < expected.size(); i++) {
        float diff = fabsf(output[i] - expected[i]);
        if (diff > EPSILON) {
            printf("❌ Mismatch at index %zu: output=%.6f, expected=%.6f\n", i, output[i], expected[i]);
            return 0;
        }
    }
    return 1;
}

void run_mm_kernel(vector<float> &host_input1, vector<float> &host_input2, vector<float> &host_output,
                uint16_t M, uint16_t N, uint16_t K,
                uint16_t stride_am, uint16_t stride_ak,
                uint16_t stride_bk, uint16_t stride_bn,
                uint16_t stride_cm, uint16_t stride_cn,
                uint16_t BLOCK_SIZE_M,
                uint16_t BLOCK_SIZE_N,
                uint16_t BLOCK_SIZE_K,
                uint16_t GROUP_SIZE_M) {
    rtError_t error;

    error = aclInit(NULL);
    assert(error == RT_ERROR_NONE && "aclInit 1 failed");

    error = aclrtSetDevice(0);
    assert(error == RT_ERROR_NONE && "aclrtSetDevice 1 failed");

    void* dev_input1;
    void* dev_input2;
    void* dev_output;
    void* M_args = (void*) M;
    void* N_args = (void*) N;
    void* K_args = (void*) K;
    void* stride_am_args = (void*) stride_am;
    void* stride_ak_args = (void*) stride_ak;
    void* stride_bk_args = (void*) stride_bk;
    void* stride_bn_args = (void*) stride_bn;
    void* stride_cm_args = (void*) stride_cm;
    void* stride_cn_args = (void*) stride_cn;
    void* BLOCK_SIZE_M_args = (void*) BLOCK_SIZE_M;
    void* BLOCK_SIZE_N_args = (void*) BLOCK_SIZE_N;
    void* BLOCK_SIZE_K_args = (void*) BLOCK_SIZE_K;
    void* GROUP_SIZE_M_args = (void*) GROUP_SIZE_M;
    size_t input_size1 = host_input1.size() * sizeof(float);
    size_t input_size2 = host_input2.size() * sizeof(float);
    size_t output_size = host_output.size() * sizeof(float);

    // Allocate device memory
    error = aclrtMalloc(&dev_input1, input_size1, ACL_MEM_MALLOC_NORMAL_ONLY);
    assert(error == RT_ERROR_NONE && "aclrtMalloc 1 failed");

    error = aclrtMalloc(&dev_input2, input_size2, ACL_MEM_MALLOC_NORMAL_ONLY);
    assert(error == RT_ERROR_NONE && "aclrtMalloc 2 failed");

    error = aclrtMalloc(&dev_output, output_size, ACL_MEM_MALLOC_NORMAL_ONLY);
    assert(error == RT_ERROR_NONE && "aclrtMalloc 3 failed");

    error = aclrtMemcpy(dev_input1, input_size1, host_input1.data(), input_size1, ACL_MEMCPY_HOST_TO_DEVICE);
    assert(error == RT_ERROR_NONE && "aclrtMemcpy 1 failed");

    error = aclrtMemcpy(dev_input2, input_size2, host_input2.data(), input_size2, ACL_MEMCPY_HOST_TO_DEVICE);
    assert(error == RT_ERROR_NONE && "aclrtMemcpy 2 failed");

    // Load kernel binary (.o file compiled with ccec)
    void * binHandle;
    rtDevBinary_t binary;
    vector<char> aicoreBinStr = readFile<char>("./03-matrix-multiplication-kernel.o");
    printf("aicorebinstr len = %ld\n", aicoreBinStr.size());
    char* aicoreBinData = (char*)aicoreBinStr.data();
    
    binary.magic = RT_DEV_BINARY_MAGIC_ELF;
    binary.version = 0;
    binary.data = aicoreBinData;
    binary.length = aicoreBinStr.size();
    error = rtDevBinaryRegister(&binary, &binHandle);
    assert(error == RT_ERROR_NONE && "rtDevBinaryRegister failed");
    printf("=====rtDevBinaryRegister done\n");

    uint32_t func_stub = 0;
    string func_name = "matmul_kernel";
    error = rtFunctionRegister(binHandle, &func_stub, func_name.c_str(), func_name.c_str(), 0);
    assert(error == RT_ERROR_NONE && "rtFunctionRegister failed");
    printf("=====rtFunctionRegister done\n");

    // Create stream
    aclrtStream stream;
    error = aclrtCreateStream(&stream);
    assert(error == RT_ERROR_NONE && "aclrtCreateStream failed");
    printf("=====Stream creation done\n");

    // Flatten kernel arguments into a struct (required by rtKernelLaunch)
    void* args[] = {
        dev_input1,  // pointer to device pointer
        dev_input2,
        dev_output,
        M_args,
        N_args,
        K_args,
        stride_am_args,
        stride_ak_args,
        stride_bk_args,
        stride_bn_args,
        stride_cm_args,
        stride_cn_args,
    };

    // Launch the kernel: blockDim = rows (one task per row)
    int num_tiles_m = (M + BLOCK_SIZE_M - 1) / BLOCK_SIZE_M;
    int num_tiles_n = (N + BLOCK_SIZE_N - 1) / BLOCK_SIZE_N;
    int block_dim = ((num_tiles_m + GROUP_SIZE_M - 1) / GROUP_SIZE_M) * GROUP_SIZE_M * num_tiles_n;
    cout << "Block dim: " << block_dim << endl;
    error = rtKernelLaunch(
        &func_stub,
        block_dim,
        args, sizeof(args),
        NULL,   // no shared memory descriptor
        stream
    );
    assert(error == RT_ERROR_NONE && "rtKernelLaunch failed");
    printf("===== Kernel asynchronously launched!\n");

    // Synchronize and copy results back
    error = aclrtSynchronizeStream(stream);
    assert(error == RT_ERROR_NONE && "rtStreamSynchronize 1 failed");
    printf("=====Synchronized!\n");

    error = aclrtMemcpy(host_output.data(), output_size, dev_output, output_size, ACL_MEMCPY_DEVICE_TO_HOST);
    cout << host_output[0] << endl;
    assert(error == RT_ERROR_NONE && "aclrtMemcpy3 failed");

    // Cleanup
    error = aclrtFree(dev_input1);
    assert(error == RT_ERROR_NONE && "aclrtFree 1 failed");

    error = aclrtFree(dev_input2);
    assert(error == RT_ERROR_NONE && "aclrtFree 2 failed");

    error = aclrtFree(dev_output);
    assert(error == RT_ERROR_NONE && "aclrtFree 3 failed");

    aclrtDestroyStream(stream);

    error = aclrtResetDevice(0);
    assert(error == RT_ERROR_NONE && "aclrtResetDevice 1 failed");

    aclFinalize();

}

int main() {
    vector<float> input1 = readFile<float>("./input_data/input1.data");
    vector<float> input2 = readFile<float>("./input_data/input2.data");
    vector<float> expected = readFile<float>("./golden_data/expected.data");
    vector<float> output(expected.size());
    uint16_t M = 512;
    uint16_t N = 512;
    uint16_t K = 512;
    uint16_t stride_am = 512;
    uint16_t stride_ak = 1;
    uint16_t stride_bk = 512;
    uint16_t stride_bn = 1;
    uint16_t stride_cm = 512;
    uint16_t stride_cn = 1;
    uint16_t BLOCK_SIZE_M = 16;
    uint16_t BLOCK_SIZE_N = 16;
    uint16_t BLOCK_SIZE_K = 16;
    uint16_t GROUP_SIZE_M = 8;

    // Run kernel on Ascend device
    run_mm_kernel(input1, input2, output,
                M, N, K,
                stride_am, stride_ak,
                stride_bk, stride_bn,
                stride_cm, stride_cn,
                BLOCK_SIZE_M,
                BLOCK_SIZE_N,
                BLOCK_SIZE_K,
                GROUP_SIZE_M);

    // Verify results
    if (verify(output, expected)) {
        printf("✅ CCE matrix multiplication kernel output matches Triton kernel output.\n");
    } else {
        printf("❌ Output mismatch.\n");
    }

    return 0;
}
