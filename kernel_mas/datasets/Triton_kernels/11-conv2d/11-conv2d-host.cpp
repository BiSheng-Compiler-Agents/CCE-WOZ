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

void run_conv2d_kernel(const vector<float> &host_input, const vector<float> &host_weights, vector<float> &host_output,
    uint16_t N, uint16_t C, uint16_t H, uint16_t W, uint16_t F, uint16_t KH, uint16_t KW, uint16_t OH, uint16_t OW, 
    uint16_t BLOCK_H, uint16_t BLOCK_W) {
    rtError_t error;
    error = rtSetDevice(0);
    assert(error == RT_ERROR_NONE && "rtSetDevice 0 failed");

    error = rtDeviceReset(0);
    assert(error == RT_ERROR_NONE && "rtDeviceReset 0 failed");

    error = rtSetDevice(0);
    assert(error == RT_ERROR_NONE && "rtSetDevice 1 failed");

    void* dev_input;
    void* dev_weights;
    void* dev_output;
    void* N_args = (void*) N;
    void* C_args = (void*) C;
    void* H_args = (void*) H;
    void* W_args = (void*) W;
    void* F_args = (void*) F;
    void* KW_args = (void*) KW;
    void* KH_args = (void*) KH;
    void* OH_args = (void*) OH;
    void* OW_args = (void*) OW;
    void* BLOCK_H_args = (void*) BLOCK_H;
    void* BLOCK_W_args = (void*) BLOCK_W;
    size_t input_size = host_input.size() * sizeof(float);
    size_t weights_size = host_weights.size() * sizeof(float);
    size_t output_size = host_output.size() * sizeof(float);

    // Allocate device memory
    error = aclrtMalloc(&dev_input, input_size, ACL_MEM_MALLOC_NORMAL_ONLY);
    assert(error == RT_ERROR_NONE && "aclrtMalloc 1 failed");

    error = aclrtMalloc(&dev_weights, weights_size, ACL_MEM_MALLOC_NORMAL_ONLY);
    assert(error == RT_ERROR_NONE && "aclrtMalloc 2 failed");

    error = aclrtMalloc(&dev_output, output_size, ACL_MEM_MALLOC_NORMAL_ONLY);
    assert(error == RT_ERROR_NONE && "aclrtMalloc 3 failed");

    error = aclrtMemcpy(dev_input, input_size, host_input.data(), input_size, ACL_MEMCPY_HOST_TO_DEVICE);
    assert(error == RT_ERROR_NONE && "aclrtMemcpy 1 failed");

    error = aclrtMemcpy(dev_weights, weights_size, host_weights.data(), weights_size, ACL_MEMCPY_HOST_TO_DEVICE);
    assert(error == RT_ERROR_NONE && "aclrtMemcpy 2 failed");

    // Load kernel binary (.o file compiled with ccec)
    void * binHandle;
    rtDevBinary_t binary;
    vector<char> aicoreBinStr = readFile<char>("./11-conv2d-kernel.o");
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
    string func_name = "conv2d_kernel";
    error = rtFunctionRegister(binHandle, &func_stub, func_name.c_str(), func_name.c_str(), 0);
    assert(error == RT_ERROR_NONE && "rtFunctionRegister failed");
    printf("=====rtFunctionRegister done\n");

    // Create stream
    rtStream_t stream;
    error = rtStreamCreate(&stream, 0);
    assert(error == RT_ERROR_NONE && "rtStreamCreate failed");
    printf("=====Stream creation done\n");

    // Flatten kernel arguments into a struct (required by rtKernelLaunch)
    void* args[] = {
        dev_input,  // pointer to device pointer
        dev_weights,
        dev_output,
        N_args,
        C_args,
        H_args,
        W_args,
        F_args,
        KH_args,
        KW_args,
        OH_args,
        OW_args,
        BLOCK_H_args,
        BLOCK_W_args
    };

    // Launch the kernel: blockDim = rows (one task per row)
    int block_dim = N * F * ((OH + BLOCK_H - 1) / BLOCK_H) * ((OW + BLOCK_W - 1) / BLOCK_W);
    cout << "Block dim: " << block_dim << endl;
    error = rtKernelLaunch(
        &func_stub,
        (uint32_t)block_dim,
        args, sizeof(args),
        NULL,   // no shared memory descriptor
        stream
    );
    assert(error == RT_ERROR_NONE && "rtKernelLaunch failed");
    printf("===== Kernel asynchronously launched!\n");

    // Synchronize and copy results back
    error = rtStreamSynchronize(stream);
    assert(error == RT_ERROR_NONE && "rtStreamSynchronize 1 failed");
    printf("=====Synchronized!\n");

    error = aclrtMemcpy(host_output.data(), output_size, dev_output, output_size, ACL_MEMCPY_DEVICE_TO_HOST);
    assert(error == RT_ERROR_NONE && "aclrtMemcpy3 failed");

    // Cleanup
    error = aclrtFree(dev_input);
    assert(error == RT_ERROR_NONE && "aclrtFree 1 failed");

    error = aclrtFree(dev_weights);
    assert(error == RT_ERROR_NONE && "aclrtFree 2 failed");

    error = aclrtFree(dev_output);
    assert(error == RT_ERROR_NONE && "aclrtFree 3 failed");

    aclrtDestroyStream(stream);

    error = rtDeviceReset(0);
    assert(error == RT_ERROR_NONE && "rtDeviceReset 1 failed");

    aclFinalize();

}

int main() {
    uint16_t N = 1;
    uint16_t C = 3;
    uint16_t H = 64;
    uint16_t W = 64;
    uint16_t F = 2;
    uint16_t KH = 3;
    uint16_t KW = 3;
    uint16_t OH = (H - KH + 1);
    uint16_t OW = (W - KW + 1);
    uint16_t BLOCK_H = 32;
    uint16_t BLOCK_W = 32;
    vector<float> input = readFile<float>("./input_data/input.data");
    vector<float> weights = readFile<float>("./input_data/weights.data");
    vector<float> expected = readFile<float>("./golden_data/expected.data");
    vector<float> output(expected.size());

    cout << "Output size: " << expected.size() << endl;

    // Run kernel on Ascend device
    run_conv2d_kernel(input, weights, output, N, C, H, W, F, KH, KW, OH, OW, BLOCK_H, BLOCK_W);

    // Verify results
    if (verify(output, expected)) {
        printf("✅ CCE conv2d kernel output matches Triton kernel output.\n");
    } else {
        printf("❌ Output mismatch.\n");
    }

    return 0;
}
