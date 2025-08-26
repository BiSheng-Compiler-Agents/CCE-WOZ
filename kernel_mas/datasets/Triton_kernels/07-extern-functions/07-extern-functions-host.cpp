#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <acl/acl.h>
#include "runtime/rt.h"
#include <fstream>
#include <vector>
#include <assert.h>
#include <iostream>


#define EPSILON 1.0f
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

void run_asin_kernel(const vector<float> &host_input, vector<float> &host_output, uint16_t n_elements, uint16_t block_size) {
    rtError_t error;
    error = rtSetDevice(0);
    assert(error == RT_ERROR_NONE && "rtSetDevice 0 failed");

    error = rtDeviceReset(0);
    assert(error == RT_ERROR_NONE && "rtDeviceReset 0 failed");

    error = rtSetDevice(0);
    assert(error == RT_ERROR_NONE && "rtSetDevice 1 failed");

    void* dev_input;
    void* dev_output;
    void* n_elements_args = (void*) n_elements;
    void* block_size_args = (void*) block_size;

    size_t input_size = host_input.size() * sizeof(float);

    // Allocate device memory
    error = aclrtMalloc(&dev_input, input_size, ACL_MEM_MALLOC_NORMAL_ONLY);
    assert(error == RT_ERROR_NONE && "aclrtMalloc 1 failed");

    error = aclrtMalloc(&dev_output, input_size, ACL_MEM_MALLOC_NORMAL_ONLY);
    assert(error == RT_ERROR_NONE && "aclrtMalloc 2 failed");

    error = aclrtMemcpy(dev_input, input_size, host_input.data(), input_size, ACL_MEMCPY_HOST_TO_DEVICE);
    assert(error == RT_ERROR_NONE && "aclrtMemcpy 1 failed");

    // Load kernel binary (.o file compiled with ccec)
    void * binHandle;
    rtDevBinary_t binary;
    vector<char> aicoreBinStr = readFile<char>("./07-extern-functions-kernel.o");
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
    string func_name = "asin_kernel";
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
        dev_output,
        n_elements_args,
        block_size_args
    };

    // Launch the kernel: blockDim = rows (one task per row)
    int block_dim = (n_elements + block_size - 1) / block_size;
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

    error = aclrtMemcpy(host_output.data(), input_size, dev_output, input_size, ACL_MEMCPY_DEVICE_TO_HOST);
    assert(error == RT_ERROR_NONE && "aclrtMemcpy 3 failed");

    // Cleanup
    error = aclrtFree(dev_input);
    assert(error == RT_ERROR_NONE && "aclrtFree 1 failed");

    error = aclrtFree(dev_output);
    assert(error == RT_ERROR_NONE && "aclrtFree 2 failed");

    aclrtDestroyStream(stream);

    error = rtDeviceReset(0);
    assert(error == RT_ERROR_NONE && "rtDeviceReset 1 failed");

    aclFinalize();

}

int main() {
    vector<float> input = readFile<float>("./input_data/input.data");
    vector<float> expected = readFile<float>("./golden_data/expected.data");
    vector<float> output(expected.size());
    uint16_t block_size = 256;
    uint16_t n_elements = expected.size();

    cout << "Output size: " << expected.size() << endl;

    // Run kernel on Ascend device
    run_asin_kernel(input, output, n_elements, block_size);

    // Verify results
    if (verify(output, expected)) {
        printf("✅ CCE asin kernel output matches Triton kernel output.\n");
    } else {
        printf("❌ Output mismatch.\n");
    }

    return 0;
}
