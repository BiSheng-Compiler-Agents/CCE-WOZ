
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
#include <random>
#include <algorithm>

#define DAV_LIB_PATH "./flash_attention_kernel.o"
#define KERNEL_NAME "partition_optimizer_manager_10"
#define EPSILON 0.0001
#define CHECK(cmd)                                                \
    do {                                                          \
        rtError_t _err = (cmd);                                   \
        if (_err != RT_ERROR_NONE) {                              \
            fprintf(stderr, "%s failed at %s:%d, error: %#x\n",  \
                    #cmd, __FILE__, __LINE__, _err);              \
            abort();                                              \
        } else {                                                  \
            fprintf(stdout, "%s success\n", #cmd);                        \
        }                                                         \
    } while (0)
#define grid_dim 1


template <typename T>
struct is_vector : std::false_type {};

template <typename T, typename Alloc>
struct is_vector<std::vector<T, Alloc>> : std::true_type {};

template <typename T>
std::vector<T> readFile(const std::string &fileName)
{
    std::ifstream ifs(fileName.c_str(), std::ios::in | std::ios::binary | std::ios::ate);
    std::ifstream::pos_type fileSize = ifs.tellg();
    ifs.seekg(0, std::ios::beg);

    std::vector<T> bytes(fileSize / sizeof(T));
    ifs.read(reinterpret_cast<char*>(bytes.data()), fileSize);

    return bytes;
}

// Verify L2-norm difference within EPSILON tolerance
template <typename T>
int verify(std::vector<T> expected, std::vector<T> output) {
    if (output.size() != expected.size()) {
        fprintf(stderr, "❌ Size mismatch: output=%zu, expected=%zu\n", output.size(), expected.size());
        return 1;
    }

    for (size_t i = 0; i < expected.size(); i++) {
        if (std::isnan(output[i]) || std::isnan(expected[i])) {
            fprintf(stderr, "❌ NaN detected at index %zu: output=%.6f, expected=%.6f\n", i, static_cast<float>(output[i]), static_cast<float>(expected[i]));
            return 1;
        }

        float diff = fabsf(output[i] - expected[i]);
        if (diff > EPSILON) {
            fprintf(stderr, "❌ Mismatch at index %zu: output=%.6f, expected=%.6f\n", i, static_cast<float>(output[i]), static_cast<float>(expected[i]));
            return 1;
        }
    }
    return 0;
}

template <typename T>
int verify(T expected, T output) {
    if (std::isnan(output) || std::isnan(expected)) {
        fprintf(stderr,"❌ NaN detected: output=%.6f, expected=%.6f\n", static_cast<float>(output), static_cast<float>(expected));
        return 1;
    }

    float diff = fabsf(output - expected);
    if (diff > EPSILON) {
        fprintf(stderr,"❌ Mismatch: output=%.6f, expected=%.6f\n", static_cast<float>(output), static_cast<float>(expected));
        return 1;
    }

    return 0;
}

template <typename T>
T make_zero_like(const T& example) {
    if constexpr (is_vector<T>::value) {
        return std::vector<typename T::value_type>(example.size(), 0);
    } else {
        return static_cast<T>(0.0);
    }
}

template <typename T>
void copy_back(std::vector<T>& host_arg, std::vector<void*>& device_outputs, std::vector<size_t>& output_bytes, uint64_t& vec_counter) {
    CHECK(aclrtMemcpy(host_arg.data(), output_bytes[vec_counter], device_outputs[vec_counter], output_bytes[vec_counter], ACL_MEMCPY_DEVICE_TO_HOST));
    vec_counter++;
}


std::tuple<std::vector<float>, std::vector<float>, uint64_t, uint64_t, uint64_t, uint64_t> initialize() {
    const uint64_t n_cols = 16;
    const uint64_t n_rows = 1;
    const uint64_t stride_om = 16;
    const uint64_t out_base = 0;
    
    std::vector<float> out(n_cols);
    std::vector<float> acc_o(n_cols);
    std::mt19937 rng(std::random_device{}());
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);

    // Initialize input data
    for (uint64_t i = 0; i < n_cols; ++i) {
        acc_o[i] = dist(rng);
    }

    return std::make_tuple(out, acc_o, out_base, stride_om, n_rows, n_cols);
}
void cpu_reference(std::vector<float>& out, std::vector<float>& acc_o, uint64_t out_base, uint64_t stride_om, uint64_t n_rows, uint64_t n_cols) {
    // Simple copy operation - this is a simplified version of what the kernel does
    // The kernel processes elements in chunks of 16 with vector operations
    for (uint64_t i = 0; i < n_cols; ++i) {
        out[i] = acc_o[i];
    }
}

template <typename... Args>
std::tuple<std::vector<void*>, std::vector<void*>, std::vector<size_t>> prepare_kernel_args(Args&... args) {

    CHECK(rtSetDevice(0));
    CHECK(rtDeviceReset(0));
    CHECK(rtSetDevice(0));

    std::vector<void*> kernel_args;
    std::vector<void*> device_outputs;
    std::vector<size_t> output_bytes;

    (void)std::initializer_list<int>{
        (([&](){
            using OriginalType = std::remove_reference_t<decltype(args)>; 
            using CleanType = std::decay_t<Args>;                          

            // --- vector branch ---
            if constexpr (is_vector<CleanType>::value) {
                size_t ptr_bytes = args.size() * sizeof(typename CleanType::value_type);
                void* ptr; 
                CHECK(aclrtMalloc(&ptr, ptr_bytes, ACL_MEM_MALLOC_NORMAL_ONLY));
                CHECK(aclrtMemcpy(ptr, ptr_bytes, args.data(), ptr_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
                kernel_args.push_back(ptr); 
                device_outputs.push_back(ptr);
                output_bytes.push_back(ptr_bytes);  

            // --- floating point branch ---
            } else if constexpr (std::is_floating_point<CleanType>::value) {
                void* ptr = (void*)(uint64_t)&args;
                kernel_args.push_back(ptr);

            // --- other types ---
            } else {
                void* ptr = (void*)(uint64_t)args;
                kernel_args.push_back(ptr);       
            }
        }()), 0)...
    };

    return std::make_tuple(kernel_args, device_outputs, output_bytes);
}


int cleanup(std::vector<void*>& device_outputs, const rtStream_t& stream) {
    for (auto ptr : device_outputs) {
        CHECK(aclrtFree(ptr));
    }

    CHECK(aclrtDestroyStream(stream));
    CHECK(rtDeviceReset(0));

    aclFinalize();

    return 0;
}


rtStream_t run_kernel(std::vector<void*>& kernel_args) {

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

    // Launch kernel
    // Warmup & timed launch
    auto t0 = std::chrono::high_resolution_clock::now();
    CHECK(rtKernelLaunch((void*)funcHandle.get(), grid_dim, kernel_args.data(), kernel_args.size() * sizeof(void*), nullptr, stream));
    CHECK(rtStreamSynchronize(stream));
    auto t1 = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed = t1 - t0;
    printf("Elapsed time: %.6f s\n", elapsed.count());

    return stream;
}


int main(int argc, char** argv) {       
    // Initialize kernel inputs
    auto [out, acc_o, out_base, stride_om, n_rows, n_cols] = initialize();

    // Create empty copy of kernel inputs

    auto out_copy = out;
    auto acc_o_copy = acc_o;
    auto out_base_copy = out_base;
    auto stride_om_copy = stride_om;
    auto n_rows_copy = n_rows;
    auto n_cols_copy = n_cols;

    // Allocate device memory and prepare kernel args
    auto [kernel_args, device_outputs, output_bytes] = prepare_kernel_args(out, acc_o, out_base, stride_om, n_rows, n_cols);

    // Run kernel on Ascend device
    const auto& stream = run_kernel(kernel_args);

    // Copy back results

    uint64_t vec_counter = 0;
    copy_back(out, device_outputs, output_bytes, vec_counter);
    copy_back(acc_o, device_outputs, output_bytes, vec_counter);

    // Cleanup memory
    cleanup(device_outputs, stream);

    // update kernel inputs in cpu
    cpu_reference(out_copy, acc_o_copy, out_base_copy, stride_om_copy, n_rows_copy, n_cols_copy);

    // Verify results

    fprintf(stderr, "Checking correctness for out...\n");
    if (verify(out_copy, out)) {
        fprintf(stderr, "❌ Output mismatch.\n");
        fprintf(stderr, "Checking correctness for out failed!\n");
        return 1;
    }
    fprintf(stderr, "Checking correctness for acc_o...\n");
    if (verify(acc_o_copy, acc_o)) {
        fprintf(stderr, "❌ Output mismatch.\n");
        fprintf(stderr, "Checking correctness for acc_o failed!\n");
        return 1;
    }
    fprintf(stderr, "Checking correctness for out_base...\n");
    if (verify(out_base_copy, out_base)) {
        fprintf(stderr, "❌ Output mismatch.\n");
        fprintf(stderr, "Checking correctness for out_base failed!\n");
        return 1;
    }
    fprintf(stderr, "Checking correctness for stride_om...\n");
    if (verify(stride_om_copy, stride_om)) {
        fprintf(stderr, "❌ Output mismatch.\n");
        fprintf(stderr, "Checking correctness for stride_om failed!\n");
        return 1;
    }
    fprintf(stderr, "Checking correctness for n_rows...\n");
    if (verify(n_rows_copy, n_rows)) {
        fprintf(stderr, "❌ Output mismatch.\n");
        fprintf(stderr, "Checking correctness for n_rows failed!\n");
        return 1;
    }
    fprintf(stderr, "Checking correctness for n_cols...\n");
    if (verify(n_cols_copy, n_cols)) {
        fprintf(stderr, "❌ Output mismatch.\n");
        fprintf(stderr, "Checking correctness for n_cols failed!\n");
        return 1;
    }

    fprintf(stdout, "✅ CCE kernel output matches reference output.\n");
    return 0;
}
