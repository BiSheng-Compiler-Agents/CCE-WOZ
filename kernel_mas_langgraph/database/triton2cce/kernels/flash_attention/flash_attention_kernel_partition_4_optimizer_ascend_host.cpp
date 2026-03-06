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
#include <vector>
#include <cmath>

#define DAV_LIB_PATH "./flash_attention_kernel.o"
#define KERNEL_NAME "partition_optimizer_manager_5"
#define EPSILON 0.1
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
        if constexpr (! std::is_same_v<T, std::vector<char>>) {
            std::cout << "Values in " << fileName << ":\n";
            for (const auto& v : vec) std::cout << v << " ";
            std::cout << "\n";
        }

        return vec;                
    } else {
        T var;
        ifs.read(reinterpret_cast<char*>(&var), sizeof(T));
        std::cout << "Values in " << fileName << ":\n";
        std::cout << var << "\n";

        return var;                 
    }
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
void copy_back(std::vector<T>& host_arg, std::vector<void*>& device_outputs, std::vector<size_t>& output_bytes, uint64_t& vec_counter) {
    CHECK(aclrtMemcpy(host_arg.data(), output_bytes[vec_counter], device_outputs[vec_counter], output_bytes[vec_counter], ACL_MEMCPY_DEVICE_TO_HOST));
    vec_counter++;
}


std::tuple<std::vector<float>, std::vector<float>, std::vector<float>, std::vector<float>, uint64_t, uint64_t> initialize()
{
    uint64_t BLOCK_N = 64;
    uint64_t BLOCK_M = 64;
    std::vector<float> l_ij(BLOCK_M);
    std::vector<float> qk(BLOCK_M * BLOCK_N);
    std::vector<float> m_ij(BLOCK_M);
    std::vector<float> p(BLOCK_M * BLOCK_N);   
    std::mt19937 rng(std::random_device{}());
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);

    // Initialize input arrays with values
    for (uint64_t i = 0; i < BLOCK_N * BLOCK_M; i++) {
        qk[i] = dist(rng);
    }
    for (uint64_t i = 0; i < BLOCK_M; i++) {
        m_ij[i] = dist(rng);
    }

    return std::make_tuple(p, l_ij, qk, m_ij, BLOCK_M, BLOCK_N);
}

void cpu_reference(std::vector<float>& p, std::vector<float>& l_ij, std::vector<float>& qk, std::vector<float>& m_ij, uint64_t BLOCK_M, uint64_t BLOCK_N)
{
    for(int i = 0; i < BLOCK_M; i++) {
        float sum = 0.0;
        for(int j = 0; j < BLOCK_N; j++) {
            p[i * BLOCK_N + j] = std::exp(qk[i * BLOCK_N + j] - m_ij[i]);
            sum += p[i * BLOCK_N + j];
        }
        l_ij[i] = sum;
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
    std::vector<char> aicoreBinStr = readFile<std::vector<char>>(DAV_LIB_PATH);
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
    auto [p, l_ij, qk, m_ij, BLOCK_M, BLOCK_N] = initialize();

    // Create empty copy of kernel inputs

    auto p_copy = p;
    auto l_ij_copy = l_ij;
    auto qk_copy = qk;
    auto m_ij_copy = m_ij;
    auto BLOCK_M_copy = BLOCK_M;
    auto BLOCK_N_copy = BLOCK_N;

    // Allocate device memory and prepare kernel args
    auto [kernel_args, device_outputs, output_bytes] = prepare_kernel_args(p, l_ij, qk, m_ij, BLOCK_M, BLOCK_N);

    // Run kernel on Ascend device
    const auto& stream = run_kernel(kernel_args);

    // Copy back results

    uint64_t vec_counter = 0;
    copy_back(p, device_outputs, output_bytes, vec_counter);
    copy_back(l_ij, device_outputs, output_bytes, vec_counter);
    copy_back(qk, device_outputs, output_bytes, vec_counter);
    copy_back(m_ij, device_outputs, output_bytes, vec_counter);

    // Cleanup memory
    cleanup(device_outputs, stream);

    // update kernel inputs in cpu
    cpu_reference(p_copy, l_ij_copy, qk_copy, m_ij_copy, BLOCK_M_copy, BLOCK_N_copy);

    // Verify results

    fprintf(stderr, "Checking correctness for p...\n");
    if (verify(p_copy, p)) {
        fprintf(stderr, "❌ Output mismatch.\n");
        fprintf(stderr, "Checking correctness for p failed!\n");
        return 1;
    }
    fprintf(stderr, "Checking correctness for l_ij...\n");
    if (verify(l_ij_copy, l_ij)) {
        fprintf(stderr, "❌ Output mismatch.\n");
        fprintf(stderr, "Checking correctness for l_ij failed!\n");
        return 1;
    }
    fprintf(stderr, "Checking correctness for qk...\n");
    if (verify(qk_copy, qk)) {
        fprintf(stderr, "❌ Output mismatch.\n");
        fprintf(stderr, "Checking correctness for qk failed!\n");
        return 1;
    }
    fprintf(stderr, "Checking correctness for m_ij...\n");
    if (verify(m_ij_copy, m_ij)) {
        fprintf(stderr, "❌ Output mismatch.\n");
        fprintf(stderr, "Checking correctness for m_ij failed!\n");
        return 1;
    }
    fprintf(stderr, "Checking correctness for BLOCK_M...\n");
    if (verify(BLOCK_M_copy, BLOCK_M)) {
        fprintf(stderr, "❌ Output mismatch.\n");
        fprintf(stderr, "Checking correctness for BLOCK_M failed!\n");
        return 1;
    }
    fprintf(stderr, "Checking correctness for BLOCK_N...\n");
    if (verify(BLOCK_N_copy, BLOCK_N)) {
        fprintf(stderr, "❌ Output mismatch.\n");
        fprintf(stderr, "Checking correctness for BLOCK_N failed!\n");
        return 1;
    }

    fprintf(stdout, "✅ CCE kernel output matches reference output.\n");
    return 0;
}