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

#define DAV_LIB_PATH "./flash_attention_kernel.o"
#define KERNEL_NAME "flash_attention_fwd_kernel"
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
#define grid_dim 32
#define EPSILON 1e-4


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


std::tuple<std::vector<float>, std::vector<float>, std::vector<float>, std::vector<float>, int, int, int, int, int, int, int, int, int, int, int, int, int, int, float, int, int, int> readIOFiles(bool read_inputs)
{
    std::string folder;
    if (read_inputs) {
        folder = "./input_data/";
    } else {
        folder = "./golden_data/";
    }
    std::string fileName;
    std::ifstream ifs;
    std::ifstream::pos_type fileSize;

    fileName = folder + "Q.data";
    std::vector<float> Q = readFile<std::vector<float>>(fileName);
    fileName = folder + "K.data";
    std::vector<float> K = readFile<std::vector<float>>(fileName);
    fileName = folder + "V.data";
    std::vector<float> V = readFile<std::vector<float>>(fileName);
    fileName = folder + "Out.data";
    std::vector<float> Out = readFile<std::vector<float>>(fileName);

    fileName = folder + "stride_qb.data";
    int stride_qb = readFile<int>(fileName);
    fileName = folder + "stride_qh.data";
    int stride_qh = readFile<int>(fileName);
    fileName = folder + "stride_qm.data";
    int stride_qm = readFile<int>(fileName);

    fileName = folder + "stride_kb.data";
    int stride_kb = readFile<int>(fileName);
    fileName = folder + "stride_kh.data";
    int stride_kh = readFile<int>(fileName);
    fileName = folder + "stride_kn.data";
    int stride_kn = readFile<int>(fileName);

    fileName = folder + "stride_vb.data";
    int stride_vb = readFile<int>(fileName);
    fileName = folder + "stride_vh.data";
    int stride_vh = readFile<int>(fileName);
    fileName = folder + "stride_vn.data";
    int stride_vn = readFile<int>(fileName);

    fileName = folder + "stride_ob.data";
    int stride_ob = readFile<int>(fileName);
    fileName = folder + "stride_oh.data";
    int stride_oh = readFile<int>(fileName);
    fileName = folder + "stride_om.data";
    int stride_om = readFile<int>(fileName);

    fileName = folder + "nheads.data";
    int nheads = readFile<int>(fileName);
    fileName = folder + "seqlen_k.data";
    int seqlen_k = readFile<int>(fileName);
    fileName = folder + "softmax_scale.data";
    float softmax_scale = readFile<float>(fileName);

    fileName = folder + "BLOCK_HEADDIM.data";
    int BLOCK_HEADDIM = readFile<int>(fileName);
    fileName = folder + "BLOCK_M.data";
    int BLOCK_M = readFile<int>(fileName);
    fileName = folder + "BLOCK_N.data";
    int BLOCK_N = readFile<int>(fileName);

    return std::make_tuple(Q, K, V, Out, stride_qb, stride_qh, stride_qm, stride_kb, stride_kh, stride_kn, stride_vb, stride_vh, stride_vn, stride_ob, stride_oh, stride_om, nheads, seqlen_k, softmax_scale, BLOCK_HEADDIM, BLOCK_M, BLOCK_N);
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
    auto [Q, K, V, Out, stride_qb, stride_qh, stride_qm, stride_kb, stride_kh, stride_kn, stride_vb, stride_vh, stride_vn, stride_ob, stride_oh, stride_om, nheads, seqlen_k, softmax_scale, BLOCK_HEADDIM, BLOCK_M, BLOCK_N] = readIOFiles(true);

    // Allocate device memory and prepare kernel args
    auto [kernel_args, device_outputs, output_bytes] = prepare_kernel_args(Q, K, V, Out, stride_qb, stride_qh, stride_qm, stride_kb, stride_kh, stride_kn, stride_vb, stride_vh, stride_vn, stride_ob, stride_oh, stride_om, nheads, seqlen_k, softmax_scale, BLOCK_HEADDIM, BLOCK_M, BLOCK_N);

    // Run kernel on Ascend device
    const auto& stream = run_kernel(kernel_args);

    // Copy back results

    uint64_t vec_counter = 0;
    copy_back(Q, device_outputs, output_bytes, vec_counter);
    copy_back(K, device_outputs, output_bytes, vec_counter);
    copy_back(V, device_outputs, output_bytes, vec_counter);
    copy_back(Out, device_outputs, output_bytes, vec_counter);

    // Cleanup memory
    cleanup(device_outputs, stream);

    // update kernel inputs in cpu
    auto [Q_copy, K_copy, V_copy, Out_copy, stride_qb_copy, stride_qh_copy, stride_qm_copy, stride_kb_copy, stride_kh_copy, stride_kn_copy, stride_vb_copy, stride_vh_copy, stride_vn_copy, stride_ob_copy, stride_oh_copy, stride_om_copy, nheads_copy, seqlen_k_copy, softmax_scale_copy, BLOCK_HEADDIM_copy, BLOCK_M_copy, BLOCK_N_copy] = readIOFiles(false);

    // Verify results

    fprintf(stderr, "Checking correctness for Q...\n");
    if (verify(Q_copy, Q)) {
        fprintf(stderr, "❌ Output mismatch.\n");
        fprintf(stderr, "Checking correctness for Q failed!\n");
        return 1;
    }
    fprintf(stderr, "Checking correctness for K...\n");
    if (verify(K_copy, K)) {
        fprintf(stderr, "❌ Output mismatch.\n");
        fprintf(stderr, "Checking correctness for K failed!\n");
        return 1;
    }
    fprintf(stderr, "Checking correctness for V...\n");
    if (verify(V_copy, V)) {
        fprintf(stderr, "❌ Output mismatch.\n");
        fprintf(stderr, "Checking correctness for V failed!\n");
        return 1;
    }
    fprintf(stderr, "Checking correctness for Out...\n");
    if (verify(Out_copy, Out)) {
        fprintf(stderr, "❌ Output mismatch.\n");
        fprintf(stderr, "Checking correctness for Out failed!\n");
        return 1;
    }
    fprintf(stderr, "Checking correctness for stride_qb...\n");
    if (verify(stride_qb_copy, stride_qb)) {
        fprintf(stderr, "❌ Output mismatch.\n");
        fprintf(stderr, "Checking correctness for stride_qb failed!\n");
        return 1;
    }
    fprintf(stderr, "Checking correctness for stride_qh...\n");
    if (verify(stride_qh_copy, stride_qh)) {
        fprintf(stderr, "❌ Output mismatch.\n");
        fprintf(stderr, "Checking correctness for stride_qh failed!\n");
        return 1;
    }
    fprintf(stderr, "Checking correctness for stride_qm...\n");
    if (verify(stride_qm_copy, stride_qm)) {
        fprintf(stderr, "❌ Output mismatch.\n");
        fprintf(stderr, "Checking correctness for stride_qm failed!\n");
        return 1;
    }
    fprintf(stderr, "Checking correctness for stride_kb...\n");
    if (verify(stride_kb_copy, stride_kb)) {
        fprintf(stderr, "❌ Output mismatch.\n");
        fprintf(stderr, "Checking correctness for stride_kb failed!\n");
        return 1;
    }
    fprintf(stderr, "Checking correctness for stride_kh...\n");
    if (verify(stride_kh_copy, stride_kh)) {
        fprintf(stderr, "❌ Output mismatch.\n");
        fprintf(stderr, "Checking correctness for stride_kh failed!\n");
        return 1;
    }
    fprintf(stderr, "Checking correctness for stride_kn...\n");
    if (verify(stride_kn_copy, stride_kn)) {
        fprintf(stderr, "❌ Output mismatch.\n");
        fprintf(stderr, "Checking correctness for stride_kn failed!\n");
        return 1;
    }
    fprintf(stderr, "Checking correctness for stride_vb...\n");
    if (verify(stride_vb_copy, stride_vb)) {
        fprintf(stderr, "❌ Output mismatch.\n");
        fprintf(stderr, "Checking correctness for stride_vb failed!\n");
        return 1;
    }
    fprintf(stderr, "Checking correctness for stride_vh...\n");
    if (verify(stride_vh_copy, stride_vh)) {
        fprintf(stderr, "❌ Output mismatch.\n");
        fprintf(stderr, "Checking correctness for stride_vh failed!\n");
        return 1;
    }
    fprintf(stderr, "Checking correctness for stride_vn...\n");
    if (verify(stride_vn_copy, stride_vn)) {
        fprintf(stderr, "❌ Output mismatch.\n");
        fprintf(stderr, "Checking correctness for stride_vn failed!\n");
        return 1;
    }
    fprintf(stderr, "Checking correctness for stride_ob...\n");
    if (verify(stride_ob_copy, stride_ob)) {
        fprintf(stderr, "❌ Output mismatch.\n");
        fprintf(stderr, "Checking correctness for stride_ob failed!\n");
        return 1;
    }
    fprintf(stderr, "Checking correctness for stride_oh...\n");
    if (verify(stride_oh_copy, stride_oh)) {
        fprintf(stderr, "❌ Output mismatch.\n");
        fprintf(stderr, "Checking correctness for stride_oh failed!\n");
        return 1;
    }
    fprintf(stderr, "Checking correctness for stride_om...\n");
    if (verify(stride_om_copy, stride_om)) {
        fprintf(stderr, "❌ Output mismatch.\n");
        fprintf(stderr, "Checking correctness for stride_om failed!\n");
        return 1;
    }
    fprintf(stderr, "Checking correctness for nheads...\n");
    if (verify(nheads_copy, nheads)) {
        fprintf(stderr, "❌ Output mismatch.\n");
        fprintf(stderr, "Checking correctness for nheads failed!\n");
        return 1;
    }
    fprintf(stderr, "Checking correctness for seqlen_k...\n");
    if (verify(seqlen_k_copy, seqlen_k)) {
        fprintf(stderr, "❌ Output mismatch.\n");
        fprintf(stderr, "Checking correctness for seqlen_k failed!\n");
        return 1;
    }
    fprintf(stderr, "Checking correctness for softmax_scale...\n");
    if (verify(softmax_scale_copy, softmax_scale)) {
        fprintf(stderr, "❌ Output mismatch.\n");
        fprintf(stderr, "Checking correctness for softmax_scale failed!\n");
        return 1;
    }
    fprintf(stderr, "Checking correctness for BLOCK_HEADDIM...\n");
    if (verify(BLOCK_HEADDIM_copy, BLOCK_HEADDIM)) {
        fprintf(stderr, "❌ Output mismatch.\n");
        fprintf(stderr, "Checking correctness for BLOCK_HEADDIM failed!\n");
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