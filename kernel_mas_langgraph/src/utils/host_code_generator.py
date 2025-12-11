import sys
sys.path.insert(0, '.')

from kernel_mas.src.utils import get_logger
import os
from textwrap import dedent
import re
import itertools

logger = get_logger(__name__, enable_console=True)

class HostCodeGenerator:
    def __init__(self):
        pass

    def _check_readIOFiles_function(self):
        pattern = re.compile(
        r'std::tuple<([\s\S]*?)>\sreadIOFiles\(\s*bool\s+read_inputs\s*\)\s*\{'
        r'[\s\S]*?'
        r'\s*return std::make_tuple\((.*?)\);\s*\}',
        re.DOTALL
        )
        match = re.search(pattern, self.host_code)
        if match:
            init_function = match.group(0)
            return_vars_types = match.group(1)
            return_vars = match.group(2)
            return_vars_types_list = [s.strip() for s in return_vars_types.split(',')]
            return_vars_list = [s.strip() for s in return_vars.split(',')]
        else:
            message = dedent('''
            The host code is expected to contain a readIOFiles function like:
            std::tuple</* variable types to return */> readIOFiles() {

                /* function body to define variables and readIOFiles inputs */
                             
                return std::make_tuple(/* variables to return */)
            }                
            ''')
            raise Exception(message)

        if len(return_vars_list) != len(return_vars_types_list):
            message = dedent('''
                             Number of returned variables does not match function declaration!''')
            raise Exception(message)
        
        pattern = re.compile(r'@triton.jit\s+def\s+(\S+)\s*\((.*?)\)\s*', re.DOTALL)
        match = pattern.search(self.triton_code)
        if match:
            triton_kernel_args = match.group(2)
            triton_kernel_args_list = [s.strip() for s in triton_kernel_args.split(',')]
        else:
            message = dedent('''
                             Could not find the kernel in the triton code!''')
            raise Exception(message)

        if len(triton_kernel_args_list) != len(return_vars_list):
            message = dedent('''
            The number of returned variables in readIOFiles() function does not match the number of arguments in the entry function of Triton kernel! 
            ''')
            raise Exception(message)
        
        for i, (kernel_arg, return_var) in enumerate(zip(triton_kernel_args_list, return_vars_list)):
            if kernel_arg.split(':')[0].lower() != return_var.lower():
                message = dedent(f'''
                The returned variable name in readIOFiles() function and Triton entry function argument name at index {i} do not match! 
                ''')
                raise Exception(message)

        return init_function, return_vars_list, return_vars_types_list

    def _construct_main_function(self, return_vars_list, return_vars_types_list):

        return_vars = ', '.join(return_vars_list)
        return_vars_copy_list = [f'{arg}_copy' for arg in return_vars_list]
        return_vars_copy = ', '.join(return_vars_copy_list)

        copy_vars = ""
        for arg in return_vars_list:
            copy_vars += dedent(f'''
                                auto {arg}_copy = {arg};''')
        copy_vars = '\n'.join([' ' * 12 + l for l in copy_vars.splitlines()]) 

        copy_back = dedent('''
        uint64_t vec_counter = 0;''')
        for arg, arg_type in zip(return_vars_list, return_vars_types_list):
            if 'std::vector' not in arg_type:
                continue
            copy_back += dedent(f''' 
            copy_back({arg}, device_outputs, output_bytes, vec_counter);''')
        copy_back = '\n'.join([' ' * 12 + l for l in copy_back.splitlines()])

        verifies = ""
        for arg in return_vars_list:
            verifies += dedent(f''' 
            fprintf(stderr, "Checking correctness for {arg}...\\n");
            if (verify({arg}_copy, {arg})) {{
                fprintf(stderr, "❌ Output mismatch.\\n");
                fprintf(stderr, "Checking correctness for {arg} failed!\\n");
                return 1;
            }}''')
        verifies = '\n'.join([' ' * 12 + l for l in verifies.splitlines()])

        main_function = dedent(f'''
        int main(int argc, char** argv) {{       
            // Initialize kernel inputs
            auto [{return_vars}] = readIOFiles(true);

            // Allocate device memory and prepare kernel args
            auto [kernel_args, device_outputs, output_bytes] = prepare_kernel_args({return_vars});

            // Run kernel on Ascend device
            const auto& stream = run_kernel(kernel_args);

            // Copy back results
            {copy_back}

            // Cleanup memory
            cleanup(device_outputs, stream);

            // update kernel inputs in cpu
            auto [{return_vars_copy}] = readIOFiles(false);

            // Verify results
            {verifies}

            fprintf(stdout, "✅ CCE kernel output matches reference output.\\n");
            return 0;
        }}
        ''')

        return main_function

    def _construct_prepare_kernel_args_function(self):
        prepare_kernel_args_function = dedent(r'''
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
        ''')

        return prepare_kernel_args_function
    
    def _construct_run_kernel_function(self):
        run_kernel_function = dedent(r'''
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
        ''')

        return run_kernel_function

    def _construct_cleanup_function(self):
        cleanup_function = dedent(r'''
        int cleanup(std::vector<void*>& device_outputs, const rtStream_t& stream) {
            for (auto ptr : device_outputs) {
                CHECK(aclrtFree(ptr));
            }

            CHECK(aclrtDestroyStream(stream));
            CHECK(rtDeviceReset(0));

            aclFinalize();

            return 0;
        }
        ''')

        return cleanup_function

    def _construct_defines_includes(self):
        pattern = re.compile(r'@triton.jit\s+def\s+(\S+)\s*\((.*?)\)\s*', re.DOTALL)
        match = pattern.search(self.triton_code)
        if not match:
            raise Exception('Could not find the kernel in the triton code!')
        
        kernel_name = match.group(1)
        define_kernel_file = f'#define DAV_LIB_PATH "./{self.kernel_file_name}.o"'
        define_kernel_name = f'#define KERNEL_NAME "{kernel_name}"'
        define_check = dedent(r'''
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
        ''').strip()
        includes = dedent('''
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
        ''')

        defines = (
            f'{define_kernel_file}\n'
            f'{define_kernel_name}\n'
            f'{define_check}\n'
        )

        # Extract tester includes
        debugger_includes = re.findall(r'^\s*#include\s.*', self.host_code, re.MULTILINE)
        if debugger_includes:
            includes += '\n'.join([i.strip() for i in debugger_includes]) + '\n'

        # Extract tester defines
        debugger_defines = re.findall(r'^\s*#define\s.*', self.host_code, re.MULTILINE)
        if debugger_defines:
            defines += '\n'.join([i.strip() for i in debugger_defines]) + '\n'

        match = re.search(r'^\s*#define\sgrid_dim\s.+', self.host_code, re.MULTILINE)
        if not match:
            message = dedent(f'''
                Could not find `grid_dim` in your host code! Please specify it using #define.  
                ''').strip()
            raise Exception(message)

        predefined_functions = dedent(r'''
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
        ''')

        defines_includes = (
            f'{includes}\n'
            f'{defines}\n'
            f'{predefined_functions}\n'
        )
    
        return defines_includes
        
    def construct(self, host_path: str, kernel_path: str) -> str:

        with open(host_path, 'r') as f:
            host_code = f.read()
        with open(kernel_path, 'r') as f:
            triton_code = f.read()

        self.triton_code = triton_code.replace('\\n', '\n')
        self.host_code = host_code.replace('\\n', '\n')
        self.kernel_file_name = os.path.basename(kernel_path).split('.')[0]

        readfile_function, return_vars_list, return_vars_types_list = self._check_readIOFiles_function()
        defines_includes = self._construct_defines_includes()
        prepare_kernel_args_function = self._construct_prepare_kernel_args_function()
        run_kernel_function = self._construct_run_kernel_function()
        cleanup_function = self._construct_cleanup_function()
        main_function = self._construct_main_function(return_vars_list, return_vars_types_list)

        constructed_host_code = (
            f'{defines_includes}\n'
            f'{readfile_function}\n'
            f'{prepare_kernel_args_function}\n'
            f'{cleanup_function}\n'
            f'{run_kernel_function}\n'
            f'{main_function}'
        )

        return constructed_host_code

if __name__ == "__main__":

    constructor = HostCodeGenerator(epsilon=1e-2)
    host_path = '/home/s00929845/Codes/t-llm-compiler/kernel_mas_langgraph/datasets/TritonBench_G_v1/mul_exponent_compensator/mul_exponent_compensator.cpp'
    kernel_path = '/home/s00929845/Codes/t-llm-compiler/kernel_mas_langgraph/datasets/TritonBench_G_v1/mul_exponent_compensator/mul_exponent_compensator_kernel.py'
    
    cosntructed_host_code = constructor.construct(host_path, kernel_path)
    print(cosntructed_host_code)
