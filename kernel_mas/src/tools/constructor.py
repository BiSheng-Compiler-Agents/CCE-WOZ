import sys
sys.path.insert(0, '.')

from kernel_mas.src.utils import get_logger
import os
from textwrap import dedent
import re
import itertools

logger = get_logger(__name__, enable_console=True)

class ConstructorTool:
    def __init__(self,
                 host_code: str,
                 cce_code: str, 
                 kernel_path: str,
                 epsilon: float = 1e-1
                 ):

        self.kernel_file_name = os.path.basename(kernel_path).split('.')[0]
        self.cce_code = cce_code
        self.host_code = host_code
        self.epsilon = epsilon
        self.valid_types = ['std::vector<float>', 'uint32_t', 'uint16_t']
    def _normalize_name(self, name: str) -> str:
        # Lowercase, strip whitespace and common adornments like *, &, .data(), etc.
        n = name.strip()
        # Drop anything like std::move(x) → x
        n = re.sub(r'^(?:std::move|std::forward)<[^>]*>\((.*)\)$', r'\1', n)
        n = re.sub(r'^(?:std::move|std::forward)\((.*)\)$', r'\1', n)
        # Remove trailing .data() or similar accessors
        n = re.sub(r'\.data\(\)\s*$', '', n)
        # Remove address-of/dereference symbols and array suffixes
        n = re.sub(r'[\*\&]+', '', n)
        n = re.sub(r'\[[^\]]*\]\s*$', '', n)
        # Keep only identifier-ish characters
        n = re.sub(r'[^a-zA-Z0-9_]', '', n)
        return n.lower()

    def _extract_kernel_arg_name(self, arg:str) -> str:
        arg = re.sub(r'\b__(?:[A-Za-z0-9_]+)__\b', '', arg)  
        arg = re.sub(r'\s+', ' ', arg)  
        token = re.split(r'[\s\*\&]+', arg.strip())[-1]
        return token
    
    def _split_csv_preserving(self, name: str) -> list[str]:
        out, depth, cur = [], 0, []
        for ch in name:
            if ch == '<':
                depth += 1
                cur.append(ch)
            elif ch == '>':
                depth = max(0, depth - 1)
                cur.append(ch)
            elif ch == ',' and depth == 0:
                out.append(''.join(cur).strip())
                cur = []
            else:
                cur.append(ch)
        if cur:
            out.append(''.join(cur).strip())
        return out
    
    def _reorder_cpu_reference_to_kernel_signature(self):
        pattern = re.compile(
            r'(std::tuple<)([\s\S]*?)(>\s*cpu_reference\s*\(\)\s*\{)'   # groups 1,2,3: tuple< TYPES > cpu_reference() {
            r'([\s\S]*?)'                                               # group 4: body up to the return
            r'(return\s+std::make_tuple\s*\()([\s\S]*?)(\)\s*;\s*\})',  # groups 5,6,7: 'return make_tuple(' VARS ')...}'
            re.DOTALL
        )
        m = pattern.search(self.host_code)
        if not m:
            raise Exception("Could not locate cpu_reference() with explicit std::tuple<...> and std::make_tuple(...).")

        types_str = m.group(2)
        body_before_return = m.group(4)
        vars_str = m.group(6)

        # Parse lists (robust to template commas)
        current_types = [s.strip() for s in self._split_csv_preserving(types_str)]
        current_vars  = [s.strip() for s in self._split_csv_preserving(vars_str)]

        # Sanity check: your tool expects these to align
        if len(current_types) != len(current_vars):
            raise Exception(
                f"cpu_reference() type/var count mismatch: {len(current_types)} types vs {len(current_vars)} values."
            )

        # 2) Parse kernel arg names in order
        pat = re.compile(
            r'extern\s+"C"\s+__global__\s+\[aicore\\?\]\s+void\s+(\S+)\s*\((.*?)\)\s*',
            re.DOTALL
        )
        km = pat.search(self.cce_code)
        if not km:
            raise Exception("Entry function is missing from the cce code!")

        kernel_args_raw = [s.strip() for s in self._split_csv_preserving(km.group(2))]
        kernel_arg_names = [self._extract_kernel_arg_name(s) for s in kernel_args_raw]
        kernel_norms = [self._normalize_name(n) for n in kernel_arg_names]

        # 3) Build var type map from current tuple (by position)
        var_norms = [self._normalize_name(v) for v in current_vars]
        var_to_type = {vn: ty for vn, ty in zip(var_norms, current_types)}
        var_norm_to_original = {vn: v for vn, v in zip(var_norms, current_vars)}

        # 4) Compute the permutation to match kernel order
        new_vars = []
        new_types = []
        missing = []
        for kn in kernel_norms:
            if kn in var_to_type and kn in var_norm_to_original:
                new_vars.append(var_norm_to_original[kn])
                new_types.append(var_to_type[kn])
            else:
                missing.append(kn)

        if missing:
            raise Exception(
                "The following kernel arguments were not found among cpu_reference() return variables: "
                + ", ".join(missing)
            )

        # Ensure counts match exactly
        if len(new_vars) != len(current_vars):
            raise Exception(
                f"Count mismatch: kernel has {len(kernel_arg_names)} args but cpu_reference() returns {len(current_vars)} values."
            )

        # 5) Rebuild the function with reordered types and return tuple
        new_types_str = ", ".join(new_types)
        new_vars_str  = ", ".join(new_vars)

        rebuilt = (
            m.group(1) + new_types_str + m.group(3) +                   # 'std::tuple<' + NEW_TYPES + '> cpu_reference(){'
            body_before_return +
            m.group(5) + new_vars_str + m.group(7)                      # 'return std::make_tuple(' + NEW_VARS + '); }'
        )

        # 6) Swap the old block for the new one (single replacement)
        self.host_code = self.host_code[:m.start()] + rebuilt + self.host_code[m.end():]

    def _construct_main_function(self):
        
        pattern = re.compile(
        r'std::tuple<([\s\S]*?)>\scpu_reference\(\)\s*\{'
        r'[\s\S]*?'
        r'\s*return std::make_tuple\((.*?)\);\s*\}',
        re.DOTALL
        )
        match = re.search(pattern, self.host_code)
        if match:
            return_vars_types = match.group(1)
            return_vars = match.group(2)
            return_vars_types_list = [s.strip() for s in return_vars_types.split(',')]
            return_vars_list = [s.strip() for s in return_vars.split(',')]
            reference_function = match.group(0)
        else:
            message = dedent('''
            The host code is expected to contain a cpu reference function like:
            std::tuple</* variable types to return */> cpu_reference() {

                /* function body to initialize variables */
                             
                return std::make_tuple(/* variables to return */)
            }                
            ''')
            logger.error(message)
            raise Exception(message)
        
        for type in return_vars_types_list:
            if type not in self.valid_types:
                message = dedent(f'''
                Invalid return type found in cpu_reference() function! Valid types are:
                {', '.join(self.valid_types)}
                ''')
                logger.error(message)
                raise Exception(message)
        
        pat = re.compile(
        r'extern\s+"C"\s+__global__\s+\[aicore\\?\]\s+void\s+(\S+)\s*\((.*?)\)\s*',
        re.DOTALL
        )

        match = pat.search(self.cce_code)
        if match:
            cce_kernel_args = match.group(2)
            cce_kernel_args_list = [s.strip() for s in cce_kernel_args.split(',')]
        else:
            message = '''
            Entry function is missing from the cce code! 
            '''
            logger.error(message)
            raise Exception(message)

        if len(cce_kernel_args_list) != len(return_vars_list):
            message = '''
            The number of returned variables in cpu_reference() function does not match the number of arguments in the entry function of cce kernel! 
            '''
            logger.error(message)
            raise Exception(message)
        
        for i, (kernel_arg, return_var) in enumerate(zip(cce_kernel_args_list, return_vars_list)):
            if kernel_arg.split(' ')[-1].lower() != return_var.lower():
                message = dedent(f'''
                The returned variable name in cpu_reference function and cce entry function argument name at index {i} do not match! 
                ''')
                logger.error(message)
                raise Exception(message)
            
        copy_vars = ""
        for arg in return_vars_list:
            copy_vars += dedent(f'''
                                auto {arg}_copy = make_zero_like({arg});''')
        copy_vars = '\n'.join([' ' * 12 + l for l in copy_vars.splitlines()])   

        # copy_vars = ""
        # for arg in return_vars_list:
        #     copy_vars += dedent(f'''
        #                         auto {arg}_copy = {arg};''')
        # copy_vars = '\n'.join([' ' * 12 + l for l in copy_vars.splitlines()]) 

        run_kernel_args = return_vars 
        for arg in return_vars_list:
            run_kernel_args += f', {arg}_copy'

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
        # TODO Use scalar partition to initialize cpu references
        # TODO treat all kernel arguments as I/O
        main_function = dedent(f'''
        int main(int argc, char** argv) {{       
                               
            const auto& [{return_vars}] = cpu_reference();
            {copy_vars}

            // Run kernel on Ascend device
            run_kernel({run_kernel_args});

            // Verify results
            {verifies}

            fprintf(stdout, "✅ CCE kernel output matches reference output.\\n");
            return 0;
        }}
        ''')

        return main_function
    
    def _construct_run_kernel_function(self):
        run_kernel_function = dedent(r'''
        template <typename... Args>
        int run_kernel(Args&... args) {

            CHECK(rtSetDevice(0));
            CHECK(rtDeviceReset(0));
            CHECK(rtSetDevice(0));

            std::vector<void*> kernel_args;
            std::vector<std::any> host_outputs;
            std::vector<const std::type_info*> host_types;
            std::vector<void*> device_outputs;
            std::vector<size_t> output_bytes;

            (void)std::initializer_list<int>{
                (([&](){
                    using OriginalType = std::remove_reference_t<decltype(args)>; 
                    using CleanType = std::decay_t<Args>;                          

                    // --- vector branch ---
                    if constexpr (is_vector<CleanType>::value) {
                        if constexpr (std::is_const<OriginalType>::value) {
                            size_t ptr_bytes = args.size() * sizeof(typename CleanType::value_type);
                            void* ptr; 
                            CHECK(aclrtMalloc(&ptr, ptr_bytes, ACL_MEM_MALLOC_NORMAL_ONLY));
                            CHECK(aclrtMemcpy(ptr, ptr_bytes, args.data(), ptr_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
                            kernel_args.push_back(ptr); 
                            device_outputs.push_back(ptr);
                            output_bytes.push_back(ptr_bytes);  
                        } else {
                            host_outputs.push_back(&args);
                            host_types.push_back(&typeid(Args));
                        }

                    // --- floating point branch ---
                    } else if constexpr (std::is_floating_point<CleanType>::value) {
                        if constexpr (std::is_const<OriginalType>::value) {
                            void* ptr = (void*)(uint64_t)&args;
                            kernel_args.push_back(ptr);
                        }

                    // --- other types ---
                    } else {
                        if constexpr (std::is_const<OriginalType>::value) {
                            void* ptr = (void*)(uint64_t)args;
                            kernel_args.push_back(ptr);
                        }
                    }

                }()), 0)...
            };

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
            uint32_t grid_dim = 1;

            // Warmup & timed launch
            auto t0 = std::chrono::high_resolution_clock::now();
            CHECK(rtKernelLaunch((void*)funcHandle.get(), grid_dim, kernel_args.data(), kernel_args.size() * sizeof(void*), nullptr, stream));
            CHECK(rtStreamSynchronize(stream));
            auto t1 = std::chrono::high_resolution_clock::now();
            std::chrono::duration<double> elapsed = t1 - t0;
            printf("Elapsed time: %.6f s\n", elapsed.count());

            // === Copy results back ===
            for (size_t i = 0; i < host_outputs.size(); ++i) {
                const std::type_info& type = *host_types[i];
                if (type == typeid(std::vector<int>)) {
                    auto real_vec_ptr = std::any_cast<std::vector<int>*>(host_outputs[i]);
                    CHECK(aclrtMemcpy(real_vec_ptr->data(), output_bytes[i], device_outputs[i], output_bytes[i], ACL_MEMCPY_DEVICE_TO_HOST));
                } else if (type == typeid(std::vector<float>)) {
                    auto real_vec_ptr = std::any_cast<std::vector<float>*>(host_outputs[i]);
                    CHECK(aclrtMemcpy(real_vec_ptr->data(), output_bytes[i], device_outputs[i], output_bytes[i], ACL_MEMCPY_DEVICE_TO_HOST));
                }
            }

            for (auto ptr : device_outputs) {
                CHECK(aclrtFree(ptr));
            }

            CHECK(aclrtDestroyStream(stream));
            CHECK(rtDeviceReset(0));

            aclFinalize();

            return 0;
        }
        ''')

        return run_kernel_function

    def _construct_defines_includes(self):
        match = re.search(r'extern "C" __global__ \[aicore\] void (.*?)\(', self.cce_code)
        if not match:
            raise Exception('Could not find the entry function in the cce code!')
        
        kernel_name = match.group(1)
        define_kernel_file = f'#define DAV_LIB_PATH "./{self.kernel_file_name}.o"'
        define_kernel_name = f'#define KERNEL_NAME "{kernel_name}"'
        define_epsilon = f'#define EPSILON {self.epsilon}'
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
        ''')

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
        #include <algorithm>
        #include <any>
        ''')

        predefined_functions = dedent(r'''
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
        int verify(std::vector<T> output, std::vector<T> expected) {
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
        
        template <typename T>
        int verify(T output, T expected) {
            if (std::isnan(output) || std::isnan(expected)) {
                fprintf(stderr,"❌ NaN detected: output=%.6f, expected=%.6f\n", output, expected);
                return 1;
            }

            float diff = fabsf(output - expected);
            if (diff > EPSILON) {
                fprintf(stderr,"❌ Mismatch: output=%.6f, expected=%.6f\n", output, expected);
                return 1;
            }
            
            return 0;
        }
                                      
        template <typename T>
        T make_zero_like(const T& example) {
            if constexpr (is_vector<T>::value) {
                return std::vector<typename T::value_type>(example.size(), 0);
            } else {
                return static_cast<T>(example);
            }
        }
        ''')

        defines = (
            f'{define_kernel_file}\n'
            f'{define_kernel_name}\n'
            f'{define_epsilon}\n'
            f'{define_check}'
        )

        defines_includes = (
            f'{includes}\n'
            f'{defines}\n'
            f'{predefined_functions}\n'
        )
    
        return defines_includes
        
    def construct(self) -> str:

        # TODO add fixed size number of elements greater than 64 in cpu_reference function
        # TODO check order of inputs in host match order of inputs in cce
        self._reorder_cpu_reference_to_kernel_signature()

        defines_includes = self._construct_defines_includes()
        run_kernel_function = self._construct_run_kernel_function()
        main_function = self._construct_main_function()

        constructed_host_code = (
            f'{defines_includes}\n'
            f'{self.host_code}\n'
            f'{run_kernel_function}\n'
            f'{main_function}'
        )

        return constructed_host_code

if __name__ == "__main__":

    host_code = dedent('''
    // Reference input and outputs
    std::tuple<std::vector<float>, std::vector<float>, std::vector<float>, uint32_t, uint32_t> cpu_reference()
    {
        uint32_t n_elements = 200;
        uint32_t block_size = 200;
        std::vector<float> x_ptr(n_elements);
        std::vector<float> y_ptr(n_elements);
        std::vector<float> output_ptr(n_elements);

        // Initialize matrices A and B with some values
        for (uint32_t i = 0; i < n_elements; i++) {
            x_ptr[i] = i + 1;
            y_ptr[i] = i + 1;
            output_ptr[i] = 0.0;
        }

        // Perform element-wise multiplication on CPU
        for (uint32_t i = 0; i < n_elements; i++) {
            output_ptr[i] = x_ptr[i] + y_ptr[i];
        }

        return std::make_tuple(y_ptr, x_ptr, output_ptr, n_elements, block_size);
    }
    ''')
    cce_code = '''
    #define VL_t (256/sizeof(float))

    extern "C" __global__ [aicore] void add_kernel(__gm__ float* x_ptr, __gm__ float* y_ptr, __gm__ float* output_ptr, uint64_t n_elements, uint64_t BLOCK_SIZE){
        uint64_t pid = block_idx;
        uint64_t block_start = pid * BLOCK_SIZE;
        uint64_t num_elements_to_process = min(BLOCK_SIZE, n_elements - block_start);

        __ubuf__ float* x_ubuf = (__ubuf__ float*)get_imm(0);
        __ubuf__ float* y_ubuf = (__ubuf__ float*)get_imm(BLOCK_SIZE * sizeof(float));
        __ubuf__ float* output_ubuf = (__ubuf__ float*)get_imm(2 * BLOCK_SIZE * sizeof(float));

        copy_gm_to_ubuf(x_ubuf, x_ptr + block_start, 0, 1, (num_elements_to_process * sizeof(float) + 31) / 32, 0, 0);
        copy_gm_to_ubuf(y_ubuf, y_ptr + block_start, 0, 1, (num_elements_to_process * sizeof(float) + 31) / 32, 0, 0);

        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        uint16_t inner_loopcount = (num_elements_to_process + VL_t - 1) / VL_t;

        __VEC_SCOPE__{
            vector_bool preg_all = pset_b32(PAT_ALL);

            for (uint16_t j = 0; j < inner_loopcount; ++j)
            {
                vector_f32 vreg_x;
                vector_f32 vreg_y;
                vector_f32 vreg_result;
                uint32_t offset = j * VL_t;

                vlds(vreg_x, x_ubuf, offset, NORM);
                vlds(vreg_y, y_ubuf, offset, NORM);
                vadd(vreg_result, vreg_x, vreg_y, preg_all, MODE_ZEROING);
                vsts(vreg_result, output_ubuf, offset, NORM_B32, preg_all);
            }
        }

        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

        copy_ubuf_to_gm(output_ptr + block_start, output_ubuf, 0, 1, (num_elements_to_process * sizeof(float) + 31) / 32, 0, 0);

        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    }
    '''
    constructor = ConstructorTool(host_code, cce_code,
                                  kernel_path='Triton_kernels/01-vector-add/01-vector-add_kernel.cce', epsilon=1e-2)
    cosntructed_host_code = constructor.construct()
    print(cosntructed_host_code)

    #TODO Right now for output pointers we also copy the references to device pointers. If the kernel does nothing or does not write in some memory in the kernel, we won't be able to catch it
    #TODO for variables passed as non-pointer in host e.g., uint16_t, we can't check if they are changed in host. The changes won't be reflected in host side. 