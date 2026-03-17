import sys
sys.path.insert(0, '.')

from kernel_mas.src.utils import get_logger
import os
from textwrap import dedent
import re
import itertools
from langchain.tools import tool
from kernel_mas_langgraph.src.tools import BaseTool
from tree_sitter import Parser, Query, QueryCursor, Language
import tree_sitter_python

logger = get_logger(__name__, enable_console=True)

class AscendHostConstructorTool(BaseTool):
    def __init__(self,
                 kernel_path: str,
                 epsilon: float = 1e-1,
                 ):

        self.kernel_file_name = os.path.basename(kernel_path).split('.')[0]
        self.epsilon = epsilon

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
    
    def _reorder_initialize_to_kernel_signature(self):
        pattern = re.compile(
            r'(std::tuple<)([\s\S]*?)(>\s*initialize\s*\(\)\s*\{)'   # groups 1,2,3: tuple< TYPES > cpu_reference() {
            r'([\s\S]*?)'                                               # group 4: body up to the return
            r'(return\s+std::make_tuple\s*\()([\s\S]*?)(\)\s*;\s*\})',  # groups 5,6,7: 'return make_tuple(' VARS ')...}'
            re.DOTALL
        )
        m = pattern.search(self.host_code)
        if not m:
            raise Exception("Could not locate initialize() with explicit std::tuple<...> and std::make_tuple(...).")

        types_str = m.group(2)
        body_before_return = m.group(4)
        vars_str = m.group(6)

        # Parse lists (robust to template commas)
        current_types = [s.strip() for s in self._split_csv_preserving(types_str)]
        current_vars  = [s.strip() for s in self._split_csv_preserving(vars_str)]

        # Sanity check: your tool expects these to align
        if len(current_types) != len(current_vars):
            raise Exception(
                f"initialize() type/var count mismatch: {len(current_types)} types vs {len(current_vars)} values."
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
                "The following kernel arguments were not found among initialize() return variables: "
                + ", ".join(missing)
            )

        # Ensure counts match exactly
        if len(new_vars) != len(current_vars):
            raise Exception(
                f"Count mismatch: kernel has {len(kernel_arg_names)} args but initialize() returns {len(current_vars)} values."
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

    def _check_cpu_reference_function(self, return_vars_list):
        pattern = re.compile(
        r'void\scpu_reference\(([\s\S]*?)\)\s*\{'
        r'[\s\S]*?'
        r'\s*\}',
        re.DOTALL
        )
        match = re.search(pattern, self.host_code)
        if match:
            input_vars = match.group(1)
            input_vars_types = [s.strip().split(' ')[-2] for s in input_vars.split(',')]
            input_vars_names = [s.strip().split(' ')[-1] for s in input_vars.split(',')]
            s, _ = match.span(0)
            e = s
            open_count = 0
            close_count = 0
            while open_count != close_count or (open_count == 0 and close_count == 0):
                if self.host_code[e] == '}':
                    close_count += 1
                elif self.host_code[e] == '{':
                    open_count += 1
                e += 1
            reference_function = dedent(self.host_code[s:e])
        else:
            message = dedent('''
            The host code is expected to contain a cpu reference function like:
            void cpu_reference(/* inputs in the same order as initialize() function return variables */) {

                /* function body to initialize outputs */
                             
            }                
            ''')
            raise Exception(message)

        if len(input_vars_names) != len(return_vars_list):
            message = dedent('''
            The number of input variables in cpu_reference() function does not match the number of return variables in initialize() function! 
            ''')
            raise Exception(message)
        
        input_args_modified = []
        for return_var in return_vars_list:
            try:
                idx = input_vars_names.index(return_var)
                input_args_modified.append(input_vars_types[idx] + ' ' + input_vars_names[idx])
            except ValueError:
                message = dedent(f'''
                The return variable {return_var} in initialize() function could not be found in input arguments of cpu_reference() function! 
                ''')
                raise Exception(message)

        # Reorder cpu_reference inputs
        input_args_modified_str = ', '.join(input_args_modified)
        span_start_all, _ = match.span(0)
        span_start_args, span_end_args = match.span(1)
        span_start_args -= span_start_all
        span_end_args -= span_start_all
        reference_function = reference_function[:span_start_args] + input_args_modified_str + reference_function[span_end_args:]
            
        return reference_function

    def _check_init_function(self):
        pattern = re.compile(
        r'std::tuple<([\s\S]*?)>\sinitialize\(\)\s*\{'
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
            The host code is expected to contain a initialize function like:
            std::tuple</* variable types to return */> initialize() {

                /* function body to define variables and initialize inputs */
                             
                return std::make_tuple(/* variables to return */)
            }                
            ''')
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
            message = dedent('''
            Entry function is missing from the cce code! 
            ''')
            raise Exception(message)

        if len(cce_kernel_args_list) != len(return_vars_list):
            message = dedent('''
            The number of returned variables in initialize() function does not match the number of arguments in the entry function of cce kernel! 
            ''')
            raise Exception(message)
        
        for i, (kernel_arg, return_var) in enumerate(zip(cce_kernel_args_list, return_vars_list)):
            if kernel_arg.split(' ')[-1].lower() != return_var.lower():
                message = dedent(f'''
                The returned variable name in initialize() function and cce entry function argument name at index {i} do not match! 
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
            auto [{return_vars}] = initialize();

            // Create empty copy of kernel inputs
            {copy_vars}

            // Allocate device memory and prepare kernel args
            auto [kernel_args, device_outputs, output_bytes] = prepare_kernel_args({return_vars});

            // Run kernel on Ascend device
            const auto& stream = run_kernel(kernel_args);

            // Copy back results
            {copy_back}

            // Cleanup memory
            cleanup(device_outputs, stream);

            // update kernel inputs in cpu
            cpu_reference({return_vars_copy});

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
        pattern = re.compile(r'extern\s+"C"\s+__global__\s+\[aicore\\?\]\s+void\s+(\S+)\s*\((.*?)\)\s*', re.DOTALL)
        match = pattern.search(self.cce_code)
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
            f'{define_epsilon}\n'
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
        ''')

        defines_includes = (
            f'{includes}\n'
            f'{defines}\n'
            f'{predefined_functions}\n'
        )
    
        return defines_includes
        
    def construct(self, host_code: str, cce_code: str) -> str:

        self.cce_code = cce_code.replace('\\n', '\n')
        self.host_code = host_code.replace('\\n', '\n') # sometimes debugger will generate \\n instead of \n

        self._reorder_initialize_to_kernel_signature()

        init_function, return_vars_list, return_vars_types_list = self._check_init_function()
        reference_function = self._check_cpu_reference_function(return_vars_list)
        defines_includes = self._construct_defines_includes()
        prepare_kernel_args_function = self._construct_prepare_kernel_args_function()
        run_kernel_function = self._construct_run_kernel_function()
        cleanup_function = self._construct_cleanup_function()
        main_function = self._construct_main_function(return_vars_list, return_vars_types_list)

        constructed_host_code = (
            f'{defines_includes}\n'
            f'{init_function}\n'
            f'{reference_function}\n'
            f'{prepare_kernel_args_function}\n'
            f'{cleanup_function}\n'
            f'{run_kernel_function}\n'
            f'{main_function}'
        )

        return constructed_host_code
    
    @property
    def tool_call(self):
        @tool(name_or_callable='constructor', parse_docstring=True)
        def wrapped_tool_call(host_code: str, cce_code: str) -> str:
            """
            Cosntructs a host code to run cce kernels.
            
            Args:
                host_code: partial host code containing initialize and cpu_reference functions
                cce_code: cce kernel code
            """
            return self.construct(host_code, cce_code)

        return wrapped_tool_call
    

class CudaHostConstructorTool(BaseTool):
    def __init__(self,
                 kernel_path: str,
                 epsilon: float = 1e-1,
                 ):

        self.kernel_file_name = os.path.basename(kernel_path).split('.')[0]
        self.epsilon = epsilon

    def _extract_kernel_arg_name(self, arg: str) -> str:
        arg = re.sub(r'\s+', ' ', arg)  
        token = re.split(r':\s*[A-Za-z0-9_\.]*', arg.strip())[0]
        return token
    
    def _extract_initialize_function(self):
        language = Language(tree_sitter_python.language())
        code_bytes = bytes(self.host_code, "utf-8")
        tree = Parser(language).parse(code_bytes)
        query_text = b"""
        (
            function_definition
                (identifier) @function.name 
                (parameters) @function.parameters
                (
                    block
                        (return_statement) @function.returns 
                )
                (#eq? @function.name "initialize")
        ) @function
        """
        query = Query(language, query_text)
        cursor = QueryCursor(query)
        patterns = cursor.captures(tree.root_node)
        if not patterns:
            message = dedent('''
                            The host code is expected to contain a initialize function like:
                            def initialize():
                                /* function body to define variables and initialize inputs */
                                return /* variables to return */
                            ''')
            raise Exception(message)

        returns_node = patterns['function.returns'][0]
        function_node = patterns['function'][0]
        returns_list = []
        for child in returns_node.children:
            if child.type in ['expression_list', 'tuple']:
                for child2 in child.children:
                    if child2.type in ["call", "identifier"]:
                        returns_list += [code_bytes[child2.start_byte:child2.end_byte].decode()]
            elif child.type in ["call", "identifier"]:
                returns_list += [code_bytes[child.start_byte:child.end_byte].decode()]

        function_str = code_bytes[function_node.byte_range[0]:function_node.byte_range[1]].decode()

        return returns_list, returns_node.byte_range, function_str
    
    def _extract_reference_function(self):
        language = Language(tree_sitter_python.language())
        code_bytes = bytes(self.host_code, "utf-8")
        tree = Parser(language).parse(code_bytes)
        query_text = b"""
        (
            function_definition
                (identifier) @function.name 
                (parameters) @function.parameters
                (#eq? @function.name "cpu_reference")
        ) @function
        """
        query = Query(language, query_text)
        cursor = QueryCursor(query)
        patterns = cursor.captures(tree.root_node)
        if not patterns:
            message = dedent('''
                            The host code is expected to contain a cpu reference function like:
                            def cpu_reference(/* inputs in the same order as initialize() function return variables */):
                                /* function body to initialize outputs */                
                            ''')
            raise Exception(message)

        args_node = patterns['function.parameters'][0]
        function_node = patterns['function'][0] 
        args_list = []
        for child in args_node.children:
            if child.type == 'typed_parameter':
                for child2 in child.children:
                    if child2.type == "identifier":
                        args_list += [code_bytes[child2.start_byte:child2.end_byte].decode()]
            elif child.type == "identifier":
                args_list += [code_bytes[child.start_byte:child.end_byte].decode()]

        function_str = code_bytes[function_node.byte_range[0]:function_node.byte_range[1]].decode()

        return args_list, args_node.byte_range, function_str
    
    def _extract_kernel_function(self):
        language = Language(tree_sitter_python.language())
        code_bytes = bytes(self.triton_code, "utf-8")
        tree = Parser(language).parse(code_bytes)
        query_text = b"""
        (
            decorated_definition
                (decorator) @function.decorator
                (
                    function_definition
                        (identifier) @function.name 
                        (parameters) @function.parameters
                ) @function
                (#eq? @function.decorator "@triton.jit")
        )

        """
        query = Query(language, query_text)
        cursor = QueryCursor(query)
        patterns = cursor.captures(tree.root_node)
        if not patterns:
            raise Exception("Could not locate any triton function!")

        args_node = patterns['function.parameters'][0]
        function_name_node = patterns['function.name'][0]
        args_list = []
        for child in args_node.children:
            if child.type == 'typed_parameter':
                for child2 in child.children:
                    if child2.type == "identifier":
                        args_list += [code_bytes[child2.start_byte:child2.end_byte].decode()]
            elif child.type == "identifier":
                args_list += [code_bytes[child.start_byte:child.end_byte].decode()]

        return args_list, args_node.byte_range, function_name_node.text.decode() 

    def _check_cpu_reference_function(self, return_vars):
        input_args, args_byte_range, _ = self._extract_reference_function()

        new_vars = []
        missing = []
        for kn in return_vars:
            if kn in input_args:
                new_vars.append(kn)
            else:
                missing.append(kn)

        if missing:
            raise Exception(
                "The following return variables in initialize() function could not be found in input arguments of cpu_reference() function:"
                + ", ".join(missing)
            )
        if len(input_args) != len(return_vars):
            message = dedent(f'''
            Count mismatch: initialize function has {len(return_vars)} returned variables but cpu_reference has {len(input_args)} arguments.
            ''')
            raise Exception(message)

        # Reorder cpu_reference inputs
        new_vars_str = '(' + ', '.join(new_vars) + ')'
        code_bytes = bytes(self.host_code, "utf-8")
        rebuilt = bytes(new_vars_str, "utf-8")              
        rebuilt_bytes = code_bytes[:args_byte_range[0]] + rebuilt + code_bytes[args_byte_range[1]:]
        self.host_code = rebuilt_bytes.decode()
        _, _, reference_function = self._extract_reference_function()

        return reference_function

    def _check_init_function(self):
        init_returns, return_range, init_function = self._extract_initialize_function()
        kernel_args, _, _ = self._extract_kernel_function()

        new_vars = []
        missing = []
        for kn in kernel_args:
            if kn in init_returns:
                new_vars.append(kn)
            else:
                missing.append(kn)

        if missing:
            raise Exception(
                "The following kernel arguments were not found among initialize() return variables: "
                + ", ".join(missing)
            )

        # Ensure counts match exactly
        if len(kernel_args) != len(init_returns):
            raise Exception(
                f"Count mismatch: kernel has {len(kernel_args)} args but initialize() returns {len(init_returns)} values."
            )

        new_vars_str  = "return " + ", ".join(new_vars) + '\n'
        code_bytes = bytes(self.host_code, "utf-8")
        rebuilt = bytes(new_vars_str, "utf-8")              
        rebuilt_bytes = code_bytes[:return_range[0]] + rebuilt + code_bytes[return_range[1]:]
        self.host_code = rebuilt_bytes.decode()

        init_returns, _, init_function = self._extract_initialize_function()

        return init_function, init_returns

    def _construct_main_function(self, return_vars_list):
        _, _, kernel_name = self._extract_kernel_function()
        return_vars = ', '.join(return_vars_list)
        return_vars_copy_list = [f'{arg}_copy' for arg in return_vars_list]
        return_vars_copy = ', '.join(return_vars_copy_list)

        copy_vars = ""
        for arg in return_vars_list:
            copy_vars += dedent(f'''
                                {arg}_copy = make_copy({arg})''')
        copy_vars = '\n'.join([' ' * 12 + l for l in copy_vars.splitlines()]) 

        verifies = ""
        for arg in return_vars_list:
            verifies += dedent(f'''
                                if not verify({arg}, {arg}_copy):
                                    raise MisMatchError("Mismatch in {arg}!")''')
        verifies = '\n'.join([' ' * 12 + l for l in verifies.splitlines()])

        main_function = dedent(f'''
        def main():        
            # Initialize kernel inputs
            {return_vars} = initialize()

            # Create empty copy of kernel inputs
            {copy_vars}

            # Run kernel on cuda device
            run_kernel({return_vars})

            # update kernel inputs in cpu
            cpu_reference({return_vars_copy})

            torch.cuda.synchronize()

            # Verify results
            {verifies}

            print("✅ Everything matches!\\n")

        if __name__ == "__main__":
            main()
        ''')

        return main_function

    def _construct_imports(self):
        _, _, kernel_name = self._extract_kernel_function()
        kernel_import = f'from {self.kernel_file_name} import run_kernel'
        define_epsilon = f'EPSILON={self.epsilon}'
        includes = dedent(f'''
        import torch
        import triton
        import sys
        {kernel_import}
        ''')

        defines = f'{define_epsilon}\n'
        
        # Extract tester imports
        debugger_includes = re.findall(r'^\s*import\s+.+', self.host_code, re.MULTILINE)
        if debugger_includes:
            includes += '\n'.join([i.strip() for i in debugger_includes]) + '\n'

        # match = re.search(r'^\s*GRID_DIM\s*=\s*.+', self.host_code, re.MULTILINE)
        # if not match:
        #     message = dedent(f'''
        #         Could not find `GRID_DIM` in your host code! Please specify it as a global variable.  
        #         ''').strip()
        #     raise Exception(message)
        
        # defines += match.group(0) + '\n'

        predefined_functions = dedent(r'''
        class MisMatchError(AssertionError):
            pass
                                      
        def verify_tensors(output: torch.Tensor, expected: torch.Tensor):
            if output.shape != expected.shape:
                raise ValueError(f"Shape mismatch: {output.shape} vs {expected.shape}")
            
            diff = torch.abs(output - expected)
            tol_mask = diff <= EPSILON 
            mismatches = (~tol_mask).nonzero(as_tuple=False)
            
            if mismatches.numel() == 0:
                return True
            
            for idx in mismatches:
                i = tuple(idx.tolist())
                print(f"Mismatch at index {i}: output={output[i]}, expected={expected[i]}", file=sys.stderr)
                break
            
            return False

        def verify_scalars(output: int | float, expected: int | float):
            diff = output - expected
            match = diff <= EPSILON 
            
            if match:
                return True
            else:
                print(f"Mismatch: output={output}, expected={expected}", file=sys.stderr)
            
            return False

        def verify(output, expected):
            if isinstance(output, torch.Tensor):
                status = verify_tensors(output, expected)
            else:
                status = verify_scalars(output, expected)

            return status

        def make_copy(x):
            if isinstance(x, torch.Tensor):
                x_copy = x.clone()
            else:
                x_copy = x
            return x_copy
                                      
        ''')

        defines_includes = (
            f'{includes}\n'
            f'{defines}\n'
            f'{predefined_functions}\n'
        )
    
        return defines_includes
        
    def construct(self, host_code: str, triton_code: str) -> str:

        self.triton_code = triton_code.replace('\\n', '\n')
        self.host_code = host_code.replace('\\n', '\n') 
        init_function, return_vars_list = self._check_init_function()
        reference_function = self._check_cpu_reference_function(return_vars_list)
        defines_imports = self._construct_imports()
        main_function = self._construct_main_function(return_vars_list)

        constructed_host_code = (
            f'{defines_imports}\n'
            f'{init_function}\n'
            f'{reference_function}\n'
            f'{main_function}'
        )

        return constructed_host_code
    
    @property
    def tool_call(self):
        @tool(name_or_callable='constructor', parse_docstring=True)
        def wrapped_tool_call(host_code: str, cce_code: str) -> str:
            """
            Cosntructs a host code to run cce kernels.
            
            Args:
                host_code: partial host code containing initialize and cpu_reference functions
                cce_code: cce kernel code
            """
            return self.construct(host_code, cce_code)

        return wrapped_tool_call


if __name__ == "__main__":

    host_code = dedent('''
GRID_DIM=(1,)
def initialize():
    # Test parameters
    n_rows = 1024
    num_elements_per_row = 256
    BLOCK_SIZE = 16
    
    # Create input tensor
    input_tensor = torch.randn(n_rows, num_elements_per_row, device='cuda', dtype=torch.float32)
    
    # Create output tensor
    output_tensor = torch.zeros(n_rows, num_elements_per_row, device='cuda', dtype=torch.float32)
    
    return (input_ptr, output_ptr, input_row_stride, output_row_stride, n_rows, n_cols, BLOCK_SIZE, num_stages)

def cpu_reference(output_ptr, input_ptr, input_row_stride, output_row_stride, n_rows, n_cols, BLOCK_SIZE, num_stages):

    output_ptr[:] = torch.softmax(input_ptr, axis=1)
                       ''')
    cce_code = '''
import triton 
import triton.language as tl

@triton.jit
def softmax_kernel(output_ptr, input_ptr, input_row_stride, output_row_stride, n_rows, n_cols, BLOCK_SIZE: tl.constexpr,
                   num_stages: tl.constexpr):
    # starting row of the program
    row_start = tl.program_id(0)
    row_step = tl.num_programs(0)
    for row_idx in tl.range(row_start, n_rows, row_step, num_stages=num_stages):
        # The stride represents how much we need to increase the pointer to advance 1 row
        row_start_ptr = input_ptr + row_idx * input_row_stride
        # The block size is the next power of two greater than n_cols, so we can fit each
        # row in a single block
        col_offsets = tl.arange(0, BLOCK_SIZE)
        input_ptrs = row_start_ptr + col_offsets
        # Load the row into SRAM, using a mask since BLOCK_SIZE may be > than n_cols
        mask = col_offsets < n_cols
        row = tl.load(input_ptrs, mask=mask, other=-float('inf'))
        # Subtract maximum for numerical stability
        row_minus_max = row - tl.max(row, axis=0)
        # Note that exponentiation in Triton is fast but approximate (i.e., think __expf in CUDA)
        numerator = tl.exp(row_minus_max)
        denominator = tl.sum(numerator, axis=0)
        softmax_output = numerator / denominator
        # Write back output to DRAM
        output_row_start_ptr = output_ptr + row_idx * output_row_stride
        output_ptrs = output_row_start_ptr + col_offsets
        tl.store(output_ptrs, softmax_output, mask=mask)
    '''
    constructor = CudaHostConstructorTool(kernel_path='Triton_kernels/fused_softmax/fused_softmax_kernel.py', epsilon=1e-2)
    cosntructed_host_code = constructor.construct(host_code, cce_code)
    print(cosntructed_host_code)

    #TODO for variables passed as non-pointer in host e.g., uint16_t, we can't check if they are changed in host. The changes won't be reflected in host side. 
    #TODO copy output of initialize to another variables before passing them to  cpu_reference as they may change inside the kernel (float variables that we provide directly their address)