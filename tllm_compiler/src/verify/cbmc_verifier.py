import concurrent.futures
import os
import re
import shutil
import signal
import subprocess
import time
from pprint import pprint
from typing import Dict, List, Tuple
from utils.logger import Logger
from utils.misc import kill_processes
from utils.polybench_constants import (polybench_kernel_inputs, polybench_kernel_outputs,
                                          polybench_sizes_small, polybench_sizes_medium)

macros_func_defs = """
#include <assert.h>     // Needed for assert() calls

// ============== Debug prints (warnings) & CBCMC macros ==============

// Check data type (debug warning), and define CBMC non-deterministic value macros
#ifdef DATA_TYPE_IS_INT
    #warning "DATA_TYPE: int"
    #define CPROVER_INIT_NONDET_VALUE() nondet_int()
#endif
#ifdef DATA_TYPE_IS_FLOAT
    #warning "DATA_TYPE: float"
    #define CPROVER_INIT_NONDET_VALUE() nondet_float()  
#endif
#ifdef DATA_TYPE_IS_DOUBLE
    #warning "DATA_TYPE: double"
    #define CPROVER_INIT_NONDET_VALUE() nondet_double()  
#endif

// To set assumptions on the range of non-deterministic values
//# define CPROVER_ASSUME_RANGE(val) __CPROVER_assume((val) >= -10 && (val) <= 10)
#define CPROVER_ASSUME_RANGE(val)

// For INT data type, this macro is not defined in Polybench kernel headers. Why?
#ifndef SCALAR_VAL
    #define SCALAR_VAL(x) (x)
#endif

// CBMC non-deterministic value function declarations
double nondet_double();
float nondet_float();
int nondet_int();

// Need these to avoid CBMC no-body errors
void srand(unsigned int seed) { (void)seed; }
int rand(void) {return 2; }

// Define very approximate/ incorrect math functions for the integer data type case (for CBMC)
int sqrt_int(int x) { return x / 2;  /* Approximate srt(x) = x/2 */ }
int pow_int(int x, int y) { return (y == 0) ? 1 : ((y == 1) ? x : x * x);  /* Approximate x^0=1, x^1=x, x^n=x^2 */ }
int exp_int(int x) { return (x == 0) ? 1 : ((x == 1) ? 2 : ((x == 2) ? 7 : 20));  /* Approximate e^0=1, e^1=2, e^2=7, e^n=20 */ }
#ifdef DATA_TYPE_IS_INT
    #define SQRT_FUN(x) sqrt_int(x)
    #define EXP_FUN(x) exp_int(x)
    #define POW_FUN(x,y) pow_int(x,y)
#endif
// ==================================================
"""

class CBMCVerifier:
    def __init__(self, logger: Logger) -> None:
        self.logger = logger
        self.cbmc_command = 'cbmc'
        self.solver = '--cvc5'     # options: 'default', '--z3', '--cvc5' '--cprover-smt2'
        self.cbmc_timeout = 30  # secs
        self.flags = ['--no-standard-checks', '--unwinding-assertions']
        self.repetitions = 1
        self.max_workers = 1
        self.polybench_sizes = polybench_sizes_medium
        self.default_result = {
                'errors':  None,
                'error_occurred': False,
                'total_verifications': 0,
                'success_verifications': 0,
                'failed_verifications': 0,
                'time taken': 0,
                'num_loops': 0,  # Number of loops (must run cbmc file.c --show-loops)
                'status': False      # Default status is False, following LLM verifier
            }

        self.cbmc = shutil.which(self.cbmc_command)
        assert self.cbmc is not None, f"Cannot find path to cbmc command: {self.cbmc_command}"

    def verify(self, original_full_code: str, transformed_func: str, segment_start: int,
               segment_end: int, kernel_name: str, dataset_path: str, file_path: str, file_dir: str) -> Dict:
        # --------- Insert the transformed function after the original function ---------
        # Replace the function name 'kernel_xxx' with 'kernel_xxx_transformed'
        transformed_func = re.sub(r'(kernel_\w+)(?=\()', r'\1_transformed', transformed_func)
        transformed_full_code = (original_full_code[:segment_end] + '\n\n' + transformed_func + '\n\n' +
                                 original_full_code[segment_end:])

        # --------- Add CBMC instrumentation code to the transformed_file ---------
        instrumented_code = self.__add_cbmc_instrumentation(transformed_full_code, kernel_name)

        # -------- Write the instrumented code to a new file (for inputting to CBMC tool) ---------
        # Get process ID
        cbmc_filepath = file_dir + f'/cbmc_{kernel_name}_{os.getpid()}.c'
        with open(cbmc_filepath, 'w') as f:
            f.write(instrumented_code)
            self.logger.log(f'CBMCVerifier.verify(). Instrumented code written to {cbmc_filepath}')

        # --------- Run cbmc command multiple times with different seeds ---------
        data_sizes = self.polybench_sizes[kernel_name]
        data_size_macros = [item for var, size in data_sizes for item in ['-D', f'{var}={size}']]

        # Multiply all data sizes to get the unwinding number
        unwind_num = 1
        for _, size in data_sizes:
            if size > 0:
                unwind_num *= size
        unwind_num = unwind_num + 1  # +1 expected by CBMC

        # POLYBENCH_STACK_ARRAYS definition is very important. The CBMC instrumentation in this class only work for stack arrays (not heap arrays)
        macros = ['-D', 'POLYBENCH_STACK_ARRAYS', '-D', 'DATA_TYPE_IS_INT'] + data_size_macros
        includes = ['-I', f'{dataset_path}/utilities']
        solver = [self.solver] if self.solver != 'default' else []      # eg: ['z3']
        flags = self.flags + ['--function', 'main', '--unwind', f'{unwind_num}']
        search_flags = []       # ['--paths', 'lifo']
        cbmc_cmd = [self.cbmc_command, cbmc_filepath] + flags + search_flags + includes +  macros + solver
        # cbmc_cmd = [self.cbmc_command, cbmc_filepath, '--show-loops'] + includes + macros

        results = self.run_single_iteration(cbmc_cmd, 0)
        os.remove(cbmc_filepath)  # Remove the temporary cbmc source file
        return results

    def __add_cbmc_instrumentation(self, code: str, kernel_name: str) -> str:
        # -------- Add macros & declarations, just above init_array() definition (after all includes) --------
        init_start_pos = code.find('/* Array initialization. */')  # Returns -1 if not found
        assert init_start_pos != -1, f'Substring "/* Array initialization. */" not found in the code.'

        data_sizes = self.polybench_sizes[kernel_name]
        max_var, max_val = max(data_sizes, key=lambda x: x[1])
        dataset_size_macro = f"""
        // Check dataset sizes (debug)
        #ifdef {max_var}
            #if {max_var} < 9
                #warning "Using small datasets (N < 9) as expected"
            #endif
        #endif
        """

        macro_defs = macros_func_defs + '\n' + dataset_size_macro
        instrumented_code = code[:init_start_pos] + '\n\n' + macro_defs + '\n\n' + code[init_start_pos:]

        # ----------------- Modify main() function (add CBMC instrumentation code) -----------------
        main_start, main_end, main_func = self.__extract_c_function(instrumented_code, 'main')
        modified_main = main_func
        modified_main = self.__modify_main_func(modified_main, kernel_name)
        # Replace the original main() function with above modified version
        instrumented_code = instrumented_code[:main_start] + '\n\n' + modified_main + '\n\n' + instrumented_code[main_end:]

        # inst_code_print = instrumented_code
        inst_code_print = '\n'.join(f'{i + 1}: {line}' for i, line in enumerate(instrumented_code.split('\n')))     # With line numbers
        self.logger.log(f'CBMCVerifier.__add_cbmc_instrumentation(). '
                        f'{"*" * 30} Code after instrumenting {"*" * 30}\n{inst_code_print}\n{"*" * 70}')

        return instrumented_code

    def run_single_iteration(self, cbmc_cmd: List[str], iteration: int) -> Dict:
        cmd = cbmc_cmd.copy()
        try:
            # Create a new process group
            process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, preexec_fn=os.setsid)
            stdout, stderr = process.communicate(timeout=self.cbmc_timeout)
            result = self.__parse_report(stdout, stderr)
            return result
        except subprocess.TimeoutExpired:
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)  # Kill the entire process group immediately
            process.wait()
            result = dict(self.default_result)
            result['errors'] = [f'TIMEOUT-{self.cbmc_timeout}']
            result['error_occurred'] = True
            return result
        except Exception as e:
            print(f"Iteration {iteration + 1}/{self.repetitions}. Error running cbmc.\n\tError: {e}")
            return None

    def __parse_report(self, report: str, stderr: str) -> Dict:
        self.logger.log(f'\n{"*" * 30} CBMC output [stdout] {"*" * 30}\n{report}\n{"*" * 70}')
        self.logger.log(f'\n{"*" * 30} CBMC output [stderr] {"*" * 30}\n{stderr}\n{"*" * 70}')

        if not report:
            return self.default_result

        # Initialize variables
        errors = []
        total_verifications = 0
        failed_verifications = 0
        success_verifications = 0
        status = False

        # Process stderr lines
        err_lines = stderr.split('\n')  # Split the output into lines
        for line in err_lines:
            if "ERROR" in line and line not in errors:
                errors.append(line.strip())

        # If there are errors, return them immediately
        if errors:
            return {
                'errors': errors,
                'error_occurred': True,
                'total_verifications': 0,
                'success_verifications': 0,
                'failed_verifications': 0,
                'num_loops': 0,  # Number of loops (must run cbmc file.c --show-loops)
                'status': False,
            }

        # Process stdout lines
        lines = report.split('\n')  # Split the output into lines
        for line in lines:
            # Check for verification summary line
            ver_match = re.match(r'\*\* (\d+) of (\d+) failed \((\d+) iterations\)', line)
            if ver_match:
                failed_verifications = int(ver_match.group(1))
                total_verifications = int(ver_match.group(2))
                # iterations = int(ver_match.group(3))  # Not requested but captured

            # Check for assertion results
            if "main.assertion" in line:
                if "SUCCESS" in line:
                    success_verifications += 1
                elif "FAILURE" in line:
                    failed_verifications += 1

            # Check for verification decision
            if line.startswith("VERIFICATION "):
                decision = line.split()[1]  # "FAILED" or "SUCCESSFUL"
                status = True if decision == "SUCCESSFUL" else False    # map "SUCCESSFUL" to True and "FAILED" to False

        # Calculate success verifications if not explicitly counted (some CBMC versions)
        if success_verifications == 0 and total_verifications > 0 and failed_verifications > 0:
            success_verifications = total_verifications - failed_verifications

        return {
            'errors': errors,
            'error_occurred': False,
            'total_verifications': total_verifications,
            'success_verifications': success_verifications,
            'failed_verifications': failed_verifications,
            'num_loops': 0,  # Number of loops (must run cbmc file.c --show-loops)
            'status': status
        }

    def __extract_c_function(self, code: str, name: str) -> Tuple[int, int, str]:
        # Pattern to find the function declaration and opening brace
        m = re.search(r'(?:[\w\*]+\s+)+' + re.escape(name) + r'\s*\([^)]*\)\s*{', code)
        assert m, f"Function '{name}' not found in the code."
        if not m: return -1, -1, None  # Return None and -1 positions if function not found
        start_pos = m.start()  # This correctly captures the start of the function declaration
        # Find the end by tracking braces
        end_pos = m.end() - 1  # Position of the opening brace
        b = 1  # We've already found one opening brace
        while b > 0 and end_pos < len(code):
            end_pos += 1
            if end_pos < len(code):
                if code[end_pos] == '{': b += 1
                elif code[end_pos] == '}': b -= 1

        assert b == 0, f"Unbalanced braces in function '{name}'."
        if b > 0: return -1, -1, None  # Unbalanced braces
        return start_pos, end_pos + 1, code[start_pos:end_pos + 1]

    def __modify_main_func(self, main_func: str, kernel_name: str) -> str:
        def remove_lines_with_substring(code_string, substring):
            lines = code_string.splitlines()
            filtered_lines = [line for line in lines if substring not in line]
            return '\n'.join(filtered_lines)

        modified_main = main_func
        modified_main = remove_lines_with_substring(modified_main, 'Start timer')
        modified_main = remove_lines_with_substring(modified_main, 'polybench_start_instruments')
        modified_main = remove_lines_with_substring(modified_main, 'Stop and print timer')
        modified_main = remove_lines_with_substring(modified_main, 'polybench_stop_instruments')
        modified_main = remove_lines_with_substring(modified_main, 'polybench_print_instruments')
        modified_main = self.__modify_arrays(modified_main, kernel_name)
        return modified_main

    def __modify_arrays(self, main_func: str, kernel_name: str) -> str:
        def find_array_dimensions(code: str) -> Dict[str, Tuple]:
            array_dimensions = {}
            declarations = []

            # Find all POLYBENCH array declarations
            pattern = r'POLYBENCH_(\d)D_ARRAY_DECL\s*\(\s*([^,]+)\s*,\s*([^,]+)\s*,(.*?)\s*\);'
            for match in re.finditer(pattern, code):
                dim, var_name, data_type, dim_args = match.groups()
                dim = int(dim)
                clean_args = [arg.strip() for arg in dim_args.split(',') if arg.strip()]
                dimension_vars = tuple(clean_args[:dim])
                array_dimensions[var_name] = dimension_vars
                declarations.append((match.start(), match.end()))

            assert len(array_dimensions) > 0, f"No POLYBENCH array declarations found in the code."
            return array_dimensions

        def add_cmbc_non_det_initializations(code: str, kernel_name: str) -> str:
            array_dimensions = find_array_dimensions(code)
            # self.logger.log(f'ZZZZZZZZZZZZZZZZ array_dimensions: \n{array_dimensions}\nZZZZZZZZZZZZZZZZ')
            input_variables = polybench_kernel_inputs[kernel_name]
            # input_variables = [input_variables[0]]      # For now we take only one (the first input var for CBMC's search), ToDo: take all
            init_code = "\n\n  /* CBMC code: Initialize arrays with non-deterministic values */\n"

            for input_var in input_variables:
                assert input_var in array_dimensions, f"Input variable {input_var} not found in array dimensions ({kernel_name})."
                dims = array_dimensions[input_var]

                # Generate nested for loops
                loops = ""
                for i, dim in enumerate(dims, 1):
                    indent = "  " * i
                    loops += f"{indent}for (int it{i} = 0; it{i} < {dim}; it{i}++)\n"
                loops += f"{indent}{{\n"  # Add opening brace for the innermost loop
                # Generate array access and assignment
                indent = "  " * (len(dims) + 1)
                array_access = "][".join(f"it{i}" for i in range(1, len(dims) + 1))
                assignment = f"{indent}{input_var}[{array_access}] = CPROVER_INIT_NONDET_VALUE();\n"
                assume_range = f"{indent}CPROVER_ASSUME_RANGE({input_var}[{array_access}]);\n"
                # assume_range = f"{indent}__CPROVER_assume({input_var}[{array_access}] >= -10 && {input_var}[{array_access}] <= 10);\n"
                assume_range += f"{indent}}}\n"  # Close brace for the innermost loop
                # Combine everything
                init_code += f"\n  // Initialize {input_var} with non-deterministic values\n"
                init_code += loops + assignment + assume_range

            init_code += "\n  /* -------- CBMC array initialization complete -------- */\n"

            # Find insertion point (after init_array call)
            insert_pos = code.find(');', code.find('init_array')) + 2

            # Insert the initialization code right after the last array declaration
            modified_code = code[:insert_pos] + init_code + code[insert_pos:]
            return modified_code

        # First modification: Add new array declarations with _new suffix
        def add_new_array_declarations(code: str) -> str:
            # Pattern to match all POLYBENCH_*_ARRAY_DECL declarations (capture the macro name and variable name separately)
            pattern = r'(POLYBENCH_\dD_ARRAY_DECL)\(([^,]+),([^;]+;)'
            array_decls = re.findall(pattern, code)     # list of (macro, var_name) tuples

            if not array_decls:
                return code

            # Generate new declarations with _new suffix
            new_decls = []
            for macro, var_name, rest in array_decls:
                # Create new declaration with _new suffix on variable name only
                new_decl = f"{macro}({var_name}_new,{rest}"
                new_decls.append(new_decl)

            # Find insertion point (after last array declaration)
            # We need to find the original full declaration
            last_macro, last_var, last_rest = array_decls[-1]
            last_full_decl = f"{last_macro}({last_var},{last_rest}"
            insert_pos = code.find(last_full_decl) + len(last_full_decl)

            # Build the new code section to insert
            new_code_section = '\n\n  /* CBMC code: Declare a new set of variables for transformed kernel call */'
            new_code_section += '\n' + '\n'.join(['  ' + decl for decl in new_decls])

            # Insert the new declarations
            modified_code = code[:insert_pos] + new_code_section + code[insert_pos:]
            return modified_code

        # Second modification: Add __CPROVER_array_copy statements
        def add_array_copy_statements(code: str) -> str:
            # Pattern to match original POLYBENCH_*_ARRAY_DECL declarations
            # Negative lookahead to exclude any declarations containing "_new"
            pattern = r'POLYBENCH_\dD_ARRAY_DECL\((?!.*_new)([^,]+),'
            array_names = re.findall(pattern, code)

            if not array_names:
                return code

            # Find insertion point (after CBMC array initializations)
            insert_pos = code.find('*/', code.find('CBMC array initialization complete')) + 2

            # Build the new code section to insert
            new_code_section = '\n\n  /* CBMC code: Make copies of original arrays */'
            copy_stmts = [f'  __CPROVER_array_copy({name}_new, {name});' for name in array_names]
            new_code_section += '\n' + '\n'.join(copy_stmts)

            # Insert the copy statements
            modified_code = code[:insert_pos] + new_code_section + code[insert_pos:]
            return modified_code

        # Third modification: Add transformed kernel call
        def add_transformed_kernel_call(code: str) -> str:
            # Find the original kernel call
            kernel_start = code.find('kernel_')
            if kernel_start == -1:
                return code

            # Find the full kernel call
            kernel_end = code.find(');', kernel_start) + 2
            original_kernel_call = code[kernel_start:kernel_end]

            # Create transformed kernel call with correct naming
            # First extract the base kernel name (e.g., "kernel_2mm")
            kernel_name_match = re.search(r'(kernel_\w+)', original_kernel_call)
            if not kernel_name_match:
                return code

            kernel_base_name = kernel_name_match.group(1)
            transformed_call = original_kernel_call.replace(
                kernel_base_name,
                f"{kernel_base_name}_transformed"
            )

            # Replace array references with _new versions
            pattern = r'POLYBENCH_ARRAY\(([^)]+)\)'
            array_refs = re.findall(pattern, original_kernel_call)
            for array in array_refs:
                transformed_call = transformed_call.replace(
                    f'POLYBENCH_ARRAY({array})',
                    f'POLYBENCH_ARRAY({array}_new)'
                )

            # Find insertion point (after original kernel call)
            insert_pos = kernel_end

            # Build the new code section to insert
            new_code_section = '\n\n  /* CBMC code: Run the transformed kernel */'
            new_code_section += '\n  ' + transformed_call

            # Insert the transformed call
            modified_code = code[:insert_pos] + new_code_section + code[insert_pos:]
            return modified_code

        def add_cmbc_assertions(code: str, kernel_name: str) -> str:
            array_dimensions = find_array_dimensions(code)

            output_variables = polybench_kernel_outputs[kernel_name]
            # output_variables = [output_variables[0]]  # For now take only one output var. ToDo: take all

            new_assertions_code = '\n\n  /* CBMC code: Assertions on output variables */\n'
            for output_var in output_variables:
                dims = array_dimensions[output_var]

                # Generate nested for loops
                loops = ""
                for i, dim in enumerate(dims, 1):
                    indent = "  " * i  # Adjust indentation for first loop
                    loops += f"{indent}for (int it{i} = 0; it{i} < {dim}; it{i}++)\n"

                # Generate assertion for each array element
                indent = "  " * (len(dims) + 1)
                array_access = "][".join(f"it{i}" for i in range(1, len(dims) + 1))
                assertion = f"{indent}assert({output_var}_new[{array_access}] == {output_var}[{array_access}]);\n"

                # Combine everything with proper line breaks
                new_assertions_code += loops + assertion

            # Find the insert position
            coded_kernel_name = kernel_name.replace('-', '_')
            kernel_call_start = code.find(f'kernel_{coded_kernel_name}_transformed')  # Find the transformed kernel call
            assert kernel_call_start != -1, f"Transformed kernel {coded_kernel_name} call not found in the code."
            # Find the end of the kernel call (semicolon of the closing parenthesis)
            insert_pos = code.find(');', kernel_call_start) + 2

            # Insert the assertions right after the kernel call
            modified_code = code[:insert_pos] + new_assertions_code + code[insert_pos:]
            return modified_code

        # Fourth modification: Add free statements for new arrays
        def add_new_array_free_statements(code: str) -> str:
            # Pattern to match all POLYBENCH_*_ARRAY_DECL declarations
            # Negative lookahead to exclude any declarations containing "_new"
            pattern = r'POLYBENCH_\dD_ARRAY_DECL\((?!.*_new)([^,]+),'
            array_names = re.findall(pattern, code)

            if not array_names:
                return code

            # Find insertion point (before the return statement)
            return_pos = code.rfind('return')
            if return_pos == -1:
                return_pos = len(code)

            # Find last POLYBENCH_FREE_ARRAY statement
            last_free = code.rfind('POLYBENCH_FREE_ARRAY')
            if last_free != -1:
                last_free = code.find(';', last_free) + 1
                insert_pos = last_free
            else:
                insert_pos = return_pos

            # Build the new code section to insert
            new_code_section = '\n\n  /* CBMC code: Clean up new arrays */'
            free_stmts = [f'  POLYBENCH_FREE_ARRAY({name}_new);' for name in array_names]
            new_code_section += '\n' + '\n'.join(free_stmts)

            # Insert the free statements
            modified_code = code[:insert_pos] + new_code_section + '\n' + code[insert_pos:]
            return modified_code

        # Apply modifications sequentially
        modified_code = main_func
        modified_code = add_cmbc_non_det_initializations(modified_code, kernel_name)
        modified_code = add_new_array_declarations(modified_code)
        modified_code = add_array_copy_statements(modified_code)
        modified_code = add_transformed_kernel_call(modified_code)
        modified_code = add_cmbc_assertions(modified_code, kernel_name)
        modified_code = add_new_array_free_statements(modified_code)

        return modified_code

    def __append_transform_to_polybench_source_file(self, original_full_code: str, transformed_func: str, segment_start: int,
                                                    segment_end: int, kernel_name: str, file_path: str) -> str:
        code_kernel_name = kernel_name.replace('-', '_')
        assert code_kernel_name in original_full_code, (f'Kernel name {code_kernel_name} not found in the '
                                                              f'original code below:\n{original_full_code}')

        # Replace the function name 'kernel_xxx' with 'kernel_xxx_transformed'
        transformed_func = re.sub(r'(kernel_\w+)(?=\()', r'\1_transformed', transformed_func)
        transformed_full_code = (original_full_code[:segment_end] + '\n\n' + transformed_func + '\n\n' +
                                 original_full_code[segment_end:])

        # Get process ID
        pid = os.getpid()
        transformed_file = file_path.replace('.c', f'cbmc_{kernel_name}_{pid}.c')

        with open(transformed_file, 'w') as f:
            f.write(transformed_full_code)

        return transformed_file
