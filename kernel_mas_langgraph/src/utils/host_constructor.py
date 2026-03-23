import tree_sitter_cpp
import tree_sitter_python
from tree_sitter import Parser, Query, QueryCursor, Language
import re
from textwrap import dedent
import os
from kernel_mas_langgraph.src.utils import get_logger, KernelParseError


logger = get_logger(__name__, enable_console=True)


def parse_triton_kernel(code: str):
    language = Language(tree_sitter_python.language())
    code_bytes = bytes(code, "utf-8")
    tree = Parser(language).parse(code_bytes)
    query_text = b"""
    (
        decorated_definition
            (decorator) @function.decorator
            (
                function_definition
                    (identifier) @function.name
                    (parameters) @function.parameters
            )
            (#eq? @function.decorator "@triton.jit")
    ) @function

    """
    query = Query(language, query_text)
    cursor = QueryCursor(query)
    patterns = cursor.captures(tree.root_node)
    if not patterns or len(patterns['function.parameters']) != 1:
        message = "Found zero or more than one jitted kernel!"
        raise KernelParseError(message)

    function_name = patterns['function.name'][0].text.decode()
    function = patterns['function'][0].text.decode()
    args_node = patterns['function.parameters'][0]
    triton_kernel_args_list = []
    previous_const_expre = False
    for child in args_node.children:
        is_constexpr = False
        is_nonconst_expr = False
        if child.type == "identifier":
            is_nonconst_expr = True
        if child.type == "typed_parameter":
            var_type = list(filter(lambda x: x.type == 'type', child.children))[0]
            if var_type.text.decode() == 'tl.constexpr':
                is_constexpr = True
            else:
                is_nonconst_expr = True
        if previous_const_expre and is_nonconst_expr:
            raise KernelParseError(
                "All tl.constexpr variables must be after non tl.constepxr variables!")
        if is_constexpr:
            previous_const_expre = True
        if child.type == 'typed_parameter':
            for child2 in child.children:
                if child2.type == "identifier":
                    triton_kernel_args_list += [child2.text.decode()]
        elif child.type == "identifier":
            triton_kernel_args_list += [child.text.decode()]

    return function, function_name, triton_kernel_args_list, args_node


def parse_cce_kernel(code: str):
    language = Language(tree_sitter_cpp.language())
    code_bytes = bytes(code, "utf-8")
    tree = Parser(language).parse(code_bytes)
    query_text = b"""
    (
        translation_unit
            (linkage_specification) @function.linkage
            (
                function_definition
                    (primitive_type) @function.return_type
                    (
                        function_declarator
                            (identifier) @function.name
                            (parameter_list) @function.parameters
                    ) @function.declarator
            )
            (#eq? @function.linkage "extern \\\"C\\\" __global__ \\[aicore\\]")
    ) @function
    """
    query = Query(language, query_text)
    cursor = QueryCursor(query)
    patterns = cursor.captures(tree.root_node)
    if not patterns or len(patterns['function.parameters']) != 1:
        message = "Found zero or more than one entry kernel cce code!"
        raise KernelParseError(message)

    function_name = patterns['function.name'][0].text.decode()
    function = patterns['function'][0].text.decode()
    args_node = patterns['function.parameters'][0]
    cce_kernel_args_list = []
    for child in args_node.children:
        if child.type == 'parameter_declaration':
            for cc in child.children:
                if cc.type == 'identifier':
                    cce_kernel_args_list += [cc.text.decode()]
                elif cc.type == 'pointer_declarator':
                    identifier_node = list(
                        filter(
                            lambda x: x.type == 'identifier',
                            cc.children))[0]
                    cce_kernel_args_list += [identifier_node.text.decode()]

    return function, function_name, cce_kernel_args_list


def parse_helion_kernel(code: str):
    language = Language(tree_sitter_python.language())
    code_bytes = bytes(code, "utf-8")
    tree = Parser(language).parse(code_bytes)
    query_text = b"""
    (
        decorated_definition
            (
                decorator
                    (
                        call
                            (attribute) @function.decorator.call.attribute
                            (argument_list) @function.decorator.call.argument_list
                    ) @function.decorator.call

            ) @function.decorator
            (#eq? @function.decorator.call.attribute "helion.kernel")
            (
                function_definition
                    (identifier) @function.name
                    (parameters) @function.parameters
            ) @function
    ) @decorated_definition

    """
    query = Query(language, query_text)
    cursor = QueryCursor(query)
    patterns = cursor.captures(tree.root_node)
    if not patterns or len(patterns['function.parameters']) != 1:
        message = dedent('''
                        Found zero or more than one helion kernel!
                        Make sure to decorate your helion kernels with @helion.kernel(config=helion.Config(...)).
                        ''')
        raise KernelParseError(message)

    decorator_args_node = patterns['function.decorator.call.argument_list'][0]
    for c in decorator_args_node.children:
        if c.type == 'keyword_argument':
            karg_identifier = list(
                filter(lambda x: x.type == 'identifier', c.children))[0]
            if karg_identifier.text.decode() == "configs":
                raise KernelParseError(
                    "You are not allowed to pass a list of configs in the @helion.kernel() decorator!")
            elif karg_identifier.text.decode() == "config":
                break
    else:
        raise KernelParseError(
            "Could not find keyword argument config in the @helion.kernel() decorator!")

    function_name = patterns['function.name'][0].text.decode()
    function = patterns['function'][0].text.decode()
    decorator_call_argument_list_node = patterns['function.decorator.call.argument_list'][0]
    args_node = patterns['function.parameters'][0]
    helion_kernel_args_list = []
    previous_const_expre = False
    for child in args_node.children:
        is_constexpr = False
        is_nonconst_expr = False
        if child.type == "identifier":
            is_nonconst_expr = True
        if child.type == "typed_parameter":
            var_type = list(filter(lambda x: x.type == 'type', child.children))[0]
            if var_type.text.decode() == 'hl.constexpr':
                is_constexpr = True
            else:
                is_nonconst_expr = True
        if previous_const_expre and is_nonconst_expr:
            raise KernelParseError(
                "All hl.constexpr variables must be after non hl.constepxr variables!")
        if is_constexpr:
            previous_const_expre = True
        if child.type == 'typed_parameter':
            for child2 in child.children:
                if child2.type == "identifier":
                    helion_kernel_args_list += [child2.text.decode()]
        elif child.type == "identifier":
            helion_kernel_args_list += [child.text.decode()]

    return function, function_name, helion_kernel_args_list, args_node, decorator_call_argument_list_node


def extract_import_globals(code: str, language: str):
    if language == 'python':
        language = Language(tree_sitter_python.language())
        code_bytes = bytes(code, "utf-8")
        tree = Parser(language).parse(code_bytes)
        query_text = b"""
        (
            module
                (expression_statement) @globals
        )
        """
        query = Query(language, query_text)
        cursor = QueryCursor(query)
        patterns = cursor.captures(tree.root_node)
        globals = ""
        if patterns:
            globals = '\n'.join([i.text.decode() for i in patterns['globals']])

        query_text = b"""
        (import_statement) @imports
        """
        query = Query(language, query_text)
        cursor = QueryCursor(query)
        patterns = cursor.captures(tree.root_node)
        imports = ""
        if patterns:
            imports = '\n'.join([i.text.decode() for i in patterns['imports']])

        query_text = b"""
        (import_from_statement) @import_froms
        """
        query = Query(language, query_text)
        cursor = QueryCursor(query)
        patterns = cursor.captures(tree.root_node)
        import_froms = ""
        if patterns:
            import_froms = '\n'.join([i.text.decode()
                                     for i in patterns['import_froms']])
        import_globals = (
            f'{imports}\n'
            f'{import_froms}\n'
            f'{globals}\n'
        )
    elif language == 'cpp':
        language = Language(tree_sitter_cpp.language())
        code_bytes = bytes(code, "utf-8")
        tree = Parser(language).parse(code_bytes)
        query_text = b"""
        (preproc_include) @includes
        """
        query = Query(language, query_text)
        cursor = QueryCursor(query)
        patterns = cursor.captures(tree.root_node)
        includes = ""
        if patterns:
            includes = '\n'.join([i.text.decode()
                                 for i in patterns['includes']])
        query_text = b"""
        (preproc_def) @defines
        """
        query = Query(language, query_text)
        cursor = QueryCursor(query)
        patterns = cursor.captures(tree.root_node)
        defines = ""
        if not patterns:
            message = ("Could not find `grid_dim` in your host code! "
                       "Please specify it using #define.")
            raise Exception(message)
        defines = '\n'.join([i.text.decode() for i in patterns['defines']])
        grid_dim_define = list(filter(lambda x: any([child.type == 'identifier' and child.text.decode(
        ) == 'grid_dim' for child in x.children]), patterns['defines']))
        if not grid_dim_define:
            message = ("Could not find `grid_dim` in your host code! "
                       "Please specify it using #define.")
            raise Exception(message)

        import_globals = (
            f'{includes}\n'
            f'{defines}\n'
        )
    else:
        raise ValueError(f"Unknown language value: {language}!")

    return import_globals


class AscendHostConstructorTool:
    def __init__(self,
                 kernel_path: str,
                 epsilon: float = 1e-1,
                 agent_use: bool = True,
                 ):

        self.kernel_file_name = os.path.basename(kernel_path).split('.')[0]
        self.kernel_path = kernel_path
        self.epsilon = epsilon
        self.agent_use = agent_use

    def _normalize_name(self, name: str) -> str:
        # Lowercase, strip whitespace and common adornments like *, &, .data(),
        # etc.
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

    def _extract_kernel_arg_name(self, arg: str) -> str:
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

    def _parse_readIOFiles_function(self):
        language = Language(tree_sitter_cpp.language())
        code_bytes = bytes(self.minimal_host_code, "utf-8")
        tree = Parser(language).parse(code_bytes)
        query_text = b"""
            (
                function_definition
                    (
                        qualified_identifier
                            (
                                template_type
                                    (template_argument_list) @function.return_types
                            ) @qualified_identifier.template_type
                    ) @function.qualified_identifier
                    (
                        function_declarator
                            (identifier) @function.name
                            (parameter_list) @function.parameters
                    ) @function.declarator
                    (
                        compound_statement
                            (
                                return_statement
                                    (
                                        call_expression
                                            (argument_list) @function.return_vars
                                    ) @return_statement.call_expression
                            ) @compound_statement.return_statement
                    ) @function.compound_statement
                    (#eq? @function.name "readIOFiles")
                    (#eq? @function.parameters "(bool read_inputs)")
            ) @function
        """
        query = Query(language, query_text)
        cursor = QueryCursor(query)
        patterns = cursor.captures(tree.root_node)
        if not patterns:
            message = dedent('''
            The host code is expected to contain a readIOFiles function like:
            std::tuple</* variable types to return */> readIOFiles(bool read_inputs) {

                /* function body to define variables and readIOFiles inputs */

                return std::make_tuple(/* variables to return */)
            }
            ''')
            raise Exception(message)

        init_function = patterns['function'][0].text.decode()
        return_vars_types_node = patterns['function.return_types'][0]
        return_vars_types_list = []
        for child in return_vars_types_node.children:
            if child.type == 'type_descriptor':
                return_vars_types_list += [child.text.decode()]

        return_vars_node = patterns['function.return_vars'][0]
        return_vars_list = []
        for child in return_vars_node.children:
            if child.type == 'identifier':
                return_vars_list += [child.text.decode()]

        if len(return_vars_list) != len(return_vars_types_list):
            message = (f"Number of return variables ({len(return_vars_list)}) "
                       f"does not match number of return types ({len(return_vars_types_list)})!")
            raise Exception(message)

        _, _, triton_kernel_args_list, _ = parse_triton_kernel(
            self.kernel_code)

        if len(triton_kernel_args_list) != len(return_vars_list):
            message = (f"The number of returned variables in readIOFiles function ({len(return_vars_list)}) "
                       f"does not match the number of arguments in the entry function "
                       f"of Triton kernel ({len(triton_kernel_args_list)})!")
            raise Exception(message)

        for i, (kernel_arg, return_var) in enumerate(
                zip(triton_kernel_args_list, return_vars_list)):
            if kernel_arg.lower() != return_var.lower():
                message = ("The returned variable name in readIOFiles function and "
                           f"Triton entry function argument name at index {i} do not match!")
                raise Exception(message)

        return init_function, return_vars_list, return_vars_types_list

    @staticmethod
    def parse_reference_function(
            host_code: str, return_vars_list: list[str] | None = None):
        language = Language(tree_sitter_cpp.language())
        code_bytes = bytes(host_code, "utf-8")
        tree = Parser(language).parse(code_bytes)
        query_text = b"""
            (
                function_definition
                    (primitive_type) @function.return_type
                    (
                        function_declarator
                            (identifier) @function.name
                            (parameter_list) @function.parameters
                    ) @function.declarator
                    (#eq? @function.name "cpu_reference")
                    (#eq? @function.return_type "void")
            ) @function
        """
        query = Query(language, query_text)
        cursor = QueryCursor(query)
        patterns = cursor.captures(tree.root_node)
        if not patterns:
            message = dedent('''
            The host code is expected to contain a cpu reference function like:
            void cpu_reference(/* inputs in the same order as initialize() function return variables */) {

                /* function body to initialize outputs */

            }
            ''')
            raise Exception(message)

        parameter_node = patterns['function.parameters'][0]
        reference_function_node = patterns['function'][0]
        reference_function = reference_function_node.text
        input_vars_types = []
        input_vars_names = []
        is_reference = []
        for child in parameter_node.children:
            if child.type == 'parameter_declaration':
                for cc in child.children:
                    if cc.type in ['qualified_identifier', 'primitive_type']:
                        input_vars_types += [cc.text.decode()]
                    elif cc.type == 'identifier':
                        input_vars_names += [cc.text.decode()]
                        is_reference += [False]
                    elif cc.type == 'reference_declarator':
                        identifier_node = list(
                            filter(
                                lambda x: x.type == 'identifier',
                                cc.children))[0]
                        input_vars_names += [identifier_node.text.decode()]
                        is_reference += [True]

        if return_vars_list:
            if len(input_vars_names) != len(return_vars_list):
                message = (f"The number of input variables in cpu_reference function ({len(input_vars_names) }) "
                           f"does not match the number of return variables "
                           f"in initialize function ({len(return_vars_list)})!")
                raise Exception(message)

            new_args = []
            for return_var in return_vars_list:
                try:
                    idx = input_vars_names.index(return_var)
                    if is_reference[idx]:
                        modified_arg_string = input_vars_types[idx] + \
                            '& ' + input_vars_names[idx]
                    else:
                        modified_arg_string = input_vars_types[idx] + \
                            ' ' + input_vars_names[idx]
                    new_args.append(modified_arg_string)
                except ValueError:
                    message = (f"The return variable {return_var} in initialize function could not "
                               "be found in input arguments of cpu_reference function!")
                    raise Exception(message)

            # Reorder cpu_reference inputs
            new_args_str = '(' + ', '.join(new_args) + ')'
            new_args_bytes = bytes(new_args_str, "utf-8")
            span_start_all, _ = reference_function_node.byte_range
            span_start_args, span_end_args = parameter_node.byte_range
            span_start_args -= span_start_all
            span_end_args -= span_start_all
            reference_function = reference_function[:span_start_args] + \
                new_args_bytes + reference_function[span_end_args:]

        return reference_function.decode()

    def _reorder_initialize_to_kernel_signature(self):
        pattern = re.compile(
            # groups 1,2,3: tuple< TYPES > cpu_reference() {
            r'(std::tuple<)([\s\S]*?)(>\s*initialize\s*\(\)\s*\{)'
            # group 4: body up to the return
            r'([\s\S]*?)'
            # groups 5,6,7: 'return make_tuple(' VARS ')...}'
            r'(return\s+std::make_tuple\s*\()([\s\S]*?)(\)\s*;\s*\})',
            re.DOTALL
        )
        m = pattern.search(self.minimal_host_code)
        if not m:
            raise Exception(
                "Could not locate initialize() with explicit std::tuple<...> and std::make_tuple(...).")

        types_str = m.group(2)
        body_before_return = m.group(4)
        vars_str = m.group(6)

        # Parse lists (robust to template commas)
        current_types = [s.strip()
                         for s in self._split_csv_preserving(types_str)]
        current_vars = [s.strip()
                        for s in self._split_csv_preserving(vars_str)]

        # Sanity check: your tool expects these to align
        if len(current_types) != len(current_vars):
            raise Exception(
                f"initialize() type/var count mismatch: {len(current_types)} types vs {len(current_vars)} values."
            )

        # 2) Parse kernel arg names in order
        pat = re.compile(
            r'extern\s+"C"\s+__global__\s+\[aicore\\?\]\s+void\s+(\S+)\s*\((.*?)\)\s*',
            re.DOTALL)
        km = pat.search(self.kernel_code)
        if not km:
            raise Exception("Entry function is missing from the cce code!")

        kernel_args_raw = [s.strip()
                           for s in self._split_csv_preserving(km.group(2))]
        kernel_arg_names = [self._extract_kernel_arg_name(
            s) for s in kernel_args_raw]
        kernel_norms = [self._normalize_name(n) for n in kernel_arg_names]

        # 3) Build var type map from current tuple (by position)
        var_norms = [self._normalize_name(v) for v in current_vars]
        var_to_type = {vn: ty for vn, ty in zip(var_norms, current_types)}
        var_norm_to_original = {vn: v for vn,
                                v in zip(var_norms, current_vars)}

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
                "The following kernel arguments were not found among initialize() return variables: " +
                ", ".join(missing))

        # Ensure counts match exactly
        if len(new_vars) != len(current_vars):
            raise Exception((f"Count mismatch: kernel has {len(kernel_arg_names)} args but "
                             f"initialize() returns {len(current_vars)} values."))

        # 5) Rebuild the function with reordered types and return tuple
        new_types_str = ", ".join(new_types)
        new_vars_str = ", ".join(new_vars)

        rebuilt = (
            # 'std::tuple<' + NEW_TYPES + '> cpu_reference(){'
            m.group(1) + new_types_str + m.group(3) +
            body_before_return +
            # 'return std::make_tuple(' + NEW_VARS + '); }'
            m.group(5) + new_vars_str + m.group(7)
        )

        # 6) Swap the old block for the new one (single replacement)
        self.minimal_host_code = self.minimal_host_code[:m.start(
        )] + rebuilt + self.minimal_host_code[m.end():]

    @staticmethod
    def parse_init_function(host_code: str, kernel_code: str | None = None):
        language = Language(tree_sitter_cpp.language())
        code_bytes = bytes(host_code, "utf-8")
        tree = Parser(language).parse(code_bytes)
        query_text = b"""
            (
                function_definition
                    (
                        qualified_identifier
                            (
                                template_type
                                    (template_argument_list) @function.return_types
                            ) @qualified_identifier.template_type
                    ) @function.qualified_identifier
                    (
                        function_declarator
                            (identifier) @function.name
                            (parameter_list) @function.parameters
                    ) @function.declarator
                    (
                        compound_statement
                            (
                                return_statement
                                    (
                                        call_expression
                                            (argument_list) @function.return_vars
                                    ) @return_statement.call_expression
                            ) @compound_statement.return_statement
                    ) @function.compound_statement
                    (#eq? @function.name "initialize")
                    (#eq? @function.parameters "()")
            ) @function
        """
        query = Query(language, query_text)
        cursor = QueryCursor(query)
        patterns = cursor.captures(tree.root_node)
        if not patterns:
            message = dedent('''
            The host code is expected to contain a initialize function like:
            std::tuple</* variable types to return */> initialize() {

                /* function body to define variables and initialize inputs */

                return std::make_tuple(/* variables to return */)
            }
            ''')
            raise Exception(message)

        init_function_node = patterns['function'][0]
        init_function = init_function_node.text
        return_vars_types_node = patterns['function.return_types'][0]
        return_vars_types_list = []
        for child in return_vars_types_node.children:
            if child.type == 'type_descriptor':
                return_vars_types_list += [child.text.decode()]

        return_vars_node = patterns['function.return_vars'][0]
        return_vars_list = []
        for child in return_vars_node.children:
            if child.type == 'identifier':
                return_vars_list += [child.text.decode()]

        if len(return_vars_list) != len(return_vars_types_list):
            raise Exception((f"initialize() type/var count mismatch: {len(return_vars_types_list)} "
                             f"types vs {len(return_vars_list)} values."))

        new_vars = []
        new_types = []
        if kernel_code:
            _, _, cce_kernel_args_list = parse_cce_kernel(kernel_code)
            if len(cce_kernel_args_list) != len(return_vars_list):
                message = (f"The number of returned variables in initialize ({len(return_vars_list)}) "
                           f"function does not match the number of arguments in the entry "
                           f"function of cce kernel ({len(cce_kernel_args_list)})!")
                raise Exception(message)

            var_to_type = {vn: ty for vn, ty in zip(
                return_vars_list, return_vars_types_list)}

            # Compute the permutation to match kernel order

            missing = []
            for kn in cce_kernel_args_list:
                if kn in var_to_type:
                    new_vars.append(kn)
                    new_types.append(var_to_type[kn])
                else:
                    missing.append(kn)

            if missing:
                raise Exception(
                    "The following kernel arguments were not found among initialize return variables: " +
                    ", ".join(missing))

            # Ensure counts match exactly
            if len(new_vars) != len(cce_kernel_args_list):
                raise Exception((f"Count mismatch: kernel has {len(cce_kernel_args_list)} args but "
                                 f"initialize() returns {len(new_vars)} values."))

            # Rebuild the function with reordered types and return tuple
            new_types_str = '<' + ", ".join(new_types) + '>'
            new_vars_str = '(' + ", ".join(new_vars) + ')'
            new_types_bytes = bytes(new_types_str, "utf-8")
            new_vars_bytes = bytes(new_vars_str, "utf-8")

            span_start_all, _ = init_function_node.byte_range
            span_start_args1, span_end_args1 = return_vars_types_node.byte_range
            span_start_args2, span_end_args2 = return_vars_node.byte_range
            span_start_args1 -= span_start_all
            span_end_args1 -= span_start_all
            span_start_args2 -= span_start_all
            span_end_args2 -= span_start_all
            init_function = init_function[:span_start_args1] + new_types_bytes + \
                init_function[span_end_args1:span_start_args2] + \
                new_vars_bytes + init_function[span_end_args2:]

        return init_function.decode(), new_vars, new_types

    def _construct_main_function(
            self, return_vars_list, return_vars_types_list):

        return_vars = ', '.join(return_vars_list)
        return_vars_copy_list = [f'{arg}_copy' for arg in return_vars_list]
        return_vars_copy = ', '.join(return_vars_copy_list)

        copy_vars = ""
        for arg in return_vars_list:
            copy_vars += dedent(f'''
                                auto {arg}_copy = {arg};''')
        copy_vars = '\n'.join([' ' * 12 + line for line in copy_vars.splitlines()])

        copy_back = dedent('''
        uint64_t vec_counter = 0;''')
        for arg, arg_type in zip(return_vars_list, return_vars_types_list):
            if 'std::vector' not in arg_type:
                continue
            copy_back += dedent(f'''
            copy_back({arg}, device_outputs, output_bytes, vec_counter);''')
        copy_back = '\n'.join([' ' * 12 + line for line in copy_back.splitlines()])

        verifies = ""
        for arg in return_vars_list:
            verifies += dedent(f'''
            fprintf(stderr, "Checking correctness for {arg}...\\n");
            if (verify({arg}_copy, {arg})) {{
                fprintf(stderr, "❌ Output mismatch.\\n");
                fprintf(stderr, "Checking correctness for {arg} failed!\\n");
                return 1;
            }}''')
        verifies = '\n'.join([' ' * 12 + line for line in verifies.splitlines()])

        if self.agent_use:
            init_str = f"auto [{return_vars}] = initialize();"
            reference_str = f"cpu_reference({return_vars_copy});"
        else:
            init_str = f"auto [{return_vars}] = readIOFiles(true);"
            reference_str = f"auto [{return_vars_copy}] = readIOFiles(false);"
            copy_vars = ''

        main_function = dedent(f'''
        int main(int argc, char** argv) {{
            // Initialize kernel inputs
            {init_str}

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
            {reference_str}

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
            CHECK(rtKernelLaunch((void*)funcHandle.get(),
                                 grid_dim,
                                 kernel_args.data(),
                                 kernel_args.size() * sizeof(void*),
                                 nullptr,
                                 stream));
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

    def _extract_kernel_name(self):
        if not self.agent_use:
            _, kernel_name, _, _ = parse_triton_kernel(self.kernel_code)
        else:
            _, kernel_name, _ = parse_cce_kernel(self.kernel_code)

        return kernel_name

    def _construct_defines_includes(self):
        kernel_name = self._extract_kernel_name()

        define_kernel_file = f'#define DAV_LIB_PATH "./{self.kernel_file_name}.o"'
        define_kernel_name = f'#define KERNEL_NAME "{kernel_name}"'
        define_epsilon = f'#define EPSILON {self.epsilon}' if self.agent_use else ''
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

        includes_defines = extract_import_globals(
            self.minimal_host_code, language='cpp')
        includes_defines += '\n' + includes + '\n'
        includes_defines += '\n' + defines + '\n'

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
                    fprintf(stderr,
                            "❌ NaN detected at index %zu: output=%.6f, expected=%.6f\n",
                            i,
                            static_cast<float>(output[i]),
                            static_cast<float>(expected[i]));
                    return 1;
                }

                float diff = fabsf(output[i] - expected[i]);
                if (diff > EPSILON) {
                    fprintf(stderr,
                            "❌ Mismatch at index %zu: output=%.6f, expected=%.6f\n",
                            i,
                            static_cast<float>(output[i]),
                            static_cast<float>(expected[i]));
                    return 1;
                }
            }
            return 0;
        }

        template <typename T>
        int verify(T expected, T output) {
            if (std::isnan(output) || std::isnan(expected)) {
                fprintf(stderr,
                        "❌ NaN detected: output=%.6f, expected=%.6f\n",
                        static_cast<float>(output),
                        static_cast<float>(expected));
                return 1;
            }

            float diff = fabsf(output - expected);
            if (diff > EPSILON) {
                fprintf(stderr,
                        "❌ Mismatch: output=%.6f, expected=%.6f\n",
                        static_cast<float>(output),
                        static_cast<float>(expected));
                return 1;
            }

            return 0;
        }

        template <typename T>
        void copy_back(std::vector<T>& host_arg,
                       std::vector<void*>& device_outputs,
                       std::vector<size_t>& output_bytes,
                       uint64_t& vec_counter) {
            CHECK(aclrtMemcpy(host_arg.data(), output_bytes[vec_counter],
                              device_outputs[vec_counter],
                              output_bytes[vec_counter],
                              ACL_MEMCPY_DEVICE_TO_HOST));
            vec_counter++;
        }
        ''')

        defines_includes = (
            f'{includes_defines}\n'
            f'{predefined_functions}\n'
        )

        return defines_includes

    def construct(self, minimal_host_code: str,
                  kernel_code: str = None) -> str:
        if not kernel_code:
            with open(self.kernel_path, 'r') as f:
                kernel_code = f.read()

        self.kernel_code = kernel_code.replace('\\n', '\n')
        # sometimes tester will generate \\n instead of \n
        self.minimal_host_code = minimal_host_code.replace('\\n', '\n')

        if not self.agent_use:
            readfile_function, return_vars_list, return_vars_types_list = self._parse_readIOFiles_function()
            init_reference = (
                f'{readfile_function}\n'
            )
        else:
            init_function, return_vars_list, return_vars_types_list = self.parse_init_function(
                self.minimal_host_code, self.kernel_code)
            reference_function = self.parse_reference_function(
                self.minimal_host_code, return_vars_list)
            init_reference = (
                f'{init_function}\n\n'
                f'{reference_function}\n'
            )

        defines_includes = self._construct_defines_includes()
        prepare_kernel_args_function = self._construct_prepare_kernel_args_function()
        run_kernel_function = self._construct_run_kernel_function()
        cleanup_function = self._construct_cleanup_function()
        main_function = self._construct_main_function(
            return_vars_list, return_vars_types_list)

        constructed_host_code = (
            f'{defines_includes}\n'
            f'{init_reference}\n'
            f'{prepare_kernel_args_function}\n'
            f'{cleanup_function}\n'
            f'{run_kernel_function}\n'
            f'{main_function}'
        )

        return constructed_host_code


class CudaHostConstructorTool:
    def __init__(self,
                 kernel_path: str,
                 epsilon: float = 1e-1,
                 ):

        self.kernel_file_name = os.path.basename(kernel_path).split('.')[0]
        self.epsilon = epsilon

    @staticmethod
    def parse_reference_function(
            host_code: str, return_vars: list[str] | None = None):
        language = Language(tree_sitter_python.language())
        code_bytes = bytes(host_code, "utf-8")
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
                            def cpu_reference(/* inputs in the same order as initialize function return variables */):
                                /* function body to initialize outputs */
                            ''')
            raise Exception(message)

        args_node = patterns['function.parameters'][0]
        function_node = patterns['function'][0]
        reference_function = function_node.text
        args_list = []
        for child in args_node.children:
            if child.type == 'typed_parameter':
                for child2 in child.children:
                    if child2.type == "identifier":
                        args_list += [code_bytes[child2.start_byte:child2.end_byte].decode()]
            elif child.type == "identifier":
                args_list += [code_bytes[child.start_byte:child.end_byte].decode()]

        if return_vars:
            new_vars = []
            missing = []
            for kn in return_vars:
                if kn in args_list:
                    new_vars.append(kn)
                else:
                    missing.append(kn)

            if missing:
                raise Exception(("The following return variables in initialize function could not be "
                                 "found in input arguments of cpu_reference function:" + ", ".join(missing)))
            if len(args_list) != len(return_vars):
                message = (f"Count mismatch: initialize function has {len(return_vars)} returned variables "
                           f"but cpu_reference has {len(args_list)} arguments.")
                raise Exception(message)

            # Reorder cpu_reference inputs
            new_vars_str = '(' + ', '.join(new_vars) + ')'
            new_vars_bytes = bytes(new_vars_str, "utf-8")
            span_start_all, _ = function_node.byte_range
            span_start_args, span_end_args = args_node.byte_range
            span_start_args -= span_start_all
            span_end_args -= span_start_all
            reference_function = reference_function[:span_start_args] + \
                new_vars_bytes + reference_function[span_end_args:]

        return reference_function.decode()

    @staticmethod
    def parse_init_function(host_code: str, kernel_code: str | None = None):
        language = Language(tree_sitter_python.language())
        code_bytes = bytes(host_code, "utf-8")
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
        init_function = function_node.text
        returns_list = []
        for child in returns_node.children:
            if child.type in ['expression_list', 'tuple']:
                for child2 in child.children:
                    if child2.type in ["call", "identifier"]:
                        returns_list += [code_bytes[child2.start_byte:child2.end_byte].decode()]
            elif child.type in ["call", "identifier"]:
                returns_list += [code_bytes[child.start_byte:child.end_byte].decode()]

        new_vars = []
        if kernel_code:
            _, _, kernel_args, _ = parse_triton_kernel(kernel_code)

            missing = []
            for kn in kernel_args:
                if kn in returns_list:
                    new_vars.append(kn)
                else:
                    missing.append(kn)

            if missing:
                raise Exception(
                    "The following kernel arguments were not found among initialize return variables: " +
                    ", ".join(missing))

            # Ensure counts match exactly
            if len(kernel_args) != len(returns_list):
                raise Exception((f"Count mismatch: kernel has {len(kernel_args)} args but initialize "
                                 f"returns {len(returns_list)} values."))

            new_vars_str = "return " + ", ".join(new_vars) + '\n'
            new_vars_bytes = bytes(new_vars_str, "utf-8")
            span_start_all, _ = function_node.byte_range
            span_start_args, span_end_args = returns_node.byte_range
            span_start_args -= span_start_all
            span_end_args -= span_start_all
            init_function = init_function[:span_start_args] + \
                new_vars_bytes + init_function[span_end_args:]

        return init_function.decode(), new_vars

    def _construct_main_function(self, return_vars_list):
        return_vars = ', '.join(return_vars_list)
        return_vars_copy_list = [f'{arg}_copy' for arg in return_vars_list]
        return_vars_copy = ', '.join(return_vars_copy_list)

        copy_vars = ""
        for arg in return_vars_list:
            copy_vars += dedent(f'''
                                {arg}_copy = make_copy({arg})''')
        copy_vars = '\n'.join([' ' * 12 + line for line in copy_vars.splitlines()])

        verifies = ""
        for arg in return_vars_list:
            verifies += dedent(f'''
                                if not verify({arg}, {arg}_copy):
                                    raise MisMatchError("Mismatch in {arg}!")''')
        verifies = '\n'.join([' ' * 12 + line for line in verifies.splitlines()])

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
        _, kernel_name, _, _ = parse_triton_kernel(self.kernel_code)
        kernel_import = f'from {self.kernel_file_name} import run_kernel'
        define_epsilon = f'EPSILON={self.epsilon}'
        includes = dedent(f'''
        import torch
        import triton
        import sys
        {kernel_import}
        ''')

        # Extract tester imports
        globals_imports = extract_import_globals(
            self.minimal_host_code, language='python')
        includes += '\n' + globals_imports + '\n'
        includes += '\n' + define_epsilon + '\n'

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
            f'{predefined_functions}\n'
        )

        return defines_includes

    def construct(self, minimal_host_code: str, kernel_code: str) -> str:

        self.kernel_code = kernel_code.replace('\\n', '\n')
        self.minimal_host_code = minimal_host_code.replace('\\n', '\n')
        init_function, return_vars_list = self.parse_init_function(
            self.minimal_host_code, self.kernel_code)
        reference_function = self.parse_reference_function(
            self.minimal_host_code, return_vars_list)
        defines_imports = self._construct_imports()
        main_function = self._construct_main_function(return_vars_list)

        constructed_host_code = (
            f'{defines_imports}\n'
            f'{init_function}\n'
            f'{reference_function}\n'
            f'{main_function}'
        )

        return constructed_host_code


if __name__ == "__main__":

    minimal_host_path = '/home/s00929845/Codes/t-llm-compiler/kernel_mas_langgraph/datasets/\
        flash_attention/flash_attention.cpp'
    kernel_path = '/home/s00929845/Codes/t-llm-compiler/kernel_mas_langgraph/datasets/\
        flash_attention/flash_attention_kernel.py'

    minimal_host_code = '''
#include <random>
#include <vector>
#include <cmath>
#define grid_dim 1


std::tuple<std::vector<float>, std::vector<float>, std::vector<float>, uint32_t, uint32_t> initialize()
{
    uint32_t BLOCK_M = 64;
    uint32_t BLOCK_HEADDIM = 64; // Based on typical usage patterns

    std::vector<float> acc_o(BLOCK_M * BLOCK_HEADDIM);
    std::vector<float> m_i(BLOCK_M);
    std::vector<float> lse_i(BLOCK_M);

    std::mt19937 rng(std::random_device{}());
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    // Initialize input_ptr with random values
    for (uint32_t i = 0; i < BLOCK_M; i++) {
        m_i[i] = dist(rng);
        lse_i[i] = dist(rng);
        for (uint64_t j = 0; j < BLOCK_HEADDIM; j++) {
            acc_o[i * BLOCK_HEADDIM + j] = dist(rng);
        }
    }

    return std::make_tuple(acc_o, m_i, lse_i, BLOCK_M, BLOCK_HEADDIM);
}
void cpu_reference(std::vector<float>& acc_o, std::vector<float>& m_i, std::vector<float>& lse_i, uint32_t BLOCK_M, \
uint32_t BLOCK_HEADDIM)
{
    for(int i = 0; i < BLOCK_M; i++) {
        for(int j = 0; j < BLOCK_HEADDIM; j++) {
            acc_o[i * BLOCK_HEADDIM + j] *= std::exp(m_i[i] - lse_i[i]);
        }
    }
}
'''
    kernel_code = '''
extern "C" __global__ [aicore] void partition_optimizer_manager_9(__gm__ DT* acc_o, __gm__ DT* m_i, __gm__ DT* lse_i, \
    uint64_t BLOCK_M, uint64_t BLOCK_HEADDIM) {
    set_atomic_none();

    // Allocate unified buffer memory pointers
    __ubuf__ DT* data_m = (__ubuf__ DT*)get_imm(0);
    __ubuf__ DT* data_lse = (__ubuf__ DT*)get_imm(1 * n_rows * sizeof(DT));
    __ubuf__ DT* data_temp = (__ubuf__ DT*)get_imm(2 * n_rows * sizeof(DT));
    __ubuf__ DT* data_out = (__ubuf__ DT*)get_imm(3 * n_rows * sizeof(DT));

    // Copy data from global memory to unified buffer
    copy_gm_to_ubuf(data_m, m_i, 0, 1, (n_rows * sizeof(DT) + 31) / 32, 0, 0);
    copy_gm_to_ubuf(data_lse, lse_i, 0, 1, (n_rows * sizeof(DT) + 31) / 32, 0, 0);
    copy_gm_to_ubuf(data_out, output_ptr, 0, 1, (n_rows * n_cols * sizeof(DT) + 31) / 32, 0, 0);

    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    __VEC_SCOPE__ {
        vector_bool pred_all = pset_b32(PAT_ALL);

        // Process each row
        uint16_t loop_count = (n_rows + VL_T - 1) / VL_T;

        for (uint16_t i = 0; i < loop_count; ++i) {
            uint32_t elements_to_process = min((uint32_t)VL_T, (uint32_t)(n_rows - i * VL_T));
            vector_bool pred = (elements_to_process == VL_T) ? pred_all : plt_b32(elements_to_process, POST_UPDATE);

            vector_f32 vreg_m;
            vector_f32 vreg_lse;

            // Load data
            vlds(vreg_m, data_m, i * VL_T, NORM);
            vlds(vreg_lse, data_lse, i * VL_T, NORM);

            // Compute m_i[i] - lse_i[i]
            vector_f32 vreg_diff;
            vsub(vreg_diff, vreg_m, vreg_lse, pred, MODE_ZEROING);

            // Compute exp(m_i[i] - lse_i[i])
            vector_f32 vreg_exp;
            vexp(vreg_exp, vreg_diff, pred, MODE_ZEROING);

            // Store result
            vsts(vreg_exp, data_temp, i * VL_T, NORM_B32, pred);
        }
    }

    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

    // Process the data in vectorized fashion
    __VEC_SCOPE__ {
        vector_bool pred_all = pset_b32(PAT_ALL);

        // Process each row
        for (uint16_t i = 0; i < (uint16_t)n_rows; i++) {
            uint16_t loop_count = (n_cols + VL_T - 1) / VL_T;

            for (uint16_t j = 0; j < loop_count; ++j) {
                uint32_t elements_to_process = min((uint32_t)VL_T, (uint32_t)(n_cols - j * VL_T));
                vector_bool pred = (elements_to_process == VL_T) ? pred_all : plt_b32(elements_to_process, POST_UPDATE);

                vector_f32 vreg_result;

                // Load data
                vlds(vreg_result, data_out + i * n_cols, j * VL_T, NORM);

                // Multiply with input
                vmuls(vreg_result, vreg_result, data_temp[i], pred, MODE_ZEROING);

                // Store result
                vsts(vreg_result, data_out + i * n_cols, j * VL_T, NORM_B32, pred);
            }
        }
    }

    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

    // Copy result back to global memory
    copy_ubuf_to_gm(output_ptr, data_out, 0, 1, (n_rows * n_cols * sizeof(DT) + 31) / 32, 0, 0);

    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
}
'''
    constructor = AscendHostConstructorTool(
        kernel_path=kernel_path, agent_use=True)
    cosntructed_host_code = constructor.construct(
        minimal_host_code=minimal_host_code, kernel_code=kernel_code)
    print(cosntructed_host_code)
