import re
from typing import *
from utils.logger import Logger, LogLevel

class TransformDetector:
    """ This class detects whether a transformed code segment has actually been changed from the original
    Transformed code can be unchanged in the following two scenarios
        1. The optimizer returns the original code due to some failure (eg: cannot connect to LLM, LLM output is ill-formatted)
        2. The optimizer returns some transformed code, but it is structurally similar (eg: whitespace differences)
    To detect both scenarios, the is_transformed() method normalizes both original and transformed and compares them
    """
    def __init__(self, logger: Logger):
        self.logger = logger

    def is_transformed(self, original_code: str, transformed_code: str) -> bool:
        # Remove min and max functions
        transformed_code = self.__remove_min_max_functions(transformed_code)
        # Remove pragma directives
        original_code = self.__remove_pragma(original_code)
        transformed_code = self.__remove_pragma(transformed_code)
        # Normalize the code by removing comments, braces, and unnecessary whitespace
        normalized_original = self.__normalize_code(original_code)
        normalized_transformed = self.__normalize_code(transformed_code)
        # Extract variables based on first appearance
        vars1 = self.__extract_variables(normalized_original)
        vars2 = self.__extract_variables(normalized_transformed)
        # Create a unified variable mapping
        unified_map = self.__create_unified_mapping(vars1, vars2)
        # Normalize variable names
        normalized_original = self.__normalize_variable_names(normalized_original, unified_map)
        normalized_transformed = self.__normalize_variable_names(normalized_transformed, unified_map)
        normalized_original = self.__canonicalize(normalized_original)
        normalized_transformed = self.__canonicalize(normalized_transformed)
        is_transformed = True
        if normalized_original == normalized_transformed:
            is_transformed = False
        self.logger.log(f'TransformDetector. is_transformed: {is_transformed}', LogLevel.INFO)
        return is_transformed

    def __normalize_code(self, code: str) -> str:
        """
        Normalizes C code by removing comments, braces, and unnecessary whitespace.
        """
        # Remove single-line and multi-line comments
        code = re.sub(r'//.*', '', code)  # Remove single-line comments
        code = re.sub(r'/\*.*?\*/', '', code, flags=re.DOTALL)  # Remove multi-line comments
        # Remove all braces
        code = re.sub(r'[{}]', '', code)
        # Remove excess whitespace and normalize spaces
        code = re.sub(r'\s+', ' ', code).strip()
        return code

    def __extract_variables(self, code: str) -> List[str]:
        """
        Extracts variables based on their first appearance in the code.
        """
        # Match variable declarations and usages
        var_declarations = re.findall(r'\b(int|float|double|char|DATA_TYPE)\s+(\w+)', code)
        var_usages = re.findall(r'\b(\w+)\b', code)
        # Combine declarations and usages, preserving order
        declared_vars = [var[1] for var in var_declarations]
        all_vars = []
        seen = set()
        for var in declared_vars + var_usages:
            if var not in seen and not var.isupper() and not var.isdigit() and var not in {'int', 'float', 'double', 'char', 'return', 'for', 'while', 'if', 'else', 'switch', 'DATA_TYPE', 'static', 'void', 'case', 'break', 'default', 'do'}:
                seen.add(var)
                all_vars.append(var)
        return all_vars

    def __create_unified_mapping(self, vars1: List[str], vars2: List[str]) -> Dict[str, str]:
        """
        Creates a unified mapping for variable names across both codes, preserving the order of appearance.
        """
        unified_map = {}
        min_len = min(len(vars1), len(vars2))
        for i in range(min_len):
            unified_map[vars1[i]] = f'var{i+1}'
            unified_map[vars2[i]] = f'var{i+1}'
        # Handle remaining variables if any
        for i in range(min_len, len(vars1)):
            unified_map[vars1[i]] = f'var{i+1}'
        for i in range(min_len, len(vars2)):
            unified_map[vars2[i]] = f'var{i+1}'
        return unified_map

    def __normalize_variable_names(self, code: str, var_map: Dict[str, str]) -> str:
        """
        Replaces variable names in the code with unified placeholders.
        """
        pattern = re.compile(r'\b(' + '|'.join(re.escape(var) for var in var_map.keys()) + r')\b')
        return pattern.sub(lambda m: var_map[m.group(0)], code)

    def __canonicalize(self, code: str) -> str:
        """
        Removes all extra whitespaces to compare canonical forms of code.
        """
        return re.sub(r'\s+', '', code)

    def __remove_min_max_functions(self, code: str) -> str:
        """
        Removes min and max functions from the code.
        """
        code = code.replace('#define MIN(a, b) ((a) < (b) ? (a) : (b))', '')
        code = code.replace('#define MAX(a, b) ((a) > (b) ? (a) : (b))', '')
        code = code.replace('#define min MIN', '')
        code = code.replace('#define max MAX', '')
        return code
    
    def __remove_pragma(self, code: str) -> str:
        """
        Removes pragma directives from the code.
        """
        pragma_pattern = re.compile(r"^\s*#\s*pragma")
        return '\n'.join([line for line in code.split('\n') if not pragma_pattern.match(line)])
