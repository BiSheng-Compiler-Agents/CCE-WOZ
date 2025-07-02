import re
from typing import List, Tuple
from enum import Enum

# Current version extracts functions which have at least one loop in them
# TODO: Extract all loops seperately

class LOOP_TYPE(Enum):
    FOR = 0
    WHILE = 1
    DO_WHILE = 2

class LoopExtractor:

    def __init__(self) -> None:
        self.function_pattern = r"\b(signed|unsigned|static|extern|register|inline)?\s*(void|int|char|short|long|float|double|real_t)([\[\]]*)\s*(\w+)\s*\(([^()]|(\([^\)]*\)))*\)\s*{?"
        self.loop_patterns = {
            LOOP_TYPE.FOR: re.compile(r'\bfor\b\s*\([^)]*\)\s*(;|{)?'),
            LOOP_TYPE.WHILE: re.compile(r'\bwhile\b\s*\([^)]*\)\s*(;|{)?'),
            LOOP_TYPE.DO_WHILE: re.compile(r'\b.*do\b\s*(;|{)?')
        }

    def extract(self, code: str) -> List[Tuple[str, int, int]]:
        functions_with_loops = []

        matches = re.finditer(self.function_pattern, code, re.MULTILINE)

        for _, match in enumerate(matches, start=1):
            function_start = match.start()
            open_brace = match.end()
            function_end = open_brace + 1
            stack = ['{']
            while len(stack) > 0:
                if code[function_end] == '{':
                    stack.append('{')
                elif code[function_end] == '}':
                    stack.pop()
                function_end += 1
            for _, pattern in self.loop_patterns.items():
                if pattern.search(code[function_start : function_end]):
                    functions_with_loops.append((code[function_start : function_end], function_start, function_end))
                    break
        return functions_with_loops