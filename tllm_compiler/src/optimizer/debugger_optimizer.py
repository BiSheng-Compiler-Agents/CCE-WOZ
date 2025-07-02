from typing import *
import re
from utils.logger import Logger, LogLevel
from models.model_client_base import ModelClientBase


class DebuggerOptimizer:
    """
    This class is intended for debugging the pipeline, by returning a desired optimized code version
        (eg: make syntax errors, do prompting experiments etc.)
    An instance of this class can be set as the optimizer in the pipeline
    """
    def __init__(self, logger: Logger, model: ModelClientBase = None) -> None:
        self.logger = logger
        self.model = model

        self.prompt = """
            Please optimize the following code.
            {ORIGINAL_CODE}
        """

        self.patterns = [r'<code>(.*?)</code>', r'```(?:c)?\s*(.*?)```']

        # self.logger.log(f'DebuggerOptimizer. Initializing with following prompt: \n{self.prompt}', LogLevel.INFO)

    def optimize(self, code: str) -> str:
        try:
            # optimized_code = self._llm_call(code)
            optimized_code = self._make_syntax_error(code)
            return optimized_code
        except Exception as e:
            self.logger.log(f'Optimization failed! [Returning the original code]\n{e}', LogLevel.ERROR)
            return code

    def _make_syntax_error(self, code: str) -> str:
        self.logger.log(f'DebuggerOptimizer. Making a syntax error [MUMBO JUMBO]', LogLevel.INFO)
        error_code = 'MUMBO\n' + code + '\nJUMBO'
        return error_code

    def _llm_call(self, code: str) -> str:
        prompt = self.prompt.replace('{ORIGINAL_CODE}', code)

        self.logger.log(f'DebuggerOptimizer. sending prompt to LLM', LogLevel.INFO)
        response = self.model.generate(prompt, 2048)

        self.logger.log(f'DebuggerOptimizer. Following response was received from LLM \n{response}', LogLevel.INFO)
        optimized_code = self._extract_code_block(response)

        if optimized_code is None:
            self.logger.log(
                f'DebuggerOptimizer. Optimization failed! Unable to extract code block from the LLM response (<code> or . ```) '
                f'[Returning the original code]', LogLevel.ERROR)
            return code

        self.logger.log(
            f'DebuggerOptimizer. Following optimized code block was extracted from LLM response \n{optimized_code}',
            LogLevel.INFO)
        return optimized_code

    def _extract_code_block(self, response: str) -> Optional[str]:
        for pattern in self.patterns:
            match = re.search(pattern, response, re.DOTALL)
            if match:
                return match.group(1).strip()   # Return just the content within the group

        return None
        
