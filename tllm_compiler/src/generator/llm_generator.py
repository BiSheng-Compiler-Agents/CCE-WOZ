from typing import *
from enum import Enum
import re
from utils.logger import Logger, LogLevel
from models.model_client_base import ModelClientBase
import json
from pathlib import Path
import random
import traceback
import yaml

PROMPTS_PATH = Path(__file__).parent.parent.parent / 'prompts/generator/'

class GeneratorStrategy(Enum):
    NONE = 0
    BASE = 1

class LLMGenerator:
    def __init__(self, logger: Logger, strategy: GeneratorStrategy = GeneratorStrategy.NONE, model: ModelClientBase = None) -> None:
        self.logger = logger
        self.strategy = strategy
        self.model = model
        self.prompts = {
            GeneratorStrategy.BASE: yaml.safe_load(open(PROMPTS_PATH / 'base.yaml')),
        }
        if self.strategy != GeneratorStrategy.NONE:
            self.history = [{'role': 'system', 'content': self.prompts[self.strategy]['system']}]
        self.response_patterns = [
            r"(?m)^\[CODE\](.*?)^\[/CODE\]",
            r"```(?:\w+)?\s*\n?(.*?)```",         # ``` or ```c
            r"\[CODE\]\s*\n?(.*?)\[/CODE\]",      # [CODE]...[/CODE]
        ]

    def generate(self, code: str, first_try: bool = True, feedback: str = '', previous_code: str = '') -> str:
        if self.strategy == GeneratorStrategy.NONE:
            self.logger.log(f'LLMGenerator. generation strategy is None.', LogLevel.INFO)
            return ''
        try:
            generated_code = self._apply_strategy(code, first_try, feedback, previous_code) 
            if generated_code is None:
                self.logger.log(f'LLMGenerator. Generation failed! Unable to extract code block from the LLM response', LogLevel.ERROR)
                return ''
            self.logger.log(f'LLMGenerator. Following optimized code block was extracted from LLM response \n{generated_code}', LogLevel.INFO)
            return generated_code
        except Exception as e:
            self.logger.log(f'Generation failed! [Returning the original code]\n{e}', LogLevel.ERROR)
            self.logger.log(traceback.format_exc(), LogLevel.ERROR)
            return ''
    
    def reset_history(self):
        if self.strategy != GeneratorStrategy.NONE:
            self.history = [{'role': 'system', 'content': self.prompts[self.strategy]['system']}]
        
    def _prompt_llm(self, prompt: str) -> str:
        try:
            self.logger.log(f'LLMGenerator. sending prompt to LLM', LogLevel.INFO)
            response, self.history = self.model.generate(prompt, history=self.history, return_history=True)
            self.logger.log(f'LLMGenerator. Following response was received from LLM \n{response}', LogLevel.INFO)
            return response
        except Exception as e:
            raise e

    def _extract_code_block(self, response: str) -> Optional[str]:
        """Extract and unwrap all code blocks from text, regardless of nesting."""
        blocks: list[str] = []
        for pat in self.response_patterns:
            blocks.extend(re.findall(pat, response, flags=re.IGNORECASE | re.DOTALL))
        if len(blocks) > 0:
            return blocks[0].strip()
        return None
    
    def _apply_strategy(self, code: str, first_try: bool, feedback: str, previous_code: str) -> str:
        prompt = ''
        if self.strategy == GeneratorStrategy.BASE:
            prompt = self._base(code, first_try, feedback, previous_code)
        else:
            raise Exception('Strategy not implemented!')
        response = self._prompt_llm(prompt)
        optimized_code = self._extract_code_block(response)
        if optimized_code is None:
            num_tries = 2
            while(optimized_code is None and num_tries > 0):
                prompt = ['You didn\'t follow the output format instructions. Put the translated code from your response between the [CODE] and [/CODE] tags.']
                response = self._prompt_llm(prompt)
                optimized_code = self._extract_code_block(response)
                num_tries -= 1
        return optimized_code
    
    def _base(self, code: str, first_try: bool, feedback: str, previous_code: str) -> str:
        if first_try:
            prompt = self.prompts[self.strategy]['user'].format(code)
        else:
            if feedback == '':
                self.logger.log(f'LLMGenerator. feedback is empty.', LogLevel.WARNING)
            prompt = self.prompts[self.strategy]['retry'].replace('{ORIGINAL}', code).replace('{FAILED_CODE}', previous_code).replace('{FEEDBACK}', feedback)
        return prompt