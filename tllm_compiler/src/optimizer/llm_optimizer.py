from typing import *
from enum import Enum
import re
from utils.logger import Logger, LogLevel
from models.model_client_base import ModelClientBase
import json
from pathlib import Path
import random
import traceback

PROMPTS_PATH = Path(__file__).parent.parent.parent / 'prompts/optimizer/'

class OptimizerStrategy(Enum):
    NONE = 0
    BASE = 1
    CONST_ONE_SHOT = 2
    CONST_TWO_SHOTS = 3
    CONST_THREE_SHOTS = 4
    CONST_FOUR_SHOTS = 5
    RANDOM_ONE_SHOT = 6
    RANDOM_TWO_SHOTS = 7
    RANDOM_THREE_SHOTS = 8
    RANDOM_FOUR_SHOTS = 9
    FEW_SHOTS = 10
    CONST_TWO_SHOTS_1 = 11
    CONST_TWO_SHOTS_2 = 12
    CONST_TWO_SHOTS_3 = 13
    CONST_TWO_SHOTS_4 = 14
    CONST_ONE_SHOT_COT = 15
    CONST_TWO_SHOTS_COT = 16
    CONST_THREE_SHOTS_COT = 17
    RANDOM_ONE_SHOT_COT = 18
    RANDOM_TWO_SHOTS_COT = 19
    RANDOM_THREE_SHOTS_COT = 20


class LLMOptimizer:
    def __init__(self, logger: Logger, strategy: OptimizerStrategy = OptimizerStrategy.NONE, model: ModelClientBase = None) -> None:
        self.logger = logger
        self.strategy = strategy
        self.model = model
        self.prompts = {
            OptimizerStrategy.BASE: json.load(open(PROMPTS_PATH / 'base.json')),
            OptimizerStrategy.CONST_ONE_SHOT: json.load(open(PROMPTS_PATH / 'const_one_shot.json')),
            OptimizerStrategy.CONST_TWO_SHOTS: json.load(open(PROMPTS_PATH / 'const_two_shots.json')),
            OptimizerStrategy.CONST_THREE_SHOTS: json.load(open(PROMPTS_PATH / 'const_three_shots.json')),
            OptimizerStrategy.CONST_FOUR_SHOTS: json.load(open(PROMPTS_PATH / 'const_four_shots.json')),
            OptimizerStrategy.RANDOM_ONE_SHOT: json.load(open(PROMPTS_PATH / 'random_one_shot.json')),
            OptimizerStrategy.RANDOM_TWO_SHOTS: json.load(open(PROMPTS_PATH / 'random_two_shots.json')),
            OptimizerStrategy.RANDOM_THREE_SHOTS: json.load(open(PROMPTS_PATH / 'random_three_shots.json')),
            OptimizerStrategy.RANDOM_FOUR_SHOTS: json.load(open(PROMPTS_PATH / 'random_four_shots.json')),
            OptimizerStrategy.FEW_SHOTS: json.load(open(PROMPTS_PATH / 'few_shots.json')),
            OptimizerStrategy.CONST_TWO_SHOTS_1: json.load(open(PROMPTS_PATH / 'const_two_shots_case_1.json')),
            OptimizerStrategy.CONST_TWO_SHOTS_2: json.load(open(PROMPTS_PATH / 'const_two_shots_case_2.json')),
            OptimizerStrategy.CONST_TWO_SHOTS_3: json.load(open(PROMPTS_PATH / 'const_two_shots_case_3.json')),
            OptimizerStrategy.CONST_TWO_SHOTS_4: json.load(open(PROMPTS_PATH / 'const_two_shots_case_4.json')),
            OptimizerStrategy.CONST_ONE_SHOT_COT: json.load(open(PROMPTS_PATH / 'const_one_shot_chain_of_thoughts.json')),
            OptimizerStrategy.CONST_TWO_SHOTS_COT: json.load(open(PROMPTS_PATH / 'const_two_shots_chain_of_thoughts.json')),
            OptimizerStrategy.CONST_THREE_SHOTS_COT: json.load(open(PROMPTS_PATH / 'const_three_shots_chain_of_thoughts.json')),
            OptimizerStrategy.RANDOM_ONE_SHOT_COT: json.load(open(PROMPTS_PATH / 'random_one_shot_chain_of_thoughts.json')),
            OptimizerStrategy.RANDOM_TWO_SHOTS_COT: json.load(open(PROMPTS_PATH / 'random_two_shots_chain_of_thoughts.json')),
            OptimizerStrategy.RANDOM_THREE_SHOTS_COT: json.load(open(PROMPTS_PATH / 'random_three_shots_chain_of_thoughts.json'))
        }
        if self.strategy != OptimizerStrategy.NONE:
            self.history = [{'role': 'system', 'content': self.prompts[self.strategy]['messages']['system'][0]}]
        self.response_patterns = [
            r"```(?:\w+)?\s*\n?(.*?)```",         # ``` or ```c
            r"\[CODE\]\s*\n?(.*?)\[/CODE\]",      # [CODE]...[/CODE]
            r"\[OPT\]\s*\n?(.*?)\[/OPT\]",        # [OPT]...[/OPT]
            r"\[OPT/\]\s*\n?(.*?)\[/OPT\]",       # [OPT/]...[/OPT]
        ]

    def optimize(self, code: str, first_try: bool = True, feedback: str = '', previous_code: str = '') -> str:
        if self.strategy == OptimizerStrategy.NONE:
            self.logger.log(f'LLMOptimizer. optimization strategy is None. [Returning the original code]', LogLevel.INFO)
            return code
        try:
            optimized_code = self.__apply_strategy(code, first_try, feedback, previous_code) 
            if optimized_code is None:
                self.logger.log(f'LLMOptimizer. Optimization failed! Unable to extract code block from the LLM response [Returning the original code]', LogLevel.ERROR)
                return code
            self.logger.log(f'LLMOptimizer. Following optimized code block was extracted from LLM response \n{optimized_code}', LogLevel.INFO)
            optimized_code = self.__add_min_max_functions(optimized_code)
            optimized_code = self.__remove_pragma(optimized_code)
            return optimized_code
        except Exception as e:
            self.logger.log(f'Optimization failed! [Returning the original code]\n{e}', LogLevel.ERROR)
            self.logger.log(traceback.format_exc(), LogLevel.ERROR)
            return code
    
    def reset_history(self):
        if self.strategy != OptimizerStrategy.NONE:
            self.history = [{'role': 'system', 'content': self.prompts[self.strategy]['messages']['system'][0]}]
        
    def __prompt_llm(self, prompt: str) -> str:
        try:
            self.logger.log(f'LLMOptimizer. sending prompt to LLM', LogLevel.INFO)
            response, self.history = self.model.generate(prompt, history=self.history, return_history=True)
            self.logger.log(f'LLMOptimizer. Following response was received from LLM \n{response}', LogLevel.INFO)
            return response
        except Exception as e:
            raise e
        
    def __unwrap_block(self, block: str) -> str:
        """Recursively remove known wrappers around a code block."""
        while True:
            inner = block.strip()
            unwrapped = False
            for pat in self.response_patterns:
                match = re.fullmatch(pat, inner, flags=re.IGNORECASE | re.DOTALL)
                if match:
                    block = match.group(1)
                    unwrapped = True
                    break
            if not unwrapped:
                break
        return block.strip()

    def __extract_code_block(self, response: str) -> Optional[str]:
        """Extract and unwrap all code blocks from text, regardless of nesting."""
        raw_blocks: list[str] = []
        for pat in self.response_patterns:
            raw_blocks.extend(re.findall(pat, response, flags=re.IGNORECASE | re.DOTALL))
        blocks = [self.__unwrap_block(block) for block in raw_blocks]
        if len(blocks) > 0:
            return blocks[0]
        return None
    
    def __add_min_max_functions(self, code: str) -> str:
        min_max_functions = """
        #define MIN(a, b) ((a) < (b) ? (a) : (b))
        #define MAX(a, b) ((a) > (b) ? (a) : (b))
        #define min MIN
        #define max MAX
        """
        return min_max_functions + code
    
    def __remove_pragma(self, code: str) -> str:
        pragma_pattern = re.compile(r"^\s*#\s*pragma")
        return '\n'.join([line for line in code.split('\n') if not pragma_pattern.match(line)])
    
    def __apply_strategy(self, code: str, first_try: bool, feedback: str, previous_code: str) -> str:
        prompt = ''
        if self.strategy == OptimizerStrategy.BASE:
            prompt = self.__base(code, first_try, feedback, previous_code)
        elif 2 <= self.strategy.value <= 14:
            prompt = self.__few_shot(code, first_try, feedback, previous_code, not (6 <= self.strategy.value <= 10))
        elif 15 <= self.strategy.value <= 20:
            prompt = self.__few_shot_chain_of_thought(code, first_try, feedback, previous_code)
        else:
            raise Exception('Strategy not implemented!')
        response = self.__prompt_llm(prompt)
        optimized_code = self.__extract_code_block(response)
        optimized_code = optimized_code.replace('**Optimized Code**:', '')
        if optimized_code is None:
            num_tries = 2
            while(optimized_code is None and num_tries > 0):
                prompt = 'You didn\'t follow the output format instructions. Put the optimized code from your response between the [OPT] and [/OPT] tags.'
                response = self.__prompt_llm(prompt)
                optimized_code = self.__extract_code_block(response)
                optimized_code = optimized_code.replace('**Optimized Code**:', '')
                num_tries -= 1
        return optimized_code
    
    def __base(self, code: str, first_try: bool, feedback: str, previous_code: str) -> str:
        if first_try:
            prompt = self.prompts[self.strategy]['messages']['user'][0].format(code)
        else:
            if feedback == '':
                self.logger.log(f'LLMOptimizer. feedback is empty.', LogLevel.WARNING)
            prompt = self.prompts[self.strategy]['messages']['retry'][0].replace('{ORIGINAL}', code).replace('{FAILED_CODE}', previous_code).replace('{FEEDBACK}', feedback)
        return prompt
    
    def __few_shot(self, code: str, first_try: bool, feedback: str, previous_code: str, const: bool = True) -> str:
        if first_try:
            if const:
                prompt = self.prompts[self.strategy]['messages']['user'][0].replace('{ORIGINAL_CODE}', code)
            else:
                example_template = """EXAMPLE {i} (Input):
                [ORG]
                {ORIGINAL}[/ORG]
                EXAMPLE {i} (Output):
                Optimization Technique: {TECHNIQUE}
                [OPT]
                {OPTIMIZED}[/OPT]
                """
                selected_examples = random.choice(self.prompts[self.strategy]['example options'])
                prompt_examples = '\n'.join([example_template.format(i=i + 1, 
                                                                     ORIGINAL=self.prompts[self.strategy]['examples'][j - 1]['original'], 
                                                                     TECHNIQUE=self.prompts[self.strategy]['examples'][j - 1]['technique'], 
                                                                     OPTIMIZED=self.prompts[self.strategy]['examples'][j - 1]['optimized']) 
                                                                     for i, j in enumerate(selected_examples)])
                prompt = self.prompts[self.strategy]['messages']['user'][0].replace('{EXAMPLES}', prompt_examples).replace('{ORIGINAL_CODE}', code)
        else:
            if feedback == '':
                self.logger.log(f'LLMOptimizer. feedback is empty.', LogLevel.WARNING)
            prompt = self.prompts[self.strategy]['messages']['retry'][0].replace('{ORIGINAL}', code).replace('{FAILED_CODE}', previous_code).replace('{FEEDBACK}', feedback)
        return prompt
    
    def __few_shot_chain_of_thought(self, code: str, first_try: bool, feedback: str, previous_code: str, const: bool = True) -> str:
        if first_try:
            if const:
                example_prompts = self.prompts[self.strategy]['messages']['user'][:-1]
            else:
                selected_examples = random.choice(self.prompts[self.strategy]['example options'])
                example_prompts = []
                for i in range(len(selected_examples)):
                    org, opt = self.prompts[self.strategy]['examples'][selected_examples[i] - 1]['original'], self.prompts[self.strategy]['examples'][selected_examples[i] - 1]['optimized']
                    example_prompts.append(self.prompts[self.strategy]['messages']['user'][i].replace('{ORIGINAL}', org).replace('{OPTIMIZED}', opt))
            responses = []
            for i in range(len(example_prompts)):
                try:
                    responses.append(self.__prompt_llm(example_prompts[i]))
                except Exception as e:
                    responses.append('')
            self.logger.log(responses)
            prompt = self.prompts[self.strategy]['messages']['user'][-1].replace('{EXPLANATION}', '\n'.join(responses)).replace('{ORIGINAL}', code)
        else:
            if feedback == '':
                self.logger.log(f'LLMOptimizer. feedback is empty.', LogLevel.WARNING)
            prompt = self.prompts[self.strategy]['messages']['retry'][0].replace('{ORIGINAL}', code).replace('{FAILED_CODE}', previous_code).replace('{FEEDBACK}', feedback)
        return prompt
