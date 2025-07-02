import os.path
from pathlib import Path
from typing import Dict, List

from utils.logger import Logger, LogLevel
from models.model_client_base import ModelClientBase
from verify.single_prompt_strategy import SinglePromptStrategy
from verify.analyze_each_and_compare_strategy import AnalyzeEachAndCompareStrategy
from verify.majority_voting_strategy import MajorityVotingStrategy


class LLMVerifier:
    def __init__(self, model: ModelClientBase, strategy_configs: Dict, logger: Logger) -> None:
        self.logger = logger
        self.model = model
        supported_strategies = ['single_prompt', 'analyze_each_and_compare', 'majority_voting']

        strategy_name = strategy_configs['strategy_name']
        if strategy_name not in supported_strategies:
            raise ValueError(f'Unsupported prompting strategy: {strategy_name}. Supported strategies are: {supported_strategies}')

        base_dir = Path(__file__).parent.parent.parent # Relative to this file: this will be the loop_transformer/ dir
        if strategy_name == 'single_prompt':
            prompt_file = os.path.join(base_dir, strategy_configs['prompt_file'])
            prompt_key = strategy_configs['prompt_key']
            self.strategy = SinglePromptStrategy(prompt_file, prompt_key, self.model, self.logger)
        elif strategy_name == 'analyze_each_and_compare':
            prompt_file = os.path.join(base_dir, strategy_configs['prompt_file'])
            analyze_prompt = strategy_configs['analyze_prompt_key']
            compare_prompt = strategy_configs['compare_prompt_key']
            self.strategy = AnalyzeEachAndCompareStrategy(prompt_file, analyze_prompt, compare_prompt, self.model, self.logger)
        elif strategy_name == 'majority_voting':
            prompt_file = os.path.join(base_dir, strategy_configs['prompt_file'])
            prompt_key = strategy_configs['prompt_key']
            num_calls = strategy_configs['num_calls']
            self.strategy = MajorityVotingStrategy(prompt_file, prompt_key, num_calls, self.model, self.logger)

    def verify(self, original_code: str, transformed_code: str) -> Dict:
        try:
            self.logger.log(f'LLMVerifier. running strategy', LogLevel.INFO)
            result, confidence, chat_history = self.strategy.run(original_code, transformed_code)
            responses = self.__extract_llm_responses(chat_history)

            if result == 'NOT_EQUIVALENT':
                self.logger.log("LLMVerifier. Detected *not equivalent* in response")
                verif_result = {'status': False, 'score': 0, 'explanation': responses}
            elif result == 'EQUIVALENT':
                self.logger.log("LLMVerifier. Detected *equivalent* in response")
                verif_result = {'status': True, 'score': 0, 'explanation': responses}
            else:   # eg: CANNOT_EXTRACT
                self.logger.log("LLMVerifier. Unable to detect functional equivalency from LLM response")
                explanation = f"Unable to determine equivalence. LLM response: {responses}"
                verif_result = {'status': False, 'score': 0, 'explanation': explanation}

            return verif_result
        except Exception as e:
            self.logger.log(f'LLMVerifier. Verification failed! [Returning status = False]\n{e}', LogLevel.ERROR)
            return {'status': False, 'score': 0, 'explanation': None}

    def __extract_llm_responses(self, chat_history: List[Dict]) -> str:
        # A prompting strategy chat history could have several LLM responses from multiple prompts:
        # Concatenate them into a single string to be given as explanation/ feedback to the optimizer.
        responses = ''
        for msg in chat_history:
            if msg['role'] == 'assistant':
                responses += msg['content'] + '\n'
        return responses
