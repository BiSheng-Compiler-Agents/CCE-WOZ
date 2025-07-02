from typing import Tuple, List, Dict, Optional
import yaml

from verify.verify_utility import extract_is_equivalent, extract_confidence_level
from models.model_client_base import ModelClientBase
from utils.logger import Logger, LogLevel


class MajorityVotingStrategy:
    def __init__(self, prompt_file: str, prompt_key: str, num_calls: int, model: ModelClientBase, logger: Logger) -> None:
        self.model = model
        self.logger = logger
        self.num_calls = num_calls

        self.logger.log(f'MajorityVotingStrategy. prompt_file: {prompt_file}, prompt_key: {prompt_key}, num_calls: {num_calls}')
        self.prompt_template = yaml.safe_load(open(prompt_file, "r", encoding="utf-8"))[prompt_key]
        self.logger.log(f'MajorityVotingStrategy. Prompt template below\n{self.prompt_template}')

    def run(self, original_code: str, transformed_code: str) -> Tuple[str, Optional[str], List[Dict]]:
        full_prompt = self.prompt_template.format(ORIGINAL_CODE=original_code, TRANSFORMED_CODE=transformed_code)

        classification_counts = {}  # key: classification (EQUIVALENT, NOT_EQUIVALENT), value: count
        chat_history = []
        majority_threshold = (self.num_calls // 2) + 1

        # Make calls until we find a majority or exhaust num_calls
        for i in range(self.num_calls):
            self.logger.log(f'MajorityVotingStrategy.run(). LLM Call {i + 1}/{self.num_calls}')
            response = self.model.generate(full_prompt)
            llm_equivalent = extract_is_equivalent(response)
            self.logger.log(f'\tMajorityVotingStrategy.run(). LLM prediction: {llm_equivalent}')

            classification_counts[llm_equivalent] = classification_counts.get(llm_equivalent, 0) + 1
            chat_history.extend([
                {'role': 'user', 'content': full_prompt},
                {'role': 'assistant', 'content': response}
            ])

            # Check if we have a majority
            if classification_counts[llm_equivalent] >= majority_threshold:
                majority_classification = llm_equivalent
                break
        else:
            # If no majority found after all calls, take the most frequent
            majority_classification = max(classification_counts.items(), key=lambda x: x[1])[0]

        confidence = None   # Not applicable for majority voting strategy
        return majority_classification, confidence, chat_history
