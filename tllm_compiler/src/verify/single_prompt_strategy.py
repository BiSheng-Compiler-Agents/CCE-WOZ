from typing import Tuple, List, Dict
import yaml

from verify.verify_utility import extract_is_equivalent, extract_confidence_level
from models.model_client_base import ModelClientBase
from utils.logger import Logger, LogLevel


class SinglePromptStrategy:
    def __init__(self, prompt_file: str, prompt_key: str, model: ModelClientBase, logger: Logger) -> None:
        self.logger = logger
        self.model = model

        self.logger.log(f'SinglePromptStrategy. prompt_file: {prompt_file}, prompt_key: {prompt_key}')
        self.prompt_template = yaml.safe_load(open(prompt_file, "r", encoding="utf-8"))[prompt_key]
        self.logger.log(f'SinglePromptStrategy. Prompt template below\n{self.prompt_template}')

    def run(self, original_code: str, transformed_code: str) -> Tuple[str, str, List[Dict]]:
        full_prompt = self.prompt_template.format(ORIGINAL_CODE=original_code, TRANSFORMED_CODE=transformed_code)
        # full_prompt = '[INST]' + full_prompt + '[/INST]'    # To support CodeLlama on Ollama
        self.logger.log(f'SinglePromptStrategy. run(). Sending following [single] prompt to LLM:\n{full_prompt}')

        response = self.model.generate(full_prompt)
        self.logger.log(f'SinglePromptStrategy. run(). Received the following response from LLM:\n{response}')

        llm_equivalent = extract_is_equivalent(response)
        confidence = extract_confidence_level(response)
        chat_history = [
            {'role': 'user', 'content': full_prompt},
            {'role': 'assistant', 'content': response}
        ]
        return llm_equivalent, confidence, chat_history
