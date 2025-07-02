from typing import Tuple, List, Dict
import yaml

from verify.verify_utility import extract_is_equivalent, extract_confidence_level
from models.model_client_base import ModelClientBase
from utils.logger import Logger, LogLevel


class AnalyzeEachAndCompareStrategy:
    def __init__(self, prompt_file: str, analyze_prompt_key: str, compare_prompt_key: str, model: ModelClientBase, logger: Logger):
        self.logger = logger
        self.model = model

        self.logger.log(f'AnalyzeEachAndCompareStrategy. prompt_file: {prompt_file}, '
                        f'analyze_prompt_key: {analyze_prompt_key}, compare_prompt_key: {compare_prompt_key}')
        prompt_file_content = yaml.safe_load(open(prompt_file, "r", encoding="utf-8"))
        self.analyze_prompt_template = prompt_file_content[analyze_prompt_key]
        self.logger.log(f'AnalyzeEachAndCompareStrategy. Analyze prompt template below\n{self.analyze_prompt_template}')
        self.compare_prompt_template = prompt_file_content[compare_prompt_key]
        self.logger.log(f'AnalyzeEachAndCompareStrategy. Compare prompt template below\n{self.compare_prompt_template}')

    def run(self, original_code: str, transformed_code: str) -> Tuple[str, str, List[Dict]]:
        analyze_original_code_prompt = self.analyze_prompt_template.format(CODE=original_code)
        analyze_transformed_code_prompt = self.analyze_prompt_template.format(CODE=transformed_code)

        self.logger.log(f'AnalyzeEachAndCompareStrategy. Analyzing original code')
        original_code_analysis = self.model.generate(analyze_original_code_prompt)

        self.logger.log(f'AnalyzeEachAndCompareStrategy. Analyzing transformed code')
        transformed_code_analysis = self.model.generate(analyze_transformed_code_prompt)

        comparison_prompt = self.compare_prompt_template.format(ORIGINAL_ANALYSIS=original_code_analysis,
                                                                TRANSFORMED_ANALYSIS=transformed_code_analysis)
        self.logger.log(f'AnalyzeEachAndCompareStrategy. Comparing the two analyses')
        comparison_response = self.model.generate(comparison_prompt)

        llm_equivalent = extract_is_equivalent(comparison_response)
        confidence = extract_confidence_level(comparison_response)
        chat_history = [
            {'role': 'user', 'content': analyze_original_code_prompt},
            {'role': 'assistant', 'content': original_code_analysis},
            {'role': 'user', 'content': analyze_transformed_code_prompt},
            {'role': 'assistant', 'content': transformed_code_analysis},
            {'role': 'user', 'content': comparison_prompt},
            {'role': 'assistant', 'content': comparison_response},
        ]
        return llm_equivalent, confidence, chat_history
