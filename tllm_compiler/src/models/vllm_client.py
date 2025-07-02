from pprint import pprint, pformat
import requests
import json
from typing import List, Dict, Union, Tuple

from models.model_client_base import ModelClientBase
from utils.logger import Logger, LogLevel
from utils.default_parameters import *


class VLLMClient(ModelClientBase):
    def __init__(self, model: str, logger: Logger, port: int = None):
        self.__supported_models = ['DeepSeek-R1-Distill-Qwen-1.5B', 'Qwen2.5-Coder-1.5B-Instruct',
                                   'Qwen2.5-Coder-7B-Instruct', 'CodeLlama-7b-Instruct-hf', 'CodeLlama-13b-Instruct-hf']
        if not model in self.__supported_models:
            raise ValueError(f'Unsupported model: {model}')
        if port is None:
            port = 5004

        self.model = model
        self.port = port
        self.logger = logger
        self.url = f"http://127.0.0.1:{port}/v1/chat/completions"
        self.DEFAULT_OPTIONS = {'temperature': TEMPERATURE, 'max_tokens': MAX_TOKENS, 'top_p': TOP_P, 'top_k': TOP_K, 'seed': SEED}
        self.timeout = 180

    def get_supported_models(self):
        return self.__supported_models

    def generate(self, prompt: str, options: Dict = None, history: List[Dict] = [], return_history: bool = False) -> Union[str, Tuple[str, List[Dict]]]:
        if options is None:
            options_to_use = self.DEFAULT_OPTIONS
        else:
            options_to_use = {}
            # Important: use *only* the keys specified DEFAULT_OPTIONS. If an unknown option is given, vLLM ignores all options!
            for key in self.DEFAULT_OPTIONS.keys():
                options_to_use[key] = options.get(key, self.DEFAULT_OPTIONS[key])
        try:
            headers = {"Content-Type": "application/json"}
            messages = history + [{"role": "user", "content": prompt}]
            data = {
                "model": self.model,
                "messages": messages,
            }
            data.update(options_to_use)

            self.logger.log(f'VLLMClient.generate(port: {self.port}, options: {options}). Messages below:\n{pformat(messages)}')

            response = requests.post(self.url, headers=headers, data=json.dumps(data))
            self.logger.log(f'Response received from LLM: {response}', LogLevel.INFO)

            content = response.json()
            choice = content['choices'][0]
            gen_text = choice['message']['content']

            # self.logger.log(f'\nGenerated text below\n:{gen_text}')
            if return_history:
                updated_history = history + [{'role': 'user', 'content': prompt}] + [{'role': 'assistant', 'content': gen_text}]
                return gen_text, updated_history
            return gen_text

        except Exception as e:
            raise Exception(f'Failed in LLM request! {e}')
