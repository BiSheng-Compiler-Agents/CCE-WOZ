import os
import json
import requests
from typing import List, Dict, Union, Tuple

from models.model_client_base import ModelClientBase
from utils.logger import Logger, LogLevel
from utils.default_parameters import *

os.environ['OLLAMA_NOHISTORY'] = '1'
os.environ["OLLAMA_KEEP_ALIVE"] = "-1"


class OllamaClient(ModelClientBase):
    def __init__(self, model: str, logger: Logger, port: int):
        self.__supported_models = ['codellama:34b-instruct-q8_0', 'codellama:13b-instruct-q8_0', 'codellama:7b-instruct-q8_0', 'deepseek-r1:32b-qwen-distill-q8_0', 
                                   'llama3.3:70b-instruct-q8_0', 'llama3.1:8b-instruct-q8_0', 'qwen2.5:32b-instruct-q8_0', 'qwen2.5-coder:32b-instruct-q8_0',
                                   'codellama:34b-instruct', 'codellama:13b-instruct', 'codellama:7b-instruct', 'qwen_7b_pie_pb', 'qwen_7b_pie_pb:latest']
        if not model in self.__supported_models:
            raise ValueError(f'Unsupported model: {model}')
        self.model = model
        self.logger = logger
        self.DEFAULT_OPTIONS = {'temperature': TEMPERATURE, 'num_predict': MAX_NEW_TOKENS, 'top_p': TOP_P, 'top_k': TOP_K, 'seed': SEED, 'num_ctx': NUM_CTX}
        self.url = f"http://127.0.0.1:{port}/api/chat"

    def get_supported_models(self):
        return self.__supported_models

    def generate(self, prompt: str, options: Dict = None, history: List[Dict] = [], return_history: bool = False) -> Union[str, Tuple[str, List[Dict]]]:
        if options is None:
            options = self.DEFAULT_OPTIONS
        else:
            for key in self.DEFAULT_OPTIONS.keys():
                if key not in options:
                    options[key] = self.DEFAULT_OPTIONS[key]
        messages = history + [{'role': 'user', 'content': prompt}]
        try:
            headers = {
                "Content-Type": "application/json"
            }
            data = {
                "model": self.model,
                "stream": False,
                "messages": messages,
                "options": options
            }
            response = requests.post(self.url, headers=headers, data=json.dumps(data), timeout=600)
            response_json = response.json()
            response = response_json['message']['content']
            if return_history:
                updated_history = history + [{'role': 'user', 'content': prompt}] + [{'role': 'assistant', 'content': response}]
                return response, updated_history
            return response
        except Exception as e:
            self.logger.log(f'response_json: {response_json}', LogLevel.ERROR, print_to_console=True)
            raise Exception(f'Failed in LLM request! {e}')
