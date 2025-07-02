from utils.logger import Logger

from models.vllm_client import VLLMClient
from models.model_client_base import ModelClientBase


def create_model_client(model_name: str, port: int, logger: Logger) -> ModelClientBase:
    if model_name in ['DeepSeek-R1-Distill-Qwen-1.5B', 'Qwen2.5-Coder-1.5B-Instruct',
                        'Qwen2.5-Coder-7B-Instruct', 'CodeLlama-7b-Instruct-hf', 'CodeLlama-13b-Instruct-hf']:

        logger.log(f"Creating VLLMClient instance for model: {model_name} on port: {port}")
        return VLLMClient(model_name, port, logger)
    else:
        raise Exception(f"create_model_client(). Unknown model name: {model_name}")
