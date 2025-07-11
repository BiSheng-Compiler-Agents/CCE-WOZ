# ===- vectorizer_config.py - CGMetamorpher with Multi-step agent - Top-level Module Config --------------------------===//
#
# Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
#
# ===---------------------------------------------------------------------------------------------------------------===//
import sys
import os
script_path = os.path.dirname(__file__)
sys.path.append(os.path.join(script_path, "../src/translate_agent"))

from utils import VLLMModelClient
qwen_32b_quantized_model_vllm_web = VLLMModelClient(api_url="http://localhost:3260/v1/chat/completions",
                                                    max_model_len=16000)