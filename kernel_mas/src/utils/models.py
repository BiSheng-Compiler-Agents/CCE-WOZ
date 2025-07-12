# ===- models.py - Triton to Ascend C with Multi-step agent - Client for inference web service ---------------------===//
#
# Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
#
# ===---------------------------------------------------------------------------------------------------------------===//
import re
from typing import Optional, List, Dict
import json
import random

import logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

from transformers import is_torch_available

from smolagents.tools import Tool
from smolagents.models import (
    Model,
    get_tool_json_schema,
    remove_stop_sequences,
    ChatMessage,
    ChatMessageToolCall,
    ChatMessageToolCallDefinition
)
from smolagents.utils import _is_package_available

class VLLMModelClient(Model):
    """
    This class initialize a model and tokenizer with vLLM backend. 

    Parameters:
        api_url (`str`, *optional*, defaults to `"http://localhost:8000/v1/chat/completions"`):
            The API for inference.
    """
    def __init__(
        self,
        api_url: str,
        **kwargs
    ):
        super().__init__(**kwargs)
        if not is_torch_available() or not _is_package_available("vllm"):
            raise ModuleNotFoundError("Please install 'vllm' extra to use VLLMModel.")
        
        if api_url is None:
            raise ValueError("api_url cannot be None")
        self.api_url = api_url
        self.kwargs = kwargs

    @staticmethod
    def return_1st_exist_key(possible_keys: list, json_object: Dict):
        key = next((k for k in json_object.keys() if k in possible_keys), None)
        return key

    @staticmethod
    def extract_first_json(output):
        # logger.debug(f"output before extract_first_json: {output}")
        start_index = output.index("{")  # Find 1st {
        stack = []
        end_index = start_index

        for i in range(start_index, len(output)):
            if output[i] == "{":
                stack.append("{")  # push into stack
            elif output[i] == "}":
                stack.pop()  # pop
                if not stack:  # when stack empty，parentheses match
                    end_index = i
                    break

        if end_index > start_index:
            # logger.debug(f"output after extract_first_json: {output[start_index : end_index + 1]}")
            return output[start_index : end_index + 1]
        else:
            raise ValueError(f"No valid JSON object found in output! output:\n{output}")

    def parse_tool_call_json_from_model_output(raw_model_output: str) -> dict:
        # Step 1: Try parsing the entire JSON response
        try:
            response = json.loads(raw_model_output)
            content = response['choices'][0]['message']['content']
        except Exception as e:
            raise ValueError(f"Failed to parse model JSON response: {e}")

        # Step 2: Extract <tool_call>{...}</tool_call> from the output with regex
        import re
        tool_call_json_strs = re.findall(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", content, re.DOTALL)
        if not tool_call_json_strs:
            raise ValueError("No <tool_call> JSON block found.")

        results = []
        for json_str in tool_call_json_strs:
            try:
                parsed = json.loads(json_str)
                results.append(parsed)
            except json.JSONDecodeError as e:
                raise ValueError(f"Tool call JSON is invalid: {e}\nContent: {json_str}")

        return results  # list of dicts    

    def __call__(
        self,
        messages: List[Dict[str, str]],
        stop_sequences: Optional[List[str]] = None,
        grammar: Optional[str] = None,
        tools_to_call_from: Optional[List[Tool]] = None,
        **kwargs,
    ) -> ChatMessage:
        import requests
        completion_kwargs = self._prepare_completion_kwargs(
            messages=messages,
            stop_sequences=stop_sequences,
            grammar=grammar,
            flatten_messages_as_text=True,
            **kwargs,
        )

        messages = completion_kwargs.pop("messages")
        stop_sequences = completion_kwargs.pop("stop", None)

        max_new_tokens = (
            kwargs.get("max_new_tokens")
            or kwargs.get("max_tokens")
            or self.kwargs.get("max_new_tokens")
            or self.kwargs.get("max_tokens")
        )

        if max_new_tokens:
            completion_kwargs["max_new_tokens"] = max_new_tokens

        if tools_to_call_from is not None:
            tools_to_call_from = [get_tool_json_schema(tool) for tool in tools_to_call_from]
        
        payload = {
            "messages": messages,
            "tools": tools_to_call_from,
            "stop": stop_sequences,
            "max_gen_len": kwargs.get("max_gen_len", 8192),
            "temperature": kwargs.get("temperature", 0.5),
            "top_p": kwargs.get("top_p", 0.9),
            "guided_grammar": grammar if grammar else None,
            "guided_decoding_backend": "xgrammar"
        }
        out = requests.post(self.api_url, json=payload, timeout=600, headers={"Content-Type": "application/json"})
        output = out.content.decode("utf-8")
        print("raw output: ", output)

        def safe_parse_json(obj_or_str):
            if isinstance(obj_or_str, dict):
                return obj_or_str
            if isinstance(obj_or_str, str):
                try:
                    return json.loads(obj_or_str)
                except json.JSONDecodeError:
                    return obj_or_str
            return obj_or_str

        # If 'final_answer' is called, return the raw string directly
        if tools_to_call_from and len(tools_to_call_from) == 1 and tools_to_call_from[0]['function']['name'] == "final_answer":
            return ChatMessage(
                role="assistant",
                content="",
                tool_calls=[
                    ChatMessageToolCall(
                        id="".join(random.choices("0123456789", k=5)),
                        type="function",
                        function=ChatMessageToolCallDefinition(
                            name="final_answer",
                            arguments=output
                        ),
                    )
                ],
            )

        try:
            full_response = json.loads(output)
            message = full_response['choices'][0]['message']
        except Exception as e:
            raise Exception("Model returned unexpected format!") from e

        # ✅ Case 1: LLM returned simple structured tool_calls
        if message.get("tool_calls"):
            tool_calls_raw = message["tool_calls"]
            tool_calls = []
            for tool_call in tool_calls_raw:
                func = tool_call.get("function", {})
                name = func.get("name")
                arguments = safe_parse_json(func.get("arguments"))  # ✅ 自动解析 JSON string

                tool_calls.append(
                    ChatMessageToolCall(
                        id=tool_call.get("id", "".join(random.choices("0123456789", k=5))),
                        type="function",
                        function=ChatMessageToolCallDefinition(name=name, arguments=arguments),
                    )
                )

            return ChatMessage(
                role="assistant",
                content="",
                tool_calls=tool_calls,
                raw=json.dumps(full_response),
            )

        # ✅ Case 2: LLM returned tool name within '<tool_call>...</tool_call>'
        elif message.get("content") and "<tool_call>" in message["content"]:
            tool_call_jsons = re.findall(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", message["content"], re.DOTALL)
            if not tool_call_jsons:
                raise ValueError("No <tool_call>{...}</tool_call> JSON found in content.")

            tool_calls = []
            for tool_str in tool_call_jsons:
                try:
                    func = json.loads(tool_str)
                    name = func.get("name")
                    arguments = safe_parse_json(func.get("arguments"))
                    tool_calls.append(
                        ChatMessageToolCall(
                            id="".join(random.choices("0123456789", k=5)),
                            type="function",
                            function=ChatMessageToolCallDefinition(name=name, arguments=arguments),
                        )
                    )
                except json.JSONDecodeError as e:
                    raise ValueError(f"Failed to parse tool_call JSON: {e}")

            return ChatMessage(
                role="assistant",
                content="",
                tool_calls=tool_calls,
                raw=message["content"],
            )

        # ✅ Case 3: LLM returned a JSON string
        elif message.get("content"):
            try:
                func = json.loads(message["content"])
                name = func.get("name")
                arguments = safe_parse_json(func.get("arguments"))

                return ChatMessage(
                    role="assistant",
                    content="",
                    tool_calls=[
                        ChatMessageToolCall(
                            id="".join(random.choices("0123456789", k=5)),
                            type="function",
                            function=ChatMessageToolCallDefinition(name=name, arguments=arguments),
                        )
                    ],
                    raw=message["content"],
                )
            except Exception as e:
                # Illegal JSON string
                raise ValueError(f"Failed to parse tool_call JSON: {e}")  

        # ❌ Cannot find any tool call from the LLM output
        raise Exception("Model did not call any tools. Call `final_answer` tool to return a final answer.")


class LlamaCPPCompVLLMatibleClient:
    def __init__(self, api_url, *kwargs):
        self.client = VLLMModelClient(api_url, *kwargs)

    def completion(self, prompt):
        pass

__all__ = [
    "VLLMModelClient",
]