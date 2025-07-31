# ===- models.py - Triton to Ascend C with Multi-step agent - Client for inference web service ---------------------===//
#
# Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
#
# ===---------------------------------------------------------------------------------------------------------------===//
import ast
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
    MessageRole,
    ChatMessageToolCall,
    ChatMessageToolCallFunction
)
from smolagents.utils import _is_package_available
from smolagents.monitoring import TokenUsage

class VLLMModelClient(Model):
    """
    This class initialize a model and tokenizer with vLLM backend. 

    Parameters:
        api_base (`str`, *optional*, defaults to `"http://localhost:8000/v1/chat/completions"`):
            The API for inference.
    """
    def __init__(
        self,
        api_base: str,
        **kwargs
    ):
        super().__init__(**kwargs)
        if not is_torch_available() or not _is_package_available("vllm"):
            raise ModuleNotFoundError("Please install 'vllm' extra to use VLLMModel.")
        
        if api_base is None:
            raise ValueError("api_url cannot be None")
        self.model_id = api_base
        self.api_url = api_base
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

    def parse_tool_calls(self, message: ChatMessage) -> dict:

        def safe_parse_json(obj_or_str):
            if isinstance(obj_or_str, dict):
                return obj_or_str
            if isinstance(obj_or_str, str):
                try:
                    return json.loads(obj_or_str)
                except json.JSONDecodeError:
                    return obj_or_str
            return obj_or_str

        # ✅ Case 1: OpenAI structured tool_calls directly in message
        if message.tool_calls:
            tool_calls_raw = message["tool_calls"]
            tool_calls = []
            for tool_call in tool_calls_raw:
                func = tool_call.get("function", {})
                name = func.get("name")
                arguments = safe_parse_json(func.get("arguments"))

                tool_calls.append(
                    ChatMessageToolCall(
                        id=tool_call.get("id", "".join(random.choices("0123456789", k=5))),
                        type="function",
                        function=ChatMessageToolCallFunction(name=name, arguments=arguments),
                    )
                )

            return ChatMessage(
                role="assistant",
                content="",
                tool_calls=tool_calls,
                raw=json.dumps(message),
            )

        # ✅ Case 2: Embedded <tool_call>...</tool_call> or 'Calling tools:' inside string within a dict
        if isinstance(message.content, dict) and isinstance(message.content.get("content"), str):
            content_str = message.content["content"]
            if "<tool_call>" in content_str:
                match = re.search(r"<tool_call>(.*?)</tool_call>", content_str, flags=re.DOTALL)
            elif "Calling tools" in content_str:
                match = re.search(r"Calling tools:\s*(\[([\s\S])*\])", content_str, flags=re.DOTALL)
            
            if match:
                content_str = match.group(1)
            tool_calls = []
            try:
                tool_call_data = json.loads(content_str)
                name = tool_call_data.get("name")
                arguments = safe_parse_json(tool_call_data.get("arguments"))
                tool_calls.append(
                    ChatMessageToolCall(
                        id="".join(random.choices("0123456789", k=5)),
                        type="function",
                        function=ChatMessageToolCallFunction(name=name, arguments=arguments),
                    )
                )
            except Exception as e:
                raise ValueError(f"Failed to parse one <tool_call>: {e}")

            return ChatMessage(
                role="assistant",
                content="",
                tool_calls=tool_calls,
                raw=message.content,
            )

        # ✅ Case 3: LLM returned {"out": {"tool_calls": [...]}} inside JSON string
        if message.content:
            try:
                if isinstance(message.content, str) and message.content.startswith("{'"):
                    func = ast.literal_eval(message.content)
                elif isinstance(message.content, str):
                    func = json.loads(message.content)
                else:
                    func = message.content  # maybe already a dict

                if "out" in func and "tool_calls" in func["out"]:
                    tool_calls = []
                    for tool_call in func["out"]["tool_calls"]:
                        function = tool_call.get("function", {})
                        name = function.get("name")
                        arguments = safe_parse_json(function.get("arguments"))

                        tool_calls.append(
                            ChatMessageToolCall(
                                id=tool_call.get("id", "".join(random.choices("0123456789", k=5))),
                                type="function",
                                function=ChatMessageToolCallFunction(name=name, arguments=arguments),
                            )
                        )

                    return ChatMessage(
                        role="assistant",
                        content="",
                        tool_calls=tool_calls,
                        raw=str(message.content),
                    )
            except Exception as e:
                raise ValueError(f"Failed to parse tool_call message content: {e}")

        # ✅ Case 4: Raw tool_call JSON string (not wrapped in list or <tool_call>)
        if message.content:
            try:
                func = message.content["tool_calls"][0]["function"]
                name = func.get("name")
                arguments = safe_parse_json(func.get("arguments"))
                message = ChatMessage(
                    role="assistant",
                    content="",
                    tool_calls=[
                        ChatMessageToolCall(
                            id="".join(random.choices("0123456789", k=5)),
                            type="function",
                            function=ChatMessageToolCallFunction(name=name, arguments=arguments),
                        )
                    ],
                    raw=message.content,
                )                
                return message
            except Exception as e:
                raise ValueError(f"Failed to parse tool_call JSON: {e}")

        # ❌ No tool call detected
        raise Exception("Model did not call any tools. Call `final_answer` tool to return a final answer.")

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
            "max_gen_len": kwargs.get("max_gen_len", 16000),
            "temperature": kwargs.get("temperature", 0.2),
            "top_p": kwargs.get("top_p", 0.9),
            "guided_grammar": grammar if grammar else None,
            "guided_decoding_backend": "xgrammar"
        }
        out = requests.post(self.api_url, json=payload, timeout=600, headers={"Content-Type": "application/json"})
        output = out.content.decode("utf-8")
        # If 'final_answer' is called, return the raw string directly
        if tools_to_call_from and len(tools_to_call_from) == 1 and tools_to_call_from[0]['function']['name'] == "final_answer":
            return ChatMessage(
                role="assistant",
                content="",
                tool_calls=[
                    ChatMessageToolCall(
                        id="".join(random.choices("0123456789", k=5)),
                        type="function",
                        function=ChatMessageToolCallFunction(
                            name="final_answer",
                            arguments=output
                        ),
                    )
                ],
            )

        try:
            full_response = json.loads(output)
            output_text = full_response['choices'][0]['message']
        except Exception as e:
            raise Exception("Model returned unexpected format!") from e

        # self._last_input_token_count = len(out[0].prompt_token_ids)
        # self._last_output_token_count = len(out[0].outputs[0].token_ids)
        return ChatMessage(
            role=MessageRole.ASSISTANT,
            content=output_text,
            raw={"out": output_text, "completion_kwargs": completion_kwargs},
            # token_usage=TokenUsage(
            #     input_tokens=len(full_response['choices'][0].prompt_token_ids),
            #     output_tokens=len(full_response['choices'][0].token_ids),
            # ),
        )

class LlamaCPPCompVLLMatibleClient:
    def __init__(self, api_url, *kwargs):
        self.client = VLLMModelClient(api_url, *kwargs)

    def completion(self, prompt):
        pass

__all__ = [
    "VLLMModelClient",
]
