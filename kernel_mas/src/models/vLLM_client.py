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

from transformers import is_torch_available, AutoTokenizer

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

from pydantic import BaseModel, Field
from enum import Enum
import requests_unixsocket
from urllib.parse import urlparse

def is_unix_socket(url: str) -> bool:
    """
    Returns True if the URL uses a Unix Domain Socket scheme.
    """
    parsed = urlparse(url)
    return parsed.scheme == "http+unix"

class ToolCall(BaseModel):
    name: str = Field(description="Name of the tool")
    arguments: dict = Field(description="Arguments of the tool")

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
        model_path: str,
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
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.temperature = kwargs.get('temperature', 1.0)
        self.top_p = kwargs.get('top_p', 1.0)
        self.top_k = kwargs.get('top_k', 0)
        self.repitition_penalty = kwargs.get("repitition_penalty", 1.0)
        self.max_completion_tokens = kwargs.get('max_completion_tokens', 3000)
        self.max_model_len = kwargs.get('max_model_len', 30000)
        self.max_tokens = self.max_model_len - self.max_completion_tokens  # leave some room for response

    def parse_tool_calls(self, message: ChatMessage) -> dict:
        def find_blocks(s):
            blocks = []
            stack = []
            start = None
            for i, c in enumerate(s):
                if c == '{':
                    if not stack:
                        start = i
                    stack.append('{')
                elif c == '}':
                    if stack:
                        stack.pop()
                        if not stack and start is not None:
                            blocks.append(s[start:i+1])
            return blocks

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
        if isinstance(message.content, str):
            tool_calls = []
            content_str = message.content
            # workaround the LLM generating a nested 'ChatMessage' within ChatMessage object
            if content_str.startswith("ChatMessage"):
                match = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", content_str, re.DOTALL)
                if match:
                    tool_json_str = match.group(1)
                    try:
                        tool_call = json.loads(tool_json_str)
                        tool_calls.append(
                            ChatMessageToolCall(
                                id="".join(random.choices("0123456789", k=5)),
                                type="function",
                                function=ChatMessageToolCallFunction(name=name, arguments=arguments),
                            )
                        )
                    except json.JSONDecodeError:
                        raise ValueError(f"Invalid JSON inside <tool_call>: {tool_json_str}")                
            # Extract {} Blocks
            num_open = len(re.findall("{", content_str))
            num_close = len(re.findall("}", content_str))
            if num_open != num_close:
                raise Exception(f"The number of '{{' does not match the number of '}}' in your response! Found {num_open} '{{' characters and {num_close} '}}' characters.")
            candidates = find_blocks(content_str)

            # choose {} blocks that are like {"name": ..., "arguments": ...}
            json_data_list = []
            for block in candidates:
                try:
                    data = json.loads(block)
                    if isinstance(data, dict) and "name" in data and "arguments" in data:
                        json_data_list.append(data)
                except json.JSONDecodeError:
                    continue  # Skip invalid JSON
            
            if json_data_list != []:
                # if len(json_data_list) > 1:
                #     raise Exception("You tried to call tools more than once! Include only one tool call in your response.")
                for json_data in json_data_list:
                    name = json_data.get("name")
                    arguments = safe_parse_json(json_data.get("arguments"))
                    tool_calls.append(
                        ChatMessageToolCall(
                            id="".join(random.choices("0123456789", k=5)),
                            type="function",
                            function=ChatMessageToolCallFunction(name=name, arguments=arguments),
                        )
                    )
            else:
                match = None
                if "<tool_call>" in content_str:
                    match = re.search(r"<tool_call>(.*?)</tool_call>", content_str, flags=re.DOTALL)
                elif "Calling tools" in content_str:
                    # match = re.search(r"Calling tools:\s*(\[([\s\S])*\])", content_str, flags=re.DOTALL)
                    match = re.search(r"Calling tools:\n\[(.*)\]", content_str, flags=re.DOTALL)
                    if not match:
                        match = re.search(r"Calling tools:\\n\[(.*)\]", content_str, flags=re.DOTALL)
                if match:
                    content_str = match.group(1)
                    try:
                        # 1. Remove newline and quote marks
                        clean_str = content_str.strip()

                        # 2. Try using ast.literal_eval to parse
                        import ast
                        try:
                            clean_str = ast.literal_eval(clean_str)
                        except Exception:
                            pass

                        # 3. clean_str is a valid JSON
                        tool_call_data = json.loads(clean_str)
                        if ("function" in tool_call_data):
                            tool_call_data = tool_call_data["function"]
                        name = tool_call_data.get("name")
                        arguments = safe_parse_json(tool_call_data.get("arguments"))
                        tool_calls.append(
                            ChatMessageToolCall(
                                id="".join(random.choices("0123456789", k=5)),
                                type="function",
                                function=ChatMessageToolCallFunction(name=name, arguments=arguments),
                            )
                        )
                    except Exception:
                        try:
                            from ast import literal_eval
                            tool_call_data = literal_eval(content_str)
                            if ("function" in tool_call_data):
                                tool_call_data = tool_call_data["function"]
                            name = tool_call_data.get("name")
                            arguments = safe_parse_json(tool_call_data.get("arguments"))
                            tool_calls.append(
                                ChatMessageToolCall(
                                    id="".join(random.choices("0123456789", k=5)),
                                    type="function",
                                    function=ChatMessageToolCallFunction(name=name, arguments=arguments),
                                )
                            )
                        except Exception: 
                            pass
            if tool_calls == []:
                raise Exception('''Could not find a correct tool call with format {"name": ..., "arguments": ...} in your response!
                            Please include a correct tool call in your response with format {"name": ..., "arguments": ...} with no extra text around it.
                            The tool call must be parsable by json.loads. Ensure all braces {} are balanced.''')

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
        guided_json: Optional[bool] = False,
        tools_to_call_from: Optional[List[Tool]] = None,
        **kwargs,
    ) -> ChatMessage:
        import requests
        messages = self._truncate_inputs(messages)
        completion_kwargs = self._prepare_completion_kwargs(
            messages=messages,
            stop_sequences=stop_sequences,
            grammar=grammar,
            flatten_messages_as_text=True,
            **kwargs,
        )

        messages = completion_kwargs.pop("messages")
        stop_sequences = completion_kwargs.pop("stop", None)

        if tools_to_call_from is not None:
            tools_to_call_from = [get_tool_json_schema(tool) for tool in tools_to_call_from]

        json_schema = ToolCall.model_json_schema() if guided_json else None
        payload = {
            "messages": messages,
            "stop": stop_sequences,
            "max_tokens": self.max_completion_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "repitition_penalty": self.repitition_penalty,
            "guided_json": json_schema,
            "truncate_prompt_tokens": self.max_tokens
        }
        if is_unix_socket(self.api_url):
            out = requests_unixsocket.post(self.api_url, json=payload, timeout=6000, headers={"Content-Type": "application/json"})
        else:
            out = requests.post(self.api_url, json=payload, timeout=6000, headers={"Content-Type": "application/json"})
        if out.status_code != 200:
            raise Exception(f"Request failed with code {out.status_code}: {out.text}")        
        output = out.content.decode("utf-8")
        try:
            full_response = json.loads(output)
            output_text = full_response['choices'][0]['message']
        except Exception as e:
            raise Exception(f"Model returned unexpected format: {output}") from e

        self._last_input_token_count = full_response['usage']['prompt_tokens']
        self._last_output_token_count = full_response['usage']['completion_tokens']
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

        return ChatMessage.from_dict(
            full_response['choices'][0]['message'],
            raw={"out": output_text, "completion_kwargs": completion_kwargs},
            token_usage=TokenUsage(
                input_tokens=full_response['usage']['prompt_tokens'],
                output_tokens=full_response['usage']['completion_tokens'],
            ),
        )

    def _truncate_inputs(self, messages):
        # Keep only as many tokens as fit'
        tokens_per_message = 3 # for role, <|start|>, and <|end|>
        if messages[0].role == 'system':
            system_prompt = messages.pop(0)
            user_prompt = messages.pop(0)
            system_prompt_tokens = self.tokenizer.encode(system_prompt.content[0]['text'])
            user_prompt_tokens = self.tokenizer.encode(user_prompt.content[0]['text'])
        else:
            system_prompt = None
            user_prompt = messages.pop(0)
            system_prompt_tokens = []
            user_prompt_tokens = self.tokenizer.encode(user_prompt.content[0]['text'])
        
        num_tokens = 0
        num_tokens += len(system_prompt_tokens) + tokens_per_message
        num_tokens += len(user_prompt_tokens) + tokens_per_message
        trimmed = []
        for msg in reversed(messages):
            msg_tokens = self.tokenizer.encode(msg.content[0]['text'])
            if num_tokens + len(msg_tokens) + tokens_per_message <= self.max_tokens:
                trimmed.append(msg)
                num_tokens += len(msg_tokens) + tokens_per_message
            else:
                break
        trimmed.append(user_prompt)
        if system_prompt is not None:
            trimmed.append(system_prompt)
        return list(reversed(trimmed))

class LlamaCPPCompVLLMatibleClient:
    def __init__(self, api_url, *kwargs):
        self.client = VLLMModelClient(api_url, *kwargs)

    def completion(self, prompt):
        pass

__all__ = [
    "VLLMModelClient",
]
