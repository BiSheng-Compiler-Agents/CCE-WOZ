from smolagents import LiteLLMModel, ChatMessage, MessageRole, ChatMessageToolCall
from smolagents.models import ChatMessageToolCallFunction
import json
import re
import uuid

# def parse_json_blob(json_blob: str) -> tuple[dict[str, str], str]:
#     "Extracts the JSON blob from the input and returns the JSON data and the rest of the input."
#     try:
#         first_accolade_index = json_blob.find("{")
#         last_accolade_index = [a.start() for a in list(re.finditer("}", json_blob))][-1]
#         json_str = json_blob[first_accolade_index : last_accolade_index + 1]
#         json_data = json.loads(json_str, strict=False)
#         return json_data, json_blob[:first_accolade_index]
#     except IndexError:
#         raise ValueError("The model output does not contain any JSON blob.")
#     except json.JSONDecodeError as e:
#         place = e.pos
#         if json_blob[place - 1 : place + 2] == "},\n":
#             raise ValueError(
#                 "JSON is invalid: you probably tried to provide multiple tool calls in one action. PROVIDE ONLY ONE TOOL CALL."
#             )
        
#         # More fine grained search
#         pattern = r'''
#         \{
#         \s*"name"\s*:\s*"[^"]*"\s*,       # "name": "..."
#         \s*"arguments"\s*:\s*             # "arguments":
#         (?P<args>                         # capture group for arguments
#             \{                            # opening {
#                 (?:                       # non-capturing group for:
#                     [^{}"\\]+             # - non-brace, non-quote, non-backslash
#                     |"([^"\\]|\\.)*"      # - quoted strings with escapes
#                     |\\.|                 # - escaped chars or any single char
#                     \{(?:[^{}]|\\.|"([^"\\]|\\.)*")*\}  # optional nested brace content
#                 )*
#             \}                            # closing }
#         )
#         \s*\}                             # closing outer }
#         '''
#         matches = re.finditer(pattern, json_blob, flags=re.DOTALL)
#         try:
#             json_str = [match.group() for match in matches][-1]
#             json_str_start = [match.start() for match in matches][-1]
#         except IndexError:
#             raise Exception(e)
#         try:
#             json_data = json.loads(json_str, strict=False)
#             return json_data, json_blob[:json_str_start]
#         except json.JSONDecodeError as e:
#             place = e.pos
#             raise ValueError(
#                 f"The JSON blob you used is invalid due to the following error: {e}.\n"
#                 f"JSON blob was: {json_blob}, decoding failed on that specific part of the blob:\n"
#                 f"'{json_blob[place - 4 : place + 5]}'."
#             )
        
def parse_json_blob(json_blob: str) -> tuple[dict[str, str]]:  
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

    # Extract {} Blocks
    num_open = len(re.findall("{", json_blob))
    num_close = len(re.findall("}", json_blob))
    if num_open != num_close:
        raise Exception(f"The number of '{{' does not match the number of '}}' in your response! Found {num_open} '{{' characters and {num_close} '}}' characters.")
    candidates = find_blocks(json_blob)

    # choose {} blocks that are like {"name": ..., "arguments": ...}
    json_data_list = []
    for block in candidates:
        try:
            data = json.loads(block)
            if isinstance(data, dict) and "name" in data and "arguments" in data:
                json_data_list.append(data)
        except json.JSONDecodeError:
            continue  # Skip invalid JSON
    
    if len(json_data_list) > 1:
        raise Exception("You tried to call tools more than once! Include only one tool call in your response.")
    if not json_data_list:
        raise Exception('''Could not find any tool call with format {"name": ..., "arguments": ...} in your response!
                        Please include a correct tool call in your response where each new line is replaced with \\n character.''')
    
    json_data = json_data_list[-1]

    return json_data

def parse_json_if_needed(arguments: str | dict) -> str | dict:
    if isinstance(arguments, dict):
        return arguments
    else:
        try:
            return json.loads(arguments)
        except Exception:
            return arguments

def get_tool_call_from_text(text: str, tool_name_key: str, tool_arguments_key: str) -> ChatMessageToolCall:
    tool_call_dictionary = parse_json_blob(text)
    try:
        tool_name = tool_call_dictionary[tool_name_key]
    except Exception as e:
        raise ValueError(
            f"Key {tool_name_key=} not found in the generated tool call. Got keys: {list(tool_call_dictionary.keys())} instead"
        ) from e
    tool_arguments = tool_call_dictionary.get(tool_arguments_key, None)
    if isinstance(tool_arguments, str):
        tool_arguments = parse_json_if_needed(tool_arguments)
    return ChatMessageToolCall(
        id=str(uuid.uuid4()),
        type="function",
        function=ChatMessageToolCallFunction(name=tool_name, arguments=tool_arguments),
    )

class LiteLLMModelv2(LiteLLMModel):
    def __init__(self, model_id = None, api_base = None, api_key = None, custom_role_conversions = None, flatten_messages_as_text = None, **kwargs):
        super().__init__(model_id, api_base, api_key, custom_role_conversions, flatten_messages_as_text, **kwargs)

    def parse_tool_calls(self, message: ChatMessage) -> ChatMessage:
        """Sometimes APIs do not return the tool call as a specific object, so we need to parse it."""
        message.role = MessageRole.ASSISTANT  # Overwrite role if needed
        if not message.tool_calls:
            assert message.content is not None, "Message contains no content and no tool calls"
            message.tool_calls = [
                get_tool_call_from_text(message.content, self.tool_name_key, self.tool_arguments_key)
            ]
        assert len(message.tool_calls) > 0, "No tool call was found in the model output"
        for tool_call in message.tool_calls:
            tool_call.function.arguments = parse_json_if_needed(tool_call.function.arguments)
        return message