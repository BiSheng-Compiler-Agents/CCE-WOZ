from langchain.messages import AIMessage
import json
import pickle as pkl
import os


# Custom encoder for datetime objects
class AIMessageEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, AIMessage):
            return obj.model_dump()
        return super().default(obj)


def write_agent_messages(agent: str, directory: str,
                         spans, include_hitl: bool = False) -> None:
    agent_spans = []
    flag = False
    for s in spans:
        if s['name'].lower() == f'{agent.lower()} model':
            message_dict = json.loads(s['attributes']['output.value'])
            ai_message_dict = message_dict['generations'][0][0]['message']['kwargs']
            tool_calls = ai_message_dict['tool_calls']
            if any([x['name'] in ['Episode', 'PatchDoc'] for x in tool_calls]):
                continue
            agent_spans.append(s)
            flag = True

        if include_hitl:
            outputs = s['attributes'].get('output.value', 'null')
            outputs_dict = None
            try:
                outputs_dict = json.loads(outputs)
            except json.decoder.JSONDecodeError:
                pass
            if flag and s['name'].lower() == 'humanintheloopmiddleware.after_model' \
                    and outputs_dict:
                last_span = agent_spans[-1]
                message_dict = json.loads(last_span['attributes']['output.value'])
                ai_message_dict = message_dict['generations'][0][0]['message']['kwargs']
                ai_message_dict['tool_calls'] = outputs_dict['messages'][0]['tool_calls']
                last_span['attributes']['output.value'] = json.dumps(message_dict)
                flag = False

    agent_messages = []
    for s in agent_spans:
        message_dict = json.loads(s['attributes']['output.value'])
        ai_message_dict = message_dict['generations'][0][0]['message']['kwargs']
        content = ai_message_dict['content']
        tool_calls = ai_message_dict['tool_calls']
        usage_metadata = ai_message_dict['usage_metadata']
        message = AIMessage(content=content, tool_calls=tool_calls, usage_metadata=usage_metadata)
        agent_messages.append(message)
    with open(os.path.join(directory, f'{agent.lower()}_messages.pkl'), 'wb') as f:
        pkl.dump(agent_messages, f)


def read_agent_messages(agent: str, directory: str) -> list[AIMessage]:
    file_path = os.path.join(directory, f'{agent.lower()}_messages.pkl')
    with open(file_path, 'rb') as f:
        agent_messages = pkl.load(f)

    return agent_messages
