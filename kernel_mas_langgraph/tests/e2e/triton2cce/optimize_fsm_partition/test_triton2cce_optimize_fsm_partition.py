import pytest 
from kernel_mas_langgraph.flow.run_kernel_mas import main_wrapper
from kernel_mas_langgraph.src.utils import read_agent_messages, write_agent_messages, AIMessageEncoder
from kernel_mas_langgraph import CONFIG_PATH, OUTPUT_PATH
import json
import os
from zoneinfo import ZoneInfo
from datetime import datetime
import json
from pathlib import Path
from phoenix.client import Client
import shutil

@pytest.fixture
def sample_data():
    directory = Path(__file__).parent
    manager_messages = read_agent_messages(agent='manager', directory=directory)
    translator_messages = read_agent_messages(agent='translator', directory=directory)
    translator_supervisor_messages = read_agent_messages(agent='translatorsupervisor', directory=directory)
    memory_translator_messages = read_agent_messages(agent='memorytranslator', directory=directory)
    optimizer_manager_messages = read_agent_messages(agent='optimizermanager', directory=directory)
    optimizer_messages = read_agent_messages(agent='optimizer', directory=directory)
    optimizer_supervisor_messages = read_agent_messages(agent='optimizersupervisor', directory=directory)
    debugger_messages = read_agent_messages(agent='debugger', directory=directory)
    tester_messages = read_agent_messages(agent='tester', directory=directory)

    with open(os.path.join(CONFIG_PATH, 'triton2cce/optimize_fsm_partition.json'), 'r') as f:
        config = json.load(f)

    # Replace Manager model
    config['params']['model']['class'] = 'CustomGenericFakeChatModel' 
    config['params']['model']['params'] = {"messages": manager_messages}
    managed_agents = config['params']['managed_agents']

    # Replace Translator model
    translator = list(filter(lambda x: x["class"].lower() == "translator", managed_agents))[0]
    translator['params']['model']['class'] = 'CustomGenericFakeChatModel' 
    translator['params']['model']['params'] = {"messages": translator_messages}

    # Replace Translator Supervisor model
    translator_middlewares = translator['params']['middlewares']
    translator_supervisor_middleware = list(filter(lambda x: x["class"].lower() == "supervisor", translator_middlewares))[0]
    translator_supervisor_middleware["params"]["model_config"]['class'] = 'CustomGenericFakeChatModel' 
    translator_supervisor_middleware["params"]["model_config"]['params'] = {"messages": translator_supervisor_messages}

    # Replace MemoryTranslator model
    memory_translator = list(filter(lambda x: x["class"].lower() == "memorytranslator", managed_agents))[0]
    memory_translator['params']['model']['class'] = 'CustomGenericFakeChatModel' 
    memory_translator['params']['model']['params'] = {"messages": memory_translator_messages}

    # Replace Optimizer Manager model
    optimizer_manager = list(filter(lambda x: x["class"].lower() == "optimizermanager", managed_agents))[0]
    optimizer_manager['params']['model']['class'] = 'CustomGenericFakeChatModel' 
    optimizer_manager['params']['model']['params'] = {"messages": optimizer_manager_messages}
    optimizer_manager_managed_agents = optimizer_manager['params']['managed_agents']

    # Replace Optimizer model
    optimizer = list(filter(lambda x: x["class"].lower() == "optimizer", optimizer_manager_managed_agents))[0]
    optimizer['params']['model']['class'] = 'CustomGenericFakeChatModel' 
    optimizer['params']['model']['params'] = {"messages": optimizer_messages}
    optimizer_managed_agents = optimizer['params']['managed_agents']

    # Replace Optimizer Supervisor model
    optimizer_middlewares = optimizer['params']['middlewares']
    optimizer_supervisor_middleware = list(filter(lambda x: x["class"].lower() == "supervisor", optimizer_middlewares))[0]
    optimizer_supervisor_middleware["params"]["model_config"]['class'] = 'CustomGenericFakeChatModel' 
    optimizer_supervisor_middleware["params"]["model_config"]['params'] = {"messages": optimizer_supervisor_messages}

    # Replace Debugger model
    debugger = list(filter(lambda x: x["class"].lower() == "debugger", optimizer_managed_agents))[0]
    debugger['params']['model']['class'] = 'CustomGenericFakeChatModel' 
    debugger['params']['model']['params'] = {"messages": debugger_messages}

    # No need to initilize debugger tester here
    # No data for debugger or debugger's tester is available

    # Replace Tester model
    tester = list(filter(lambda x: x["class"].lower() == "tester", optimizer_managed_agents))[0]
    tester['params']['model']['class'] = 'CustomGenericFakeChatModel' 
    tester['params']['model']['params'] = {"messages": tester_messages}

    # pop hitl middleware from tester otherwise test will halt and fail
    tester_middlewares = tester['params']['middlewares']
    hitl_middleware = list(filter(lambda x: x["class"].lower() == "humanintheloopmiddleware", tester_middlewares))[0]
    tester_middlewares.remove(hitl_middleware)

    # set prompt optimizer to null
    config['globals']['prompt_optimizer'] = None

    # set episodes extraction to False
    config['globals']['extract_episodes'] = False

    with open(os.path.join(CONFIG_PATH, 'triton2cce/optimize_fsm_partition_fake.json'), 'w') as f:
        json.dump(config, f, cls=AIMessageEncoder, indent=4)

    # Set agent logger level to -1 and turn off tracing
    os.environ['VERBOSITY'] = '-1'
    os.environ['NO_TRACING'] = '1'

    return {
        "kernel_path": 'Triton_kernels/fused_softmax/fused_softmax_kernel.py',
        "experiment": 'test',
        "config": 'triton2cce/optimize_fsm_partition_fake.json',
        "resume": False,
        "dsl": 'cce',
        "prohibited_kernels": ['fused_softmax']
    }

def test_fs_optimize_fsm(sample_data):
    main_wrapper(sample_data["kernel_path"],
                 sample_data["experiment"],
                 sample_data["config"],
                 sample_data["resume"],
                 sample_data["dsl"],
                 sample_data["prohibited_kernels"]
                 )
    kernel_dir = os.path.dirname(sample_data["kernel_path"])
    kernel_name = os.path.basename(sample_data["kernel_path"]).split('.')[0]
    out_dir =  os.path.join(OUTPUT_PATH,
                            sample_data["experiment"],
                            kernel_dir)
    output_path = os.path.join(out_dir,
                               f'{kernel_name}_optimizer_manager.cce'
                               )
    
    # Cleanup
    os.remove(os.path.join(CONFIG_PATH, sample_data["config"]))
    condition = os.path.exists(output_path)
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)

    assert condition

if __name__ == "__main__":
    os.environ["PHOENIX_BASE_URL"] = "http://localhost:6006"
    client = Client()
    spans = client.spans.get_spans(project_identifier='kernel_mas',
                           start_time=datetime(2026, 3, 24, 16, 26, 0, tzinfo=ZoneInfo('America/New_York')),
                           end_time=datetime(2026, 3, 24, 17, 48, 0, tzinfo=ZoneInfo('America/New_York')),
                           limit=10000)
    directory = Path(__file__).parent
    spans.reverse()
    write_agent_messages(agent='manager', directory=directory, spans=spans)
    write_agent_messages(agent='translator', directory=directory, spans=spans)
    write_agent_messages(agent='translatorsupervisor', directory=directory, spans=spans)
    write_agent_messages(agent='memorytranslator', directory=directory, spans=spans)
    write_agent_messages(agent='optimizer', directory=directory, spans=spans)
    write_agent_messages(agent='tester', directory=directory, spans=spans)
    write_agent_messages(agent='debugger', directory=directory, spans=spans)  
    write_agent_messages(agent='optimizersupervisor', directory=directory, spans=spans)
    write_agent_messages(agent='optimizermanager', directory=directory, spans=spans)


