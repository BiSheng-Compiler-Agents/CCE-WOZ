from typing import *
import random
import os
import numpy as np
import pandas as pd
from pipeline.binary_executor import BinaryExecutor
from pipeline.output_validator import PolyBenchCValidator, TSVCValidator
from pipeline.loop_transformer import LoopTransformer
from pipeline.code_segmentor import CodeSegmentor
from pipeline.dataset import PolyBenchC, Dataset, TSVC, Triton
from utils.logger import Logger
from utils.compiler import Compiler
from utils.default_parameters import *
from optimizer.llm_optimizer import LLMOptimizer, OptimizerStrategy
from generator.llm_generator import LLMGenerator, GeneratorStrategy
from optimizer.debugger_optimizer import DebuggerOptimizer
from verify.verifier_chain import VerifierChain
from verify.llm_verifier import LLMVerifier
from verify.syntax_verifier import SyntaxVerifier
from verify.alive2_verifier import Alive2Verifier
from verify.cbmc_verifier import CBMCVerifier
from utils.transform_detector import TransformDetector
from models.ollama_client import OllamaClient
from models.vllm_client import VLLMClient
import torch

def seed_everything() -> None:
    # Seeds all relevant libraries to ensure reproducibility.
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(SEED)
    pd.options.mode.chained_assignment = None


def create_llm_client(config: Dict, component: str, logger: Logger, port: int=DEFAULT_PORT) -> Union[OllamaClient, VLLMClient]:
    llm_client_type = config.get('llm_client_type', 'ollama')   # Default to Ollama when not specified in config file

    if component == 'optimizer':
        model_name = config['optimizer']['model']
    elif component == 'generator':
        model_name = config['generator']['model']
    elif component == 'verifier_chain':
        model_name = config['verifier_chain']['llm_verifier']['model']
    else:
        raise ValueError(f'Unsupported component: {component}')

    if llm_client_type == 'ollama':
        return OllamaClient(model_name, logger, port)
    elif llm_client_type == 'vllm':
        return VLLMClient(model_name, logger, port)
    else:
        raise ValueError(f'Unsupported LLM client type: {llm_client_type}')


def get_data(config: Dict) -> Dataset:
    if config['dataset'].lower() == 'polybenchc':
        return PolyBenchC()
    elif config['dataset'].lower() == 'tsvc':
        return TSVC()
    elif config['dataset'].lower() == 'triton':
        return Triton()
    raise 'Dataset not found!'


def get_segmentor() -> CodeSegmentor:
    return CodeSegmentor()


def get_loop_transformer(config: Dict, logger: Logger, optimizer_port: int=DEFAULT_PORT, generator_port: int=DEFAULT_PORT, verifier_port: int=DEFAULT_PORT) -> LoopTransformer:

    # -------------- Optimizer components --------------
    optimizer = None
    if config['optimizer']:
        optimizer_llm_client = create_llm_client(config, 'optimizer', logger, optimizer_port)
        if config['optimizer']['strategy'] == 'debugger':
            optimizer = DebuggerOptimizer(logger, optimizer_llm_client)
        else:
            optimizer_strategy = OptimizerStrategy[config['optimizer']['strategy'].upper()]
            optimizer = LLMOptimizer(logger, optimizer_strategy, optimizer_llm_client)
    # -------------- Generator components --------------
    generator = None
    if config['generator']:
        generator_llm_client = create_llm_client(config, 'generator', logger, generator_port)
        generator_strategy = GeneratorStrategy[config['generator']['strategy'].upper()]
        generator = LLMGenerator(logger, generator_strategy, generator_llm_client)

    # -------------- VerifierChain components --------------
    syntax_verifier = None
    try:
        if config['verifier_chain']['syntax_verifier']['enabled']:
            syntax_verifier = SyntaxVerifier(get_compiler(logger, config['compiler']), logger)
    except KeyError:
        raise Exception("You must specify a syntax specifier in the config file!")

    alive2_verifier = None
    if 'alive2_verifier' in config['verifier_chain'] and config['verifier_chain']['alive2_verifier']['enabled']:
        alive2_verifier = Alive2Verifier(logger)

    cbmc_verifier = None
    if 'cbmc_verifier' in config['verifier_chain'] and config['verifier_chain']['cbmc_verifier']['enabled']:
        cbmc_verifier = CBMCVerifier(logger)

    llm_verifier = None
    if config['verifier_chain']['llm_verifier']['enabled']:
        verifier_llm_client = create_llm_client(config, 'verifier_chain', logger, verifier_port)
        strategy_configs = config['verifier_chain']['llm_verifier']['strategy_configs']
        llm_verifier = LLMVerifier(verifier_llm_client, strategy_configs, logger)

    verifier_chain = VerifierChain(syntax_verifier, alive2_verifier, cbmc_verifier, llm_verifier, logger)

    # -------------- TransformDetector and the full LoopTransformer --------------
    transform_detector = TransformDetector(logger)
    loop_transformer = LoopTransformer(logger, optimizer, generator, transform_detector, verifier_chain, config['num attempts'])
    return loop_transformer


def get_syntax_verifier(compiler: Compiler, logger: Logger) -> SyntaxVerifier:
    return SyntaxVerifier(compiler, logger)


def get_compiler(logger: Logger, compiler: str) -> Compiler:
    return Compiler(logger, compiler)


def get_binary_executor(dataset_name: str) -> BinaryExecutor:
    return BinaryExecutor(dataset_name)


def get_output_validator(config: Dict, compiler: Compiler, logger: Logger) -> PolyBenchCValidator:
    if config['dataset'].lower() == 'polybenchc':
        return PolyBenchCValidator(compiler, logger)
    elif config['dataset'].lower() == 'tsvc':
        return TSVCValidator(compiler, logger)
    raise Exception('Not Implemented!')


def get_logger(config: Dict, config_name: str) -> Logger:
    return Logger(config, config_name)
