from typing import *

from verify.verifier_chain import VerifierChain
from utils.transform_detector import TransformDetector
from optimizer.llm_optimizer import LLMOptimizer
from generator.llm_generator import LLMGenerator
from utils.logger import Logger, LogLevel


class LoopTransformer:
    def __init__(self, logger: Logger, optimizer: LLMOptimizer, generator: LLMGenerator, transform_detector: TransformDetector,
                 verifier_chain: VerifierChain = None, max_tries: int = 10):
        self.logger = logger
        self.optimizer = optimizer
        self.generator = generator
        self.transform_detector = transform_detector
        self.verifier_chain = verifier_chain
        self.max_tries = max_tries

    def transform(self, code: str, **kwargs) -> dict:
        was_transformed = None
        verifier_status_optimization = None
        syntax_verification_status_optimization = None
        alive2_verification_status_optimization = None
        cbmc_verification_status_optimization = None
        llm_verification_status_optimization = None
        verifier_status_generation = None
        syntax_verification_status_generation = None
        alive2_verification_status_generation = None
        cbmc_verification_status_generation = None
        llm_verification_status_generation = None
        try:
            optimized_code = ""
            generated_code = ""
            verification_feedback_optimization = ''
            verification_feedback_generation = ''
            for i in range(self.max_tries):
                self.logger.log(f"========== LoopTransformer. Starting try #: {i + 1} ==========\n", print_to_console=True)

                # ToDo: Use the "syntax_verification_status", "llm_verification_status", "explanation" vales
                #  in the verification_result to form the feedback to the optimizer
                if self.optimizer:
                    optimized_code = self.optimizer.optimize(code, i == 0, verification_feedback_optimization, optimized_code)
                    was_transformed = self.transform_detector.is_transformed(code, optimized_code)
                    verification_feedback_optimization, \
                    verifier_status_optimization, \
                    syntax_verification_status_optimization, \
                    alive2_verification_status_optimization, \
                    cbmc_verification_status_optimization, \
                    llm_verification_status_optimization = self.verify(code, optimized_code, **kwargs)
                else:
                    verifier_status_optimization = True
                if self.generator:
                    generated_code = self.generator.generate(code, i == 0, verification_feedback_generation, generated_code)
                    verification_feedback_generation, \
                    verifier_status_generation, \
                    syntax_verification_status_generation, \
                    alive2_verification_status_generation, \
                    cbmc_verification_status_generation, \
                    llm_verification_status_generation = self.verify(code, generated_code, **kwargs)
                else:
                    verifier_status_generation = True

                self.logger.log(f"========== LoopTransformer. Finished try #: {i + 1} ==========\n")

                if verifier_status_generation and verifier_status_optimization:  # Success
                    return {"status": True,
                            "was transformed": was_transformed,
                            "transformed_code": optimized_code,
                            "# tries": i + 1,
                            'verifier_status_optimization': verifier_status_optimization,
                            'syntax_verification_status_optimization': syntax_verification_status_optimization,
                            'alive2_verification_status_optimization': alive2_verification_status_optimization,
                            'cbmc_verification_status_optimization': cbmc_verification_status_optimization,
                            'llm_verification_status_optimization': llm_verification_status_optimization,
                            "explanation_optimization": verification_feedback_optimization, 
                            'verifier_status_generation': verifier_status_generation,
                            'syntax_verification_status_generation': syntax_verification_status_generation,
                            'alive2_verification_status_generation': alive2_verification_status_generation,
                            'cbmc_verification_status_generation': cbmc_verification_status_generation,
                            'llm_verification_status_generation': llm_verification_status_generation,
                            "explanation_generation": verification_feedback_generation}


            # Verification failed after max_tries
            self.logger.log(f"LoopTransformer. All {self.max_tries} tries failed [Returning the status = False] ==========\n")

            return {"status": False,
                    "was transformed": False,
                    "transformed_code": code,
                    "# tries": self.max_tries,
                    'verifier_status_optimization': verifier_status_optimization,
                    'syntax_verification_status_optimization': syntax_verification_status_optimization,
                    'alive2_verification_status_optimization': alive2_verification_status_optimization,
                    'cbmc_verification_status_optimization': cbmc_verification_status_optimization,
                    'llm_verification_status_optimization': llm_verification_status_optimization,
                    'verifier_status_generation': verifier_status_generation,
                    'syntax_verification_status_generation': syntax_verification_status_generation,
                    'alive2_verification_status_generation': alive2_verification_status_generation,
                    'cbmc_verification_status_generation': cbmc_verification_status_generation,
                    'llm_verification_status_generation': llm_verification_status_generation,
                    'explanation': f'All {self.max_tries} tries failed'}

        except Exception as e:
            self.logger.log(f'Transformation failed! [Returning the status = False] \n{e}', LogLevel.ERROR)
            return {"status": False,
                    "was transformed": was_transformed,
                    "transformed_code": code,
                    "# tries": self.max_tries,
                    'verifier_status_optimization': verifier_status_optimization,
                    'syntax_verification_status_optimization': syntax_verification_status_optimization,
                    'alive2_verification_status_optimization': alive2_verification_status_optimization,
                    'cbmc_verification_status_optimization': cbmc_verification_status_optimization,
                    'llm_verification_status_optimization': llm_verification_status_optimization,
                    'verifier_status_generation': verifier_status_generation,
                    'syntax_verification_status_generation': syntax_verification_status_generation,
                    'alive2_verification_status_generation': alive2_verification_status_generation,
                    'cbmc_verification_status_generation': cbmc_verification_status_generation,
                    'llm_verification_status_generation': llm_verification_status_generation,
                    'explanation': f'Error in transformer loop'}
        
    def verify(self, original_code: str, agent_output: str, **kwargs) -> Tuple[str, bool, bool, bool, bool, bool]:
        verification_result = self.verifier_chain.verify(original_code, agent_output, **kwargs)
        verification_feedback = verification_result["explanation"]
        verifier_status = verification_result["status"]
        syntax_verification_status = verification_result["syntax_verification_status"]
        alive2_verification_status = verification_result["alive2_verification_status"]
        cbmc_verification_status = verification_result["cbmc_verification_status"]
        llm_verification_status = verification_result["llm_verification_status"]

        return verification_feedback, verifier_status, syntax_verification_status, alive2_verification_status, cbmc_verification_status, llm_verification_status