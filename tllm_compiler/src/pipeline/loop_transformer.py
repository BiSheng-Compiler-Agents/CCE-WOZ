from typing import *

from verify.verifier_chain import VerifierChain
from utils.transform_detector import TransformDetector
from optimizer.llm_optimizer import LLMOptimizer
from utils.logger import Logger, LogLevel


class LoopTransformer:
    def __init__(self, logger: Logger, optimizer: LLMOptimizer, transform_detector: TransformDetector,
                 verifier_chain: VerifierChain = None, max_tries: int = 10):
        self.logger = logger
        self.optimizer = optimizer
        self.transform_detector = transform_detector
        self.verifier_chain = verifier_chain
        self.max_tries = max_tries

    def transform(self, code: str, **kwargs) -> dict:
        was_transformed = False
        verifier_status = False
        syntax_verification_status = False
        alive2_verification_status = False
        cbmc_verification_status = False
        llm_verification_status = False
        try:
            optimized_code = ""
            verification_feedback = ''
            for i in range(self.max_tries):
                self.logger.log(f"========== LoopTransformer. Starting try #: {i + 1} ==========\n", print_to_console=True)

                # ToDo: Use the "syntax_verification_status", "llm_verification_status", "explanation" vales
                #  in the verification_result to form the feedback to the optimizer
                optimized_code = self.optimizer.optimize(code, i == 0, verification_feedback, optimized_code)
                was_transformed = self.transform_detector.is_transformed(code, optimized_code)

                verification_result = self.verifier_chain.verify(code, optimized_code, **kwargs)

                verification_feedback = verification_result["explanation"]

                self.logger.log(f"========== LoopTransformer. Finished try #: {i + 1} ==========\n")

                verifier_status = verification_result["status"]
                syntax_verification_status = verification_result["syntax_verification_status"]
                alive2_verification_status = verification_result["alive2_verification_status"]
                cbmc_verification_status = verification_result["cbmc_verification_status"]
                llm_verification_status = verification_result["llm_verification_status"]
                if verifier_status:  # Success
                    return {"status": True, "was transformed": was_transformed, "transformed_code": optimized_code,
                            "# tries": i + 1, 'verifier_status': verifier_status, 'syntax_verification_status': syntax_verification_status,
                            'alive2_verification_status': alive2_verification_status, 'cbmc_verification_status': cbmc_verification_status,
                            'llm_verification_status': llm_verification_status, "explanation": verification_feedback}

            # Verification failed after max_tries
            self.logger.log(f"LoopTransformer. All {self.max_tries} tries failed [Returning the status = False] ==========\n")

            return {"status": False, "was transformed": False, "transformed_code": code, "# tries": self.max_tries,
                    'verifier_status': verifier_status, 'syntax_verification_status': syntax_verification_status,
                    'alive2_verification_status': alive2_verification_status, 'cbmc_verification_status': cbmc_verification_status,
                    'llm_verification_status': llm_verification_status, 'explanation': f'All {self.max_tries} tries failed'}

        except Exception as e:
            self.logger.log(f'Transformation failed! [Returning the status = False] \n{e}', LogLevel.ERROR)
            return {"status": False, "was transformed": was_transformed, "transformed_code": code, "# tries": self.max_tries,
                    'verifier_status': verifier_status, 'explanation': f'Error in transformer loop'}
