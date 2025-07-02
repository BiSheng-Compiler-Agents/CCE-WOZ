import traceback

import requests
from utils.logger import Logger, LogLevel
from verify.llm_verifier import LLMVerifier
from verify.syntax_verifier import SyntaxVerifier
from verify.alive2_verifier import Alive2Verifier
from verify.cbmc_verifier import CBMCVerifier
from typing import Dict


class VerifierChain:
    def __init__(self, syntax_verifier: SyntaxVerifier, alive2_verifier: Alive2Verifier,
                 cbmc_verifier: CBMCVerifier, llm_verifier: LLMVerifier, logger: Logger) -> None:
        self.logger = logger
        self.syntax_verifier = syntax_verifier
        self.alive2_verifier = alive2_verifier
        self.cbmc_verifier = cbmc_verifier
        self.llm_verifier = llm_verifier

    def verify(self, original_code: str, transformed_code: str, **kwargs) -> Dict:
        """
        The SyntaxVerifier needs the following context information,
        so it can replace the transformed code in the original source code and invoke the compiler correctly
         filename: source code file name
         segment_start, segment_end: to be able to replace the original code with transformed code
        """
        try:
            all_verif_result = {
                'status': False,
                'syntax_verification_status': False,
                'alive2_verification_status': False,
                'cbmc_verification_status': False,
                'llm_verification_status': False,
                'explanation': ''
            }

            self.logger.log(f'VerifierChain. Invoking the VerifierChain', LogLevel.INFO)

            test_name = kwargs['test_name']
            original_full_code = kwargs['original_full_code']
            segment_start = kwargs['segment_start']
            segment_end = kwargs['segment_end']
            dataset_path = kwargs['dataset_path']
            file_path = kwargs['file_path']
            file_dir = kwargs['file_dir']
            syntax_check_requirements = kwargs['syntax_check_requirements']

            # ------------------------- Syntax verification -------------------------
            if self.syntax_verifier:
                syntax_verif_result = self.syntax_verifier.verify(original_full_code, transformed_code, segment_start, segment_end, file_dir, syntax_check_requirements)
                self.logger.log(f'VerifierChain. syntax_verif_result: {syntax_verif_result}', LogLevel.INFO)
            else:
                syntax_verif_result = {'status': True, 'explanation': ''}

            if not syntax_verif_result['status']:
                all_verif_result['explanation'] = syntax_verif_result["compiler_stderr"]
                return all_verif_result

            all_verif_result['syntax_verification_status'] = True   # Syntax check step passed

            # ------------------------- alive2 verification -------------------------
            if self.alive2_verifier:
                alive2_verif_result = self.alive2_verifier.verify(original_full_code, transformed_code, segment_start, segment_end, test_name, dataset_path, file_path)
                self.logger.log(f'VerifierChain. alive2_verif_result: {alive2_verif_result}', LogLevel.INFO)
            else:
                alive2_verif_result = {'status': True, 'explanation': ''}

            if not alive2_verif_result['status']:
                all_verif_result['explanation'] = alive2_verif_result.get('explanation', 'Explanation not provided')
                return all_verif_result

            all_verif_result['alive2_verification_status'] = True  # Alive2 check step passed

            # ------------------------- CBMC verification -------------------------
            if self.cbmc_verifier:
                cbmc_verif_result = self.cbmc_verifier.verify(original_full_code, transformed_code, segment_start, segment_end, test_name, dataset_path, file_path, file_dir)
                self.logger.log(f'VerifierChain. cbmc_verif_result: {cbmc_verif_result}', LogLevel.INFO)
            else:
                cbmc_verif_result = {'status': True, 'explanation': ''}

            if not cbmc_verif_result['status']:
                all_verif_result['explanation'] = ('Symbolic execution determined that the transformed code '
                                                   'is not equivalent to the original code')
                return all_verif_result

            all_verif_result['cbmc_verification_status'] = True  # CBMC check step passed

            # ------------------------- LLM verification -------------------------
            if self.llm_verifier:
                llm_verif_result = self.llm_verifier.verify(original_code, transformed_code)
                self.logger.log(f'VerifierChain. llm_verif_result: {llm_verif_result}', LogLevel.INFO)
            else:   # Pipeline running without LLM verifier (pass through)
                llm_verif_result = {'status': True, 'explanation': ''}

            if not llm_verif_result['status']:
                all_verif_result['explanation'] = llm_verif_result['explanation']
                return all_verif_result

            all_verif_result['llm_verification_status'] = True   # LLM-based verification step passed

            # ------------------------- All verification steps were successful -------------------------
            self.logger.log(f'VerifierChain. all verification steps were successful: {syntax_verif_result}',LogLevel.INFO)
            all_verif_result['status'] = True
            return all_verif_result

        except Exception as e:
            self.logger.log(f'VerifierChain. Verification failed! [Returning status = False]\n{e}', LogLevel.ERROR)
            print(traceback.format_exc())       # ToDo: Remove
            return {'status': False, 'score': 0, 'explanation': None}
