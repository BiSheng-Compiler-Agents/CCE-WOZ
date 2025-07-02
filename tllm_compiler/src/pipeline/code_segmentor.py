from typing import *
from enum import Enum
from pipeline.loop_extractor import LoopExtractor

class SEGMENT_TYPE(Enum):
    LOOP = 0

class CodeSegmentor:
    def __init__(self) -> None:
        self.extractors = {
            SEGMENT_TYPE.LOOP: LoopExtractor()
        }

    def segment(self, code: str, segment_type: Union[SEGMENT_TYPE, List[SEGMENT_TYPE]] = SEGMENT_TYPE.LOOP) -> List[Tuple[str, int, int]]:
        if isinstance(segment_type, list):
            segments = []
            for st in segment_type:
                segments.extend(self.extractors[st].extract(code))
        else:
            segments = self.extractors[segment_type].extract(code)

        # Filter out segments that do not contain kernel code (array inits, array prints etc)
        kernel_segments = [s for s in segments if self._segment_contains_kernel(s[0])]

        return kernel_segments

    def _segment_contains_kernel(self, segment: str) -> bool:
        return not(('init_array' in segment) or ('print_array' in segment))
