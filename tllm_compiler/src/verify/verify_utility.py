from typing import Union, List
def extract_is_equivalent(response: Union[str, List[str]]) -> str:
    response = response.lower()
    if any(s in response for s in ['not_equivalent', 'not equivalent', 'not functionally equivalent']):
        return 'NOT_EQUIVALENT'
    elif any(s in response for s in ['equivalent']):
        return 'EQUIVALENT'
    else:
        return 'CANNOT_EXTRACT'


def extract_confidence_level(response: str) -> str:
    response.lower()
    if 'confidence' not in response:
        return ''
    for word in ['low', 'medium', 'high']:
        return word.upper()
