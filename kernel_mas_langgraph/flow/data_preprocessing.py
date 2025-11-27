import sys
sys.path.insert(0, '.')

import os
from kernel_mas.src.utils import parse_pdf
from kernel_mas import DATASET_PATH
import json
from transformers import AutoTokenizer, Qwen2TokenizerFast

def main():
    scalar_pdf_path = os.path.join(DATASET_PATH, 'documents/DaVinci_AIC_V300_ISA_main_scalar.pdf')
    vector_pdf_path = os.path.join(DATASET_PATH, 'documents/DaVinci_AIC_V300_ISA_vector_thread.pdf')
    parse_pdf(scalar_pdf_path)
    parse_pdf(vector_pdf_path)

    dirname = os.path.dirname(scalar_pdf_path)
    basename = os.path.basename(scalar_pdf_path).split('.')[0]
    scalar_json_path = os.path.join(dirname, f'{basename}.json')
    with open(scalar_json_path, 'r') as f:
        scalar_json = json.load(f)

    scalar_dataset = []
    for page, text in scalar_json.items():
        new_text = '\n'.join(text.split('\n')[4:-1])
        scalar_dataset += [{"text": new_text}]
    
    with open(os.path.join(dirname, f'{basename}.jsonl'), 'w') as f:
        for item in scalar_dataset:
            f.write(json.dumps(item) + "\n")

    dirname = os.path.dirname(vector_pdf_path)
    basename = os.path.basename(vector_pdf_path).split('.')[0]
    vector_json_path = os.path.join(dirname, f'{basename}.json')
    with open(vector_json_path, 'r') as f:
        vector_json = json.load(f)

    vector_dataset = []
    for page, text in vector_json.items():
        new_text = '\n'.join(text.split('\n')[7:])
        vector_dataset += [{"text": new_text}]
    
    with open(os.path.join(dirname, f'{basename}.jsonl'), 'w') as f:
        for item in scalar_dataset:
            f.write(json.dumps(item) + "\n")

if __name__ == "__main__":
    main()