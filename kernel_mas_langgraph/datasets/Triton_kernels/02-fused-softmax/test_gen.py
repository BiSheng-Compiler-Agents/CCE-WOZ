import numpy as np
import os
import argparse
from pathlib import Path

def softmax(x, axis=-1):
    x_max = np.max(x, axis=axis, keepdims=True)
    e_x = np.exp(x - x_max)
    return e_x / np.sum(e_x, axis=axis, keepdims=True)

def main(M, N, seed=0):
    np.random.seed(seed)

    input_data = np.random.randn(M, N).astype(np.float32)

    expected = softmax(input_data, axis=1).astype(np.float32)

    file_path = Path(__file__).parent
    input_path = file_path / "input_data"
    golden_path = file_path / "golden_data"
    os.makedirs(input_path, exist_ok=True)
    os.makedirs(golden_path, exist_ok=True)

    input_data.tofile(input_path / "input1.data")
    expected.tofile(golden_path / "expected.data")

    print(f"✅ Generated input and expected data for M={M}, N={N}")
    print(f"Input file: ./input_data/input1.data  ({input_data.size} floats)")
    print(f"Expected file: ./golden_data/expected.data  ({expected.size} floats)")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate softmax test data for CCE kernel")
    parser.add_argument("--M", type=int, required=True, help="Number of rows")
    parser.add_argument("--N", type=int, required=True, help="Number of columns")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    args = parser.parse_args()

    main(args.M, args.N, args.seed)
