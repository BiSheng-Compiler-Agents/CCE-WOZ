# Triton kernel to multiply each element in the source tensor by a constant exponent compensator
@triton.jit
def mul_kernel(src, dst, BLOCK_SIZE: tl.constexpr):
    # Define a constant exponent compensator
    exponent_compensator: tl.constexpr = 2.0 ** (5)
    # Calculate the indices for the current program ID
    idxs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    # Load elements from the source tensor
    x = tl.load(src + idxs)
    # Multiply each element by the exponent compensator
    y = x * exponent_compensator
    # Store the result in the destination tensor
    tl.store(dst + idxs, y)

