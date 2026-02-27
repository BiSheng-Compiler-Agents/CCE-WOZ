import helion
import helion.language as hl
import torch

@helion.kernel(config=helion.Config(block_sizes=[1]))
def add_kernel(x_ptr: torch.Tensor, y_ptr: torch.Tensor, output_ptr: torch.Tensor, n_elements, BLOCK_SIZE: tl.constexpr):
    # match pytorch broadcasting rules
    x_ptr, y_ptr = torch.broadcast_tensors(x_ptr, y_ptr)
    # tile will be a tuple of blocks
    for tile in hl.tile(output_ptr.size()):
        output_ptr[tile] = x_ptr[tile] + y_ptr[tile]

def run_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE):
   add_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE) 