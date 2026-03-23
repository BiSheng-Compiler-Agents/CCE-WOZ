import helion
import helion.language as hl
import torch

@helion.kernel(
    config=helion.Config(block_sizes=[128]),  # Tiling over rows
    static_shapes=True,
)
def softmax_kernel(
    output_ptr, 
    input_ptr, 
    input_row_stride, 
    output_row_stride, 
    n_rows, 
    n_cols, 
    BLOCK_SIZE: hl.constexpr,
    num_stages: hl.constexpr
):
    # Process each row
    for row_idx in hl.tile(n_rows):
        # Directly access the row data using tensor indexing
        # The row is accessed through the tensor view
        row = input_ptr[row_idx, :]

        # Compute max value for numerical stability using torch.amax
        row_max = torch.amax(row, dim=1, keepdim=True)
        row_minus_max = row - row_max
        
        # Apply exponential
        numerator = torch.exp(row_minus_max)
        
        # Compute sum of exponentials using torch.sum
        denominator = torch.sum(numerator, dim=1, keepdim=True)
        
        # Compute softmax output
        softmax_output = numerator / denominator
        
        # Store output
        output_ptr[row_idx, :] = softmax_output


def run_kernel(output_ptr, 
               input_ptr, 
               input_row_stride, 
               output_row_stride, 
               n_rows, 
               n_cols, 
               BLOCK_SIZE, 
               num_stages):
    softmax_kernel(output_ptr, 
                   input_ptr, 
                   input_row_stride, 
                   output_row_stride, 
                   n_rows, 
                   n_cols, 
                   BLOCK_SIZE, 
                   num_stages)