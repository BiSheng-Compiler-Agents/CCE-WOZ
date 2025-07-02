"""
We need to have a hardcoded set of input & output array names of the polybench kernels
There is no easy way to identify the input & output array names from the code automatically
Input array variables are used to indicate independent variables for CBMC's engine (we let scalars have fixed values)
Output variables are used to check the equivalence of the original and transformed kernels
"""


# key: kernel name, val: input array names list
polybench_kernel_inputs = {
    'durbin': ['r'],
    'lu': ['A'],    # A is both input and output
    'gramschmidt': ['A'],
    'ludcmp': ['A', 'b'],
    'trisolv': ['L', 'b'],
    'cholesky': ['A'],  # A is both input and output
    'mvt': ['A', 'y_1', 'y_2'],
    'doitgen': ['A', 'C4'],     # A is both input and output
    '3mm': ['A', 'B', 'C', 'D'],
    '2mm': ['A', 'B', 'C', 'D'],    # D is both input and output
    'bicg': ['A', 'p', 'r'],
    'atax': ['A', 'x'],
    'gesummv': ['A', 'B', 'x'],
    'symm': ['A', 'B', 'C'],    # C is both input and output
    'syr2k': ['A', 'B', 'C'],    # C is both input and output
    'gemver': ['A', 'u1', 'u2', 'v1', 'v2', 'y', 'z'],  # A is both input and output
    'syrk': ['A', 'C'],    # C is both input and output
    'gemm': ['A', 'B', 'C'],    # C is both input and output
    'trmm': ['A'],
    'adi': ['u'],       # u is both input and output (other arrays p, v, q are temp variables used in the kernel)
    'heat-3d': ['A', 'B'],      # A, B are both inputs and outputs
    'jacobi-2d': ['A', 'B'],    # A, B are both inputs and outputs
    'seidel-2d': ['A'],     # A is both input and output
    'fdtd-2d': ['ex', 'ey', 'hz'],  # ex, ey, hz are all inputs and outputs
    'jacobi-1d': ['A', 'B'],    # A, B are both inputs and outputs
    'floyd-warshall': ['path'],     # path is both input and output
    'deriche': ['imgIn'],     # (y1,y2 are temp variables)
    'nussinov': ['seq'],
    'correlation': ['data'],
    'covariance': ['data']
}

# key: kernel name, val: output array name (string or list)
polybench_kernel_outputs = {
            'durbin': ['y'],
            'lu': ['A'],    # A is both input and output
            'gramschmidt': ['Q', 'R'],
            'ludcmp': ['x'],
            'trisolv': ['x'],
            'cholesky': ['A'],
            'mvt': ['x1', 'x2'],
            'doitgen': ['A'],
            '3mm': ['G'],
            '2mm': ['D'],
            'bicg': ['s', 'q'],
            'atax': ['y'],
            'gesummv': ['y'],
            'symm': ['C'],
            'syr2k': ['C'],
            'gemver': ['x', 'w', 'A'],
            'syrk': ['C'],
            'gemm': ['C'],
            'trmm': ['B'],
            'adi': ['u'],
            'heat-3d': ['A', 'B'],
            'jacobi-2d': ['A', 'B'],
            'seidel-2d': ['A'],
            'fdtd-2d': ['ex', 'ey', 'hz'],
            'jacobi-1d': ['A', 'B'],
            'floyd-warshall': ['path'],
            'deriche': ['imgOut'],
            'nussinov': ['table'],
            'correlation': ['corr'],
            'covariance': ['cov']
}

# key: kernel name, val: small dataset sizes for CBMC verification
polybench_sizes_small = {
    'durbin': [('N', 4)],
    'lu': [('N', 4)],
    'gramschmidt': [('M', 4), ('N', 5)],
    'ludcmp': [('N', 4)],
    'trisolv': [('N', 4)],
    'cholesky': [('N', 4)],
    'mvt': [('N', 4)],
    'doitgen': [('NR', 4), ('NQ', 5), ('NP', 6)],
    '3mm': [('NI', 4), ('NJ', 5), ('NK', 6), ('NL', 7), ('NM', 8)],
    '2mm': [('NI', 4), ('NJ', 5), ('NK', 6), ('NL', 7)],
    'bicg': [('N', 5), ('M', 4)],
    'atax': [('M', 4), ('N', 5)],
    'gesummv': [('N', 4)],
    'symm': [('M', 4), ('N', 5)],
    'syr2k': [('N', 5), ('M', 4)],
    'gemver': [('N', 4)],
    'syrk': [('N', 5), ('M', 4)],
    'gemm': [('NI', 4), ('NJ', 5), ('NK', 6)],
    'trmm': [('M', 4), ('N', 5)],
    'adi': [('N', 4), ('TSTEPS', 3)],
    'heat-3d': [('N', 4), ('TSTEPS', 3)],
    'jacobi-2d': [('N', 4), ('TSTEPS', 3)],
    'seidel-2d': [('N', 4), ('TSTEPS', 3)],
    'fdtd-2d': [('TMAX', 3), ('NX', 4), ('NY', 5)],
    'jacobi-1d': [('N', 4), ('TSTEPS', 3)],
    'floyd-warshall': [('N', 4)],
    'deriche': [('W', 6), ('H', 4)],
    'nussinov': [('N', 4)],
    'correlation': [('N', 6), ('M', 4)],
    'covariance': [('N', 6), ('M', 4)],         # Debugging
}

# key: kernel name, val: medium dataset sizes for CBMC verification
polybench_sizes_medium = {
    'durbin': [('N', 4)],
    'lu': [('N', 4)],
    'gramschmidt': [('M', 4), ('N', 5)],
    'ludcmp': [('N', 4)],
    'trisolv': [('N', 4)],
    'cholesky': [('N', 4)],
    'mvt': [('N', 8)],      # xxxx
    'doitgen': [('NR', 4), ('NQ', 5), ('NP', 6)],
    '3mm': [('NI', 4), ('NJ', 5), ('NK', 6), ('NL', 7), ('NM', 8)],
    '2mm': [('NI', 4), ('NJ', 5), ('NK', 6), ('NL', 7)],
    'bicg': [('N', 8), ('M', 9)],   # xxxxx
    'atax': [('M', 8), ('N', 9)],   # xxxxx
    'gesummv': [('N', 4)],
    'symm': [('M', 4), ('N', 5)],
    'syr2k': [('N', 9), ('M', 8)],      # xxxxx
    'gemver': [('N', 16)],       # xxxxx
    'syrk': [('N', 9), ('M', 8)],   # xxxxx
    'gemm': [('NI', 4), ('NJ', 5), ('NK', 6)],
    'trmm': [('M', 4), ('N', 5)],
    'adi': [('N', 4), ('TSTEPS', 3)],
    'heat-3d': [('N', 4), ('TSTEPS', 3)],
    'jacobi-2d': [('N', 4), ('TSTEPS', 3)],
    'seidel-2d': [('N', 4), ('TSTEPS', 3)],
    'fdtd-2d': [('TMAX', 3), ('NX', 4), ('NY', 5)],
    'jacobi-1d': [('N', 8), ('TSTEPS', 7)],      # xxxxx
    'floyd-warshall': [('N', 4)],
    'deriche': [('W', 6), ('H', 4)],
    'nussinov': [('N', 8)],     # xxxxx
    'correlation': [('N', 6), ('M', 4)],
    'covariance': [('N', 6), ('M', 4)],
}

# key: kernel name, val: medium dataset sizes for CBMC verification
polybench_sizes_medium_odd = {
    'durbin': [('N', 5)],
    'lu': [('N', 5)],
    'gramschmidt': [('M', 5), ('N', 7)],
    'ludcmp': [('N', 5)],
    'trisolv': [('N', 5)],
    'cholesky': [('N', 5)],
    'mvt': [('N', 9)],      # xxxx
    'doitgen': [('NR', 5), ('NQ', 7), ('NP', 9)],
    '3mm': [('NI', 5), ('NJ', 7), ('NK', 9), ('NL', 11), ('NM', 13)],
    '2mm': [('NI', 5), ('NJ', 7), ('NK', 9), ('NL', 11)],
    'bicg': [('N', 5), ('M', 7)],   # xxxxx
    'atax': [('M', 5), ('N', 7)],   # xxxxx
    'gesummv': [('N', 7)],
    'symm': [('M', 5), ('N', 7)],
    'syr2k': [('N', 9), ('M', 7)],      # xxxxx
    'gemver': [('N', 15)],       # xxxxx
    'syrk': [('N', 15), ('M', 9)],   # xxxxx
    'gemm': [('NI', 5), ('NJ', 7), ('NK', 9)],
    'trmm': [('M', 5), ('N', 7)],
    'adi': [('N', 5), ('TSTEPS', 3)],
    'heat-3d': [('N', 5), ('TSTEPS', 3)],
    'jacobi-2d': [('N', 5), ('TSTEPS', 3)],
    'seidel-2d': [('N', 5), ('TSTEPS', 3)],
    'fdtd-2d': [('TMAX', 7), ('NX', 5), ('NY', 9)],
    'jacobi-1d': [('N', 9), ('TSTEPS', 7)],      # xxxxx
    'floyd-warshall': [('N', 5)],
    'deriche': [('W', 7), ('H', 5)],
    'nussinov': [('N', 7)],     # xxxxx
    'correlation': [('N', 7), ('M', 5)],
    'covariance': [('N', 7), ('M', 5)],
}
