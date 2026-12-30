"""Conversion helpers shared by the symbolic cost and dynamics models."""

import numpy as np
import sympy as sy


def lambdify_tensor(args, tensor):
    """Compile squeezed Hessians on SymPy 1.13 and 1.14.

    SymPy 1.13 cannot print rank-three arrays for NumPy, while 1.14
    cannot lambdify an object ndarray. Nested lists work in both.
    """
    evaluate = sy.lambdify(args, np.squeeze(tensor).tolist(), "numpy")

    def derivative(*values):
        return np.asarray(evaluate(*values))

    return derivative
