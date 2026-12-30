"""Conversion helpers shared by the symbolic cost and dynamics models."""


def squeeze_tensor(tensor):
    """Keep derivatives symbolic until lambdify, including scalar derivatives."""
    shape = tuple(dim for dim in tensor.shape if dim != 1)
    return tensor.reshape(*shape) if shape else tensor[tuple(0 for _ in tensor.shape)]
