"""Output color spaces (registry, matrices, transfer functions) and encodings such as CIELAB."""

from .spaces import OUTPUT_SPACES, OutputSpace, get_output_space, matrix_to_pcs, prophoto_to, register_output_space

__all__ = ["OUTPUT_SPACES", "OutputSpace", "get_output_space", "matrix_to_pcs", "prophoto_to",
           "register_output_space"]
