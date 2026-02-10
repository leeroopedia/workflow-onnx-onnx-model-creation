"""Step 1: Define Input/Output Specifications.

Creates ValueInfoProto objects that declare the tensor name, element data type,
and shape for each graph input and output.
"""

from __future__ import annotations

import logging
from typing import Sequence

from onnx import TensorProto, helper
from onnx.onnx_pb import ValueInfoProto

logger = logging.getLogger(__name__)

# Friendly mapping from string names to TensorProto data-type constants.
DTYPE_MAP: dict[str, int] = {
    "float": TensorProto.FLOAT,
    "float32": TensorProto.FLOAT,
    "float16": TensorProto.FLOAT16,
    "double": TensorProto.DOUBLE,
    "float64": TensorProto.DOUBLE,
    "int8": TensorProto.INT8,
    "int16": TensorProto.INT16,
    "int32": TensorProto.INT32,
    "int64": TensorProto.INT64,
    "uint8": TensorProto.UINT8,
    "uint16": TensorProto.UINT16,
    "uint32": TensorProto.UINT32,
    "uint64": TensorProto.UINT64,
    "bool": TensorProto.BOOL,
    "string": TensorProto.STRING,
    "complex64": TensorProto.COMPLEX64,
    "complex128": TensorProto.COMPLEX128,
    "bfloat16": TensorProto.BFLOAT16,
}


def resolve_dtype(dtype: int | str) -> int:
    """Convert a dtype specifier to a TensorProto enum value.

    Args:
        dtype: Either a TensorProto constant (int) or a string name like
            ``"float"``, ``"int64"``, etc.

    Returns:
        TensorProto data-type integer.

    Raises:
        ValueError: If the string name is unrecognised.
    """
    if isinstance(dtype, int):
        return dtype
    key = dtype.strip().lower()
    if key not in DTYPE_MAP:
        raise ValueError(
            f"Unknown dtype '{dtype}'. Supported names: {sorted(DTYPE_MAP.keys())}"
        )
    return DTYPE_MAP[key]


def define_input(
    name: str,
    dtype: int | str,
    shape: Sequence[str | int | None] | None,
    doc_string: str = "",
) -> ValueInfoProto:
    """Create a ValueInfoProto for a graph input.

    Args:
        name: Tensor name identifier.
        dtype: Element data type — either a ``TensorProto`` constant (e.g.
            ``TensorProto.FLOAT``) or a string name (e.g. ``"float"``).
        shape: Dimension sizes. Use ``int`` for fixed dimensions, ``str`` for
            symbolic/dynamic dimensions, and ``None`` for unknown rank.
        doc_string: Optional documentation string.

    Returns:
        A ``ValueInfoProto`` suitable for passing as a graph input.

    Example::

        inp = define_input("X", "float", ["batch", 784])
    """
    elem_type = resolve_dtype(dtype)
    logger.debug("Defining input '%s' with dtype=%d, shape=%s", name, elem_type, shape)
    return helper.make_tensor_value_info(name, elem_type, shape, doc_string=doc_string)


def define_output(
    name: str,
    dtype: int | str,
    shape: Sequence[str | int | None] | None,
    doc_string: str = "",
) -> ValueInfoProto:
    """Create a ValueInfoProto for a graph output.

    Args:
        name: Tensor name identifier.
        dtype: Element data type — either a ``TensorProto`` constant or string.
        shape: Dimension sizes (see :func:`define_input`).
        doc_string: Optional documentation string.

    Returns:
        A ``ValueInfoProto`` suitable for passing as a graph output.

    Example::

        out = define_output("Y", TensorProto.FLOAT, ["batch", 10])
    """
    elem_type = resolve_dtype(dtype)
    logger.debug("Defining output '%s' with dtype=%d, shape=%s", name, elem_type, shape)
    return helper.make_tensor_value_info(name, elem_type, shape, doc_string=doc_string)
