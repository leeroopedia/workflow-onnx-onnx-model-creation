"""Step 3: Assemble the Graph.

Combines operator nodes, input/output specs, and optional initializers into a
single ``GraphProto`` that describes the full computation topology.
"""

from __future__ import annotations

import logging
from typing import Sequence

import numpy as np
from onnx import TensorProto, helper, numpy_helper
from onnx.onnx_pb import GraphProto, NodeProto, ValueInfoProto

logger = logging.getLogger(__name__)


def make_initializer(name: str, array: np.ndarray) -> TensorProto:
    """Convert a NumPy array into a TensorProto initializer.

    Args:
        name: Tensor name (must match an input name in the graph to serve as
            that input's default value).
        array: NumPy array with the constant data.

    Returns:
        A ``TensorProto`` ready to use as a graph initializer.
    """
    return numpy_helper.from_array(array, name=name)


def assemble_graph(
    name: str,
    nodes: Sequence[NodeProto],
    inputs: Sequence[ValueInfoProto],
    outputs: Sequence[ValueInfoProto],
    initializers: Sequence[TensorProto] | None = None,
    doc_string: str | None = None,
) -> GraphProto:
    """Assemble nodes, I/O specs, and initializers into a GraphProto.

    Args:
        name: Human-readable graph name (metadata only).
        nodes: Ordered list of ``NodeProto`` objects from :func:`create_node`.
            Execution order is determined by data dependencies, not list order.
        inputs: Graph input specifications from :func:`define_input`.
        outputs: Graph output specifications from :func:`define_output`.
        initializers: Optional constant tensors (weights, biases). An
            initializer whose name matches a graph input provides a default
            value for that input.
        doc_string: Optional graph-level documentation.

    Returns:
        A ``GraphProto`` containing the complete computation graph.

    Example::

        graph = assemble_graph(
            "linear_relu",
            nodes=[matmul_node, add_node, relu_node],
            inputs=[X_input, W_input, B_input],
            outputs=[Y_output],
            initializers=[W_tensor, B_tensor],
        )
    """
    if initializers is None:
        initializers = []

    logger.info(
        "Assembling graph '%s': %d nodes, %d inputs, %d outputs, %d initializers",
        name,
        len(nodes),
        len(inputs),
        len(outputs),
        len(initializers),
    )
    return helper.make_graph(
        nodes=nodes,
        name=name,
        inputs=inputs,
        outputs=outputs,
        initializer=initializers,
        doc_string=doc_string,
    )
