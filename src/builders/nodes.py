"""Step 2: Create Operator Nodes.

Each node describes one computation step — the operator type, its input/output
tensor names, and operator-specific attributes.
"""

from __future__ import annotations

import logging
from typing import Any, Sequence

from onnx import helper
from onnx.onnx_pb import NodeProto

logger = logging.getLogger(__name__)


def create_node(
    op_type: str,
    inputs: Sequence[str],
    outputs: Sequence[str],
    name: str | None = None,
    domain: str | None = None,
    doc_string: str | None = None,
    **attributes: Any,
) -> NodeProto:
    """Build an ONNX NodeProto for a single operator.

    Args:
        op_type: ONNX operator name (e.g. ``"MatMul"``, ``"Add"``, ``"Relu"``).
        inputs: List of input tensor name strings.
        outputs: List of output tensor name strings.
        name: Optional unique identifier for this node.
        domain: Operator domain. ``None`` uses the default ONNX domain.
        doc_string: Optional documentation string.
        **attributes: Operator-specific attributes (e.g. ``kernel_shape=[3,3]``,
            ``axis=1``).

    Returns:
        A ``NodeProto`` representing the computation node.

    Example::

        matmul = create_node("MatMul", ["X", "W"], ["XW"], name="matmul_0")
        add    = create_node("Add", ["XW", "B"], ["Z"], name="add_0")
        relu   = create_node("Relu", ["Z"], ["Y"], name="relu_0")
    """
    logger.debug(
        "Creating node op_type=%s, inputs=%s, outputs=%s, attrs=%s",
        op_type,
        inputs,
        outputs,
        list(attributes.keys()),
    )
    return helper.make_node(
        op_type,
        inputs=inputs,
        outputs=outputs,
        name=name,
        doc_string=doc_string,
        domain=domain,
        **attributes,
    )
