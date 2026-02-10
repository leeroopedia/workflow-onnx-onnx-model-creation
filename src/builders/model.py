"""Step 4: Build the Model.

Wraps a ``GraphProto`` into a complete ``ModelProto`` with IR version, opset
imports, and optional metadata.
"""

from __future__ import annotations

import logging
from typing import Sequence

from onnx import helper
from onnx.onnx_pb import GraphProto, ModelProto, OperatorSetIdProto

logger = logging.getLogger(__name__)

# Default opset version used when none is specified.
DEFAULT_OPSET_VERSION = 21


def build_model(
    graph: GraphProto,
    opset_version: int = DEFAULT_OPSET_VERSION,
    extra_opset_imports: Sequence[OperatorSetIdProto] | None = None,
    ir_version: int | None = None,
    producer_name: str = "",
    producer_version: str = "",
    model_version: int = 0,
    doc_string: str = "",
) -> ModelProto:
    """Build a complete ONNX ModelProto from a graph.

    Args:
        graph: The ``GraphProto`` from :func:`assemble_graph`.
        opset_version: Opset version for the default ONNX domain. Must be
            compatible with all operators used in the graph.
        extra_opset_imports: Additional ``OperatorSetIdProto`` for non-default
            domains (e.g. ``ai.onnx.ml``).
        ir_version: Explicit IR version. When ``None``, the ONNX library sets
            it automatically.
        producer_name: Name of the tool that generated the model.
        producer_version: Version of the producing tool.
        model_version: User-defined model version number.
        doc_string: Model-level documentation.

    Returns:
        A ``ModelProto`` ready for validation and saving.

    Example::

        model = build_model(graph, opset_version=21)
    """
    opset_imports = [helper.make_opsetid("", opset_version)]
    if extra_opset_imports:
        opset_imports.extend(extra_opset_imports)

    logger.info(
        "Building model with opset_version=%d (%d domain import(s))",
        opset_version,
        len(opset_imports),
    )

    kwargs: dict = {"opset_imports": opset_imports}
    if ir_version is not None:
        kwargs["ir_version"] = ir_version
    if producer_name:
        kwargs["producer_name"] = producer_name
    if producer_version:
        kwargs["producer_version"] = producer_version
    if model_version:
        kwargs["model_version"] = model_version
    if doc_string:
        kwargs["doc_string"] = doc_string

    return helper.make_model(graph, **kwargs)
