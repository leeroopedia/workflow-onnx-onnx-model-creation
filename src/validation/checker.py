"""Step 5: Validate the Model.

Runs the ONNX checker to verify structural correctness — IR version
compatibility, opset imports, node schemas, tensor types, and graph
connectivity.
"""

from __future__ import annotations

import logging
import os

from onnx import ModelProto, checker, shape_inference

logger = logging.getLogger(__name__)


def validate_model(
    model: ModelProto | str | os.PathLike,
    full_check: bool = True,
    skip_opset_compatibility_check: bool = False,
    check_custom_domain: bool = False,
) -> ModelProto:
    """Validate an ONNX model and optionally run shape inference.

    Args:
        model: A ``ModelProto`` object or a file path (``str`` / ``PathLike``).
            Use a file path for models exceeding 2 GB.
        full_check: If ``True``, also run shape inference as part of
            validation. Defaults to ``True``.
        skip_opset_compatibility_check: Skip opset version validation.
        check_custom_domain: Validate operators from custom domains.

    Returns:
        The same ``ModelProto`` (unchanged) if validation passes.  When a file
        path is supplied, the model is **not** loaded — only path-based
        checking is performed and the path is returned as-is.

    Raises:
        onnx.checker.ValidationError: If the model fails validation.
    """
    if isinstance(model, (str, os.PathLike)):
        logger.info("Validating model from path: %s (full_check=%s)", model, full_check)
        checker.check_model(
            model,
            full_check=full_check,
            skip_opset_compatibility_check=skip_opset_compatibility_check,
            check_custom_domain=check_custom_domain,
        )
        logger.info("Model at '%s' passed validation.", model)
        return model  # type: ignore[return-value]

    logger.info("Validating in-memory model (full_check=%s)", full_check)
    checker.check_model(
        model,
        full_check=full_check,
        skip_opset_compatibility_check=skip_opset_compatibility_check,
        check_custom_domain=check_custom_domain,
    )
    logger.info("In-memory model passed validation.")
    return model


def infer_shapes(model: ModelProto) -> ModelProto:
    """Run shape inference and return the enriched model.

    Populates ``value_info`` entries for intermediate tensors with their
    inferred shapes and types.

    Args:
        model: A validated ``ModelProto``.

    Returns:
        A new ``ModelProto`` with shape information filled in.
    """
    logger.info("Running shape inference...")
    enriched = shape_inference.infer_shapes(model)
    logger.info("Shape inference completed.")
    return enriched
