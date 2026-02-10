"""Step 6: Save the Model.

Serializes a validated ``ModelProto`` to disk in one of the supported formats
(binary protobuf, textproto, JSON, or ONNX text syntax).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import onnx
from onnx import ModelProto

logger = logging.getLogger(__name__)

# Recognised file extensions and their ONNX format names.
FORMAT_MAP: dict[str, str] = {
    ".onnx": "protobuf",
    ".pb": "protobuf",
    ".onnxtxt": "onnxtxt",
    ".json": "json",
    ".textproto": "textproto",
    ".pbtxt": "textproto",
}


def save_model(
    model: ModelProto,
    path: str | os.PathLike,
    *,
    save_as_external_data: bool = False,
    all_tensors_to_one_file: bool = True,
    external_data_location: str | None = None,
    size_threshold: int = 1024,
) -> Path:
    """Save an ONNX model to disk.

    Args:
        model: The validated ``ModelProto`` to save.
        path: Destination file path.  The format is inferred from the file
            extension (e.g. ``.onnx`` for binary protobuf).
        save_as_external_data: If ``True``, large tensors are written to a
            separate file alongside the model.
        all_tensors_to_one_file: When saving external data, pack all tensors
            into a single file.
        external_data_location: Filename for the external data file (relative
            to the model directory).
        size_threshold: Minimum tensor byte-size before externalising
            (default 1024).

    Returns:
        The resolved ``Path`` of the saved model file.

    Example::

        save_model(model, "output/my_model.onnx")
    """
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Saving model to %s", dest)

    onnx.save_model(
        model,
        str(dest),
        save_as_external_data=save_as_external_data,
        all_tensors_to_one_file=all_tensors_to_one_file,
        location=external_data_location,
        size_threshold=size_threshold,
    )

    logger.info("Model saved successfully (%d bytes).", dest.stat().st_size)
    return dest
