#!/usr/bin/env python3
"""Create an ONNX model using the Python API directly (no config file).

Usage:
    python scripts/create_model_programmatic.py
    python scripts/create_model_programmatic.py --output my_model.onnx --opset 21
    python scripts/create_model_programmatic.py --help

This script demonstrates the full 6-step workflow for building an ONNX model
programmatically.  It constructs a simple linear classifier:

    Y = Relu(X @ W + B)

with random initialised weights.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.builders.graph import assemble_graph, make_initializer
from src.builders.model import build_model
from src.builders.nodes import create_node
from src.builders.tensor_specs import define_input, define_output
from src.serialization.saver import save_model
from src.validation.checker import validate_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/linear_relu.onnx"),
        help="Output model file path (default: output/linear_relu.onnx).",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=21,
        help="ONNX opset version (default: 21).",
    )
    parser.add_argument(
        "--input-dim",
        type=int,
        default=784,
        help="Input feature dimension (default: 784).",
    )
    parser.add_argument(
        "--output-dim",
        type=int,
        default=10,
        help="Output feature dimension (default: 10).",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable debug-level logging.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    in_dim = args.input_dim
    out_dim = args.output_dim

    logger.info("Building a linear+ReLU model: %d -> %d", in_dim, out_dim)

    # ------------------------------------------------------------------
    # Step 1: Define input/output specifications
    # ------------------------------------------------------------------
    X = define_input("X", "float", ["batch", in_dim])
    Y = define_output("Y", "float", ["batch", out_dim])

    # Weight and bias inputs (will be provided by initializers)
    W_spec = define_input("W", "float", [in_dim, out_dim])
    B_spec = define_input("B", "float", [out_dim])

    # ------------------------------------------------------------------
    # Step 2: Create operator nodes
    # ------------------------------------------------------------------
    matmul_node = create_node("MatMul", ["X", "W"], ["XW"], name="matmul_0")
    add_node = create_node("Add", ["XW", "B"], ["Z"], name="add_0")
    relu_node = create_node("Relu", ["Z"], ["Y"], name="relu_0")

    # ------------------------------------------------------------------
    # Step 3: Assemble the graph
    # ------------------------------------------------------------------
    np.random.seed(42)
    W_init = make_initializer("W", np.random.randn(in_dim, out_dim).astype(np.float32) * 0.01)
    B_init = make_initializer("B", np.zeros(out_dim, dtype=np.float32))

    graph = assemble_graph(
        name="linear_relu",
        nodes=[matmul_node, add_node, relu_node],
        inputs=[X, W_spec, B_spec],
        outputs=[Y],
        initializers=[W_init, B_init],
        doc_string="Simple linear classifier with ReLU activation.",
    )

    # ------------------------------------------------------------------
    # Step 4: Build the model
    # ------------------------------------------------------------------
    model = build_model(
        graph,
        opset_version=args.opset,
        producer_name="onnx-model-creation-workflow",
        doc_string="Demo: Y = ReLU(X @ W + B)",
    )

    # ------------------------------------------------------------------
    # Step 5: Validate the model
    # ------------------------------------------------------------------
    validate_model(model)

    # ------------------------------------------------------------------
    # Step 6: Save the model
    # ------------------------------------------------------------------
    save_model(model, args.output)

    logger.info("Done. Model saved to %s", args.output)


if __name__ == "__main__":
    main()
