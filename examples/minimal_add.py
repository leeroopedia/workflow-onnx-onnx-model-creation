#!/usr/bin/env python3
"""Minimal example: create an ONNX model that adds two tensors.

Usage:
    python examples/minimal_add.py

This is the simplest possible ONNX model — a single Add node with two inputs
and one output.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.builders.graph import assemble_graph
from src.builders.model import build_model
from src.builders.nodes import create_node
from src.builders.tensor_specs import define_input, define_output
from src.serialization.saver import save_model
from src.validation.checker import validate_model


def main() -> None:
    # Step 1: Define inputs and outputs.
    A = define_input("A", "float", [3, 4])
    B = define_input("B", "float", [3, 4])
    C = define_output("C", "float", [3, 4])

    # Step 2: Create the Add node.
    add_node = create_node("Add", ["A", "B"], ["C"], name="add_0")

    # Step 3: Assemble the graph.
    graph = assemble_graph("add_graph", [add_node], [A, B], [C])

    # Step 4: Build the model.
    model = build_model(graph, opset_version=21)

    # Step 5: Validate.
    validate_model(model)

    # Step 6: Save.
    out = save_model(model, "output/minimal_add.onnx")
    print(f"Model saved to {out}")


if __name__ == "__main__":
    main()
