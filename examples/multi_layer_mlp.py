#!/usr/bin/env python3
"""Example: Build a multi-layer perceptron (MLP) with configurable depth.

Usage:
    python examples/multi_layer_mlp.py
    python examples/multi_layer_mlp.py --layers 784 256 128 10 --output output/mlp.onnx

Creates an MLP with ReLU activations between each layer and random weights.
"""

from __future__ import annotations

import argparse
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


def build_mlp(layer_dims: list[int], opset: int = 21):
    """Construct an MLP model with the given layer dimensions."""
    np.random.seed(0)

    # Inputs/Outputs
    inputs = [define_input("X", "float", ["batch", layer_dims[0]])]
    outputs = [define_output("Y", "float", ["batch", layer_dims[-1]])]

    nodes = []
    initializers = []
    prev_name = "X"

    for i in range(len(layer_dims) - 1):
        in_d, out_d = layer_dims[i], layer_dims[i + 1]
        w_name = f"W{i}"
        b_name = f"B{i}"
        mm_out = f"mm_{i}"
        add_out = f"add_{i}"
        is_last = i == len(layer_dims) - 2

        # Weight and bias specs + initialisers.
        inputs.append(define_input(w_name, "float", [in_d, out_d]))
        inputs.append(define_input(b_name, "float", [out_d]))
        initializers.append(
            make_initializer(w_name, np.random.randn(in_d, out_d).astype(np.float32) * 0.01)
        )
        initializers.append(
            make_initializer(b_name, np.zeros(out_d, dtype=np.float32))
        )

        # MatMul + Add
        nodes.append(create_node("MatMul", [prev_name, w_name], [mm_out], name=f"matmul_{i}"))

        if is_last:
            # Last layer outputs directly (no ReLU).
            nodes.append(create_node("Add", [mm_out, b_name], ["Y"], name=f"add_{i}"))
        else:
            relu_out = f"relu_{i}"
            nodes.append(create_node("Add", [mm_out, b_name], [add_out], name=f"add_{i}"))
            nodes.append(create_node("Relu", [add_out], [relu_out], name=f"relu_{i}"))
            prev_name = relu_out

    graph = assemble_graph(
        "mlp",
        nodes=nodes,
        inputs=inputs,
        outputs=outputs,
        initializers=initializers,
    )
    return build_model(graph, opset_version=opset)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layers", nargs="+", type=int, default=[784, 128, 10], help="Layer dimensions.")
    parser.add_argument("--output", type=Path, default=Path("output/mlp.onnx"), help="Output path.")
    parser.add_argument("--opset", type=int, default=21, help="Opset version.")
    args = parser.parse_args()

    model = build_mlp(args.layers, opset=args.opset)
    validate_model(model)
    out = save_model(model, args.output)
    print(f"MLP model ({' -> '.join(map(str, args.layers))}) saved to {out}")


if __name__ == "__main__":
    main()
