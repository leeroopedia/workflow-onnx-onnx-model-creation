#!/usr/bin/env python3
"""Create an ONNX model from a YAML configuration file.

Usage:
    python scripts/create_model.py --config config/default.yaml
    python scripts/create_model.py --config config/default.yaml --output model.onnx
    python scripts/create_model.py --help

The configuration file describes the graph topology: inputs, outputs, nodes,
and optional initializers.  See ``config/default.yaml`` for the schema.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import yaml

# Ensure the project root is importable when running as a script.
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
        "--config",
        type=Path,
        required=True,
        help="Path to the YAML configuration file describing the model.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output model file path. Overrides the value in the config.",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=None,
        help="ONNX opset version. Overrides the value in the config.",
    )
    parser.add_argument(
        "--skip-validation",
        action="store_true",
        help="Skip the model validation step.",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable debug-level logging.",
    )
    return parser.parse_args()


def load_config(path: Path) -> dict:
    """Load and return the YAML config."""
    logger.info("Loading configuration from %s", path)
    with open(path) as f:
        return yaml.safe_load(f)


def build_from_config(cfg: dict, opset_override: int | None = None):
    """Construct an ONNX ModelProto from a parsed config dict."""
    # Step 1 — Define inputs and outputs.
    inputs = [
        define_input(spec["name"], spec["dtype"], spec["shape"])
        for spec in cfg["inputs"]
    ]
    outputs = [
        define_output(spec["name"], spec["dtype"], spec["shape"])
        for spec in cfg["outputs"]
    ]

    # Step 2 — Create nodes.
    nodes = []
    for node_cfg in cfg["nodes"]:
        attrs = {k: v for k, v in node_cfg.items() if k not in ("op_type", "inputs", "outputs", "name")}
        nodes.append(
            create_node(
                op_type=node_cfg["op_type"],
                inputs=node_cfg["inputs"],
                outputs=node_cfg["outputs"],
                name=node_cfg.get("name"),
                **attrs,
            )
        )

    # Step 3 — Assemble graph.
    graph_name = cfg.get("graph_name", "main_graph")
    graph = assemble_graph(graph_name, nodes, inputs, outputs)

    # Step 4 — Build model.
    opset = opset_override or cfg.get("opset_version", 21)
    model = build_model(
        graph,
        opset_version=opset,
        producer_name=cfg.get("producer_name", "onnx-model-creation-workflow"),
        doc_string=cfg.get("doc_string", ""),
    )

    return model


def main() -> None:
    args = _parse_args()
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    cfg = load_config(args.config)
    model = build_from_config(cfg, opset_override=args.opset)

    # Step 5 — Validate.
    if not args.skip_validation:
        validate_model(model)
    else:
        logger.warning("Skipping model validation (--skip-validation).")

    # Step 6 — Save.
    output_path = args.output or Path(cfg.get("output_path", "output/model.onnx"))
    save_model(model, output_path)

    logger.info("Done. Model written to %s", output_path)


if __name__ == "__main__":
    main()
