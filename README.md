# ONNX Model Creation

> Programmatically construct ONNX models from scratch using Python — no framework conversion required.

## Overview

### What is this?

A structured workflow for building ONNX models entirely in Python. Instead of training a model in PyTorch or TensorFlow and then exporting it, this workflow lets you define the computation graph node-by-node using the ONNX helper API, validate it, and save it to disk.

### Why use this?

When you need an ONNX model but don't have (or don't want) a framework training pipeline. Hand-building models is essential for testing runtimes, reproducing bugs, generating conformance-test fixtures, and prototyping operator combinations before committing to a full framework integration.

### When to use this?

Use this workflow when you need to:

- Build custom operator graphs for benchmarking ONNX runtimes (e.g. ONNX Runtime, TensorRT)
- Construct minimal models that reproduce a specific inference bug
- Generate synthetic models for conformance or compatibility testing
- Prototype new operator combinations before framework integration
- Create models with precise control over graph structure and opset version

---

## Quick Start

### Prerequisites

- Python 3.10+
- `pip` package manager

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-onnx-onnx-model-creation.git
cd workflow-onnx-onnx-model-creation
pip install -r requirements.txt
```

### Basic Usage

**Option A — From a YAML config file:**

```bash
python scripts/create_model.py --config config/default.yaml
```

**Option B — Fully programmatic:**

```bash
python scripts/create_model_programmatic.py --output output/linear_relu.onnx
```

Both produce a validated `.onnx` file in the `output/` directory.

---

## Project Structure

```
workflow-onnx-onnx-model-creation/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml               # Default model configuration
│   └── examples/
│       └── conv_relu.yaml          # Conv + ReLU example config
├── src/
│   ├── __init__.py                 # Public API re-exports
│   ├── builders/
│   │   ├── __init__.py
│   │   ├── tensor_specs.py         # Step 1: Define input/output specs
│   │   ├── nodes.py                # Step 2: Create operator nodes
│   │   ├── graph.py                # Step 3: Assemble the graph
│   │   └── model.py                # Step 4: Build the model
│   ├── validation/
│   │   ├── __init__.py
│   │   └── checker.py              # Step 5: Validate the model
│   └── serialization/
│       ├── __init__.py
│       └── saver.py                # Step 6: Save the model
├── scripts/
│   ├── create_model.py             # Config-driven entry point
│   └── create_model_programmatic.py # Programmatic entry point
├── examples/
│   ├── minimal_add.py              # Simplest possible model (A + B)
│   └── multi_layer_mlp.py          # Multi-layer perceptron builder
└── tests/
    └── test_model_creation.py      # Unit and integration tests
```

**Why this structure?** The code mirrors the six-step workflow directly. Each step lives in its own module under `src/`, grouped by responsibility (building, validation, serialization). Scripts provide two entry-point patterns (config-driven and programmatic) so users can pick the style that fits their use case. Examples show progressively more complex models.

---

## Configuration

The YAML config file describes the model topology. See `config/default.yaml` for the full schema.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `graph_name` | Name for the computation graph | `"main_graph"` |
| `opset_version` | ONNX opset version (must support all operators used) | `21` |
| `output_path` | Where to save the model file | `"output/model.onnx"` |
| `inputs` | List of input tensor specs (`name`, `dtype`, `shape`) | — |
| `outputs` | List of output tensor specs | — |
| `nodes` | List of operator nodes (`op_type`, `inputs`, `outputs`, attributes) | — |

### Supported Data Types

Use these string names (case-insensitive) or the corresponding `TensorProto` integer constants:

`float`, `float16`, `double`, `int8`, `int16`, `int32`, `int64`, `uint8`, `uint16`, `uint32`, `uint64`, `bool`, `string`, `bfloat16`, `complex64`, `complex128`

---

## Detailed Usage

### The 6-Step Workflow

This workflow follows the standard ONNX model-construction pipeline:

#### Step 1 — Define Input/Output Specifications

Declare tensor names, data types, and shapes for every graph input and output.

```python
from src.builders.tensor_specs import define_input, define_output

X = define_input("X", "float", ["batch", 784])    # dynamic batch, 784 features
Y = define_output("Y", "float", ["batch", 10])     # 10-class output
```

Shapes use `int` for fixed dimensions and `str` for symbolic/dynamic dimensions.

#### Step 2 — Create Operator Nodes

Build individual computation nodes specifying the ONNX operator type, input/output tensor names, and attributes.

```python
from src.builders.nodes import create_node

matmul = create_node("MatMul", ["X", "W"], ["XW"], name="matmul_0")
add    = create_node("Add", ["XW", "B"], ["Z"], name="add_0")
relu   = create_node("Relu", ["Z"], ["Y"], name="relu_0")
```

#### Step 3 — Assemble the Graph

Combine nodes, I/O specs, and optional weight initializers into a graph.

```python
from src.builders.graph import assemble_graph, make_initializer
import numpy as np

W_init = make_initializer("W", np.random.randn(784, 10).astype(np.float32))
B_init = make_initializer("B", np.zeros(10, dtype=np.float32))

graph = assemble_graph("linear_relu", [matmul, add, relu], [X, W, B], [Y], [W_init, B_init])
```

#### Step 4 — Build the Model

Wrap the graph into a `ModelProto` with opset version and metadata.

```python
from src.builders.model import build_model

model = build_model(graph, opset_version=21, producer_name="my-tool")
```

#### Step 5 — Validate

Run the ONNX checker to catch structural errors early.

```python
from src.validation.checker import validate_model

validate_model(model)  # raises onnx.checker.ValidationError on failure
```

#### Step 6 — Save

Serialize to disk (format auto-detected from extension).

```python
from src.serialization.saver import save_model

save_model(model, "output/model.onnx")
```

### CLI Options

```
python scripts/create_model.py --help

  --config PATH       YAML configuration file (required)
  --output PATH       Override output file path
  --opset INT         Override opset version
  --skip-validation   Skip the validation step
  -v, --verbose       Debug-level logging
```

```
python scripts/create_model_programmatic.py --help

  --output PATH       Output file path (default: output/linear_relu.onnx)
  --opset INT         ONNX opset version (default: 21)
  --input-dim INT     Input feature dimension (default: 784)
  --output-dim INT    Output feature dimension (default: 10)
  -v, --verbose       Debug-level logging
```

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Syntax Check

```bash
python -m py_compile src/builders/tensor_specs.py
python -m py_compile src/builders/nodes.py
python -m py_compile src/builders/graph.py
python -m py_compile src/builders/model.py
python -m py_compile src/validation/checker.py
python -m py_compile src/serialization/saver.py
```

---

## References

- [ONNX GitHub Repository](https://github.com/onnx/onnx) — source implementation
- [ONNX Python API Documentation](https://onnx.ai/onnx/api/) — `onnx.helper` reference
- [ONNX IR Specification](https://onnx.ai/onnx/repo-docs/IR.html) — intermediate representation spec
- [ONNX Operator Schemas](https://onnx.ai/onnx/operators/) — all supported operators

---

## License

Apache-2.0
