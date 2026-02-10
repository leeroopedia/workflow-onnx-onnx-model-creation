"""Tests for the ONNX model creation workflow."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto

from src.builders.graph import assemble_graph, make_initializer
from src.builders.model import build_model
from src.builders.nodes import create_node
from src.builders.tensor_specs import define_input, define_output, resolve_dtype
from src.serialization.saver import save_model
from src.validation.checker import validate_model


# ── resolve_dtype ────────────────────────────────────────────────────

class TestResolveDtype:
    def test_int_passthrough(self):
        assert resolve_dtype(TensorProto.FLOAT) == TensorProto.FLOAT

    def test_string_float(self):
        assert resolve_dtype("float") == TensorProto.FLOAT

    def test_string_int64(self):
        assert resolve_dtype("int64") == TensorProto.INT64

    def test_case_insensitive(self):
        assert resolve_dtype("FLOAT32") == TensorProto.FLOAT

    def test_unknown_raises(self):
        with pytest.raises(ValueError, match="Unknown dtype"):
            resolve_dtype("imaginary")


# ── define_input / define_output ─────────────────────────────────────

class TestTensorSpecs:
    def test_define_input_basic(self):
        vi = define_input("X", "float", [3, 4])
        assert vi.name == "X"
        assert vi.type.tensor_type.elem_type == TensorProto.FLOAT

    def test_define_output_symbolic_dim(self):
        vi = define_output("Y", TensorProto.INT64, ["batch", 10])
        assert vi.name == "Y"

    def test_define_input_none_shape(self):
        vi = define_input("X", "float", None)
        assert vi.name == "X"


# ── create_node ──────────────────────────────────────────────────────

class TestCreateNode:
    def test_basic_node(self):
        node = create_node("Relu", ["X"], ["Y"], name="relu_0")
        assert node.op_type == "Relu"
        assert list(node.input) == ["X"]
        assert list(node.output) == ["Y"]
        assert node.name == "relu_0"

    def test_node_with_attributes(self):
        node = create_node("Conv", ["X", "W"], ["Y"], kernel_shape=[3, 3])
        assert node.op_type == "Conv"
        assert len(node.attribute) == 1
        assert node.attribute[0].name == "kernel_shape"


# ── assemble_graph ───────────────────────────────────────────────────

class TestAssembleGraph:
    def test_simple_graph(self):
        inp = define_input("X", "float", [2, 3])
        out = define_output("Y", "float", [2, 3])
        node = create_node("Relu", ["X"], ["Y"])
        graph = assemble_graph("test", [node], [inp], [out])
        assert graph.name == "test"
        assert len(graph.node) == 1

    def test_graph_with_initializer(self):
        inp = define_input("X", "float", [2])
        out = define_output("Y", "float", [2])
        arr = np.array([1.0, 2.0], dtype=np.float32)
        init = make_initializer("X", arr)
        node = create_node("Relu", ["X"], ["Y"])
        graph = assemble_graph("test", [node], [inp], [out], initializers=[init])
        assert len(graph.initializer) == 1


# ── build_model ──────────────────────────────────────────────────────

class TestBuildModel:
    def _simple_model(self, opset: int = 21):
        inp = define_input("X", "float", [2, 3])
        out = define_output("Y", "float", [2, 3])
        node = create_node("Relu", ["X"], ["Y"])
        graph = assemble_graph("test", [node], [inp], [out])
        return build_model(graph, opset_version=opset)

    def test_opset_set(self):
        model = self._simple_model(opset=17)
        assert model.opset_import[0].version == 17

    def test_producer_name(self):
        inp = define_input("X", "float", [2, 3])
        out = define_output("Y", "float", [2, 3])
        node = create_node("Relu", ["X"], ["Y"])
        graph = assemble_graph("test", [node], [inp], [out])
        model = build_model(graph, producer_name="test-producer")
        assert model.producer_name == "test-producer"


# ── validate_model ───────────────────────────────────────────────────

class TestValidateModel:
    def test_valid_model_passes(self):
        inp = define_input("X", "float", [2, 3])
        out = define_output("Y", "float", [2, 3])
        node = create_node("Relu", ["X"], ["Y"])
        graph = assemble_graph("test", [node], [inp], [out])
        model = build_model(graph)
        result = validate_model(model)
        assert result is model


# ── save_model ───────────────────────────────────────────────────────

class TestSaveModel:
    def test_save_and_reload(self):
        inp = define_input("X", "float", [2, 3])
        out = define_output("Y", "float", [2, 3])
        node = create_node("Relu", ["X"], ["Y"])
        graph = assemble_graph("test", [node], [inp], [out])
        model = build_model(graph)
        validate_model(model)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test_model.onnx"
            save_model(model, path)
            assert path.exists()

            loaded = onnx.load_model(str(path))
            assert loaded.graph.name == "test"
            assert len(loaded.graph.node) == 1


# ── end-to-end ───────────────────────────────────────────────────────

class TestEndToEnd:
    def test_linear_relu_pipeline(self):
        """Full 6-step workflow producing a linear+relu model."""
        # Step 1
        X = define_input("X", "float", ["batch", 4])
        W_spec = define_input("W", "float", [4, 2])
        B_spec = define_input("B", "float", [2])
        Y = define_output("Y", "float", ["batch", 2])

        # Step 2
        mm = create_node("MatMul", ["X", "W"], ["XW"])
        add = create_node("Add", ["XW", "B"], ["Z"])
        relu = create_node("Relu", ["Z"], ["Y"])

        # Step 3
        W_init = make_initializer("W", np.ones((4, 2), dtype=np.float32))
        B_init = make_initializer("B", np.zeros(2, dtype=np.float32))
        graph = assemble_graph("lr", [mm, add, relu], [X, W_spec, B_spec], [Y], [W_init, B_init])

        # Step 4
        model = build_model(graph, opset_version=21)

        # Step 5
        validate_model(model)

        # Step 6
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "lr.onnx"
            save_model(model, path)
            loaded = onnx.load_model(str(path))
            assert loaded.graph.name == "lr"
            assert len(loaded.graph.node) == 3
