"""MNIST-12 inference on top of the `onnx` package only (no onnxruntime)."""

import math
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper
from onnx.reference import ReferenceEvaluator
from onnx.reference.op_run import OpRun

DATATYPES = {TensorProto.FLOAT: "FP32"}
# Known before the weights are available, so the API schema does not depend on them.
INPUT = {"name": "Input3", "datatype": "FP32", "shape": [1, 1, 28, 28]}
OUTPUT = {"name": "Plus214_Output_0", "datatype": "FP32", "shape": [1, 10]}
FP32_MAX = float(np.finfo(np.float32).max)


class MaxPool(OpRun):
    """Vectorised replacement for the reference op, whose Python loops take ~75% of
    inference time. Covers what this model uses: 2D, stride == kernel, no padding."""

    op_domain = ""

    def _run(self, x, kernel_shape=None, strides=None, pads=None, **_):
        if list(kernel_shape) != list(strides) or any(pads or []):
            raise NotImplementedError("MaxPool: only stride == kernel without padding")
        n, c, h, w = x.shape
        kh, kw = kernel_shape
        oh, ow = h // kh, w // kw
        blocks = x[:, :, : oh * kh, : ow * kw].reshape(n, c, oh, kh, ow, kw)
        return (blocks.max(axis=(3, 5)),)


class InvalidTensor(ValueError):
    """The tensor sent by the client does not match the model signature."""


def _signature(value: onnx.ValueInfoProto) -> dict[str, Any]:
    tensor = value.type.tensor_type
    return {
        "name": value.name,
        "datatype": DATATYPES[tensor.elem_type],
        "shape": [dim.dim_value for dim in tensor.shape.dim],
    }


def _to_double(model: onnx.ModelProto) -> onnx.ModelProto:
    """Copy of the model with FP64 weights, used when FP32 arithmetic overflows."""
    double = onnx.ModelProto()
    double.CopyFrom(model)
    for init in double.graph.initializer:
        if init.data_type == TensorProto.FLOAT:
            array = numpy_helper.to_array(init).astype(np.float64)
            init.CopyFrom(numpy_helper.from_array(array, init.name))
    for value in (*double.graph.input, *double.graph.output, *double.graph.value_info):
        if value.type.tensor_type.elem_type == TensorProto.FLOAT:
            value.type.tensor_type.elem_type = TensorProto.DOUBLE
    return double


def _flatten(data: list[Any], shape: list[int]) -> list[Any]:
    """Accept both encodings allowed by the protocol: flat and nested row-major."""
    size = math.prod(shape)
    if data and not isinstance(data[0], list):
        if len(data) != size:
            raise InvalidTensor(f"data must contain {size} elements, got {len(data)}")
        return data
    level = [data]
    for dim in shape:
        if any(not isinstance(item, list) or len(item) != dim for item in level):
            raise InvalidTensor(f"data does not match shape {shape}")
        level = [element for item in level for element in item]
    return level


class Model:
    def __init__(self, path: str) -> None:
        proto = onnx.load(path)
        onnx.checker.check_model(proto)
        weights = {init.name for init in proto.graph.initializer}
        inputs = [_signature(v) for v in proto.graph.input if v.name not in weights]
        outputs = [_signature(v) for v in proto.graph.output]
        if (inputs, outputs) != ([INPUT], [OUTPUT]):
            raise ValueError(f"unexpected model signature: {inputs} -> {outputs}")
        self._session = ReferenceEvaluator(proto, new_ops=[MaxPool])
        self._session_fp64 = ReferenceEvaluator(_to_double(proto), new_ops=[MaxPool])
        # Warm-up doubles as a readiness check: a broken model fails at startup.
        self.predict(np.zeros(INPUT["shape"], dtype=np.float32))

    def parse(self, data: list[Any]) -> np.ndarray:
        shape = INPUT["shape"]
        flat = _flatten(data, shape)
        # `type(...)` rather than isinstance: bool is a subclass of int.
        if not set(map(type, flat)) <= {int, float}:
            raise InvalidTensor("data must contain only numbers")
        try:
            array = np.array(flat, dtype=np.float64)
        except OverflowError:
            raise InvalidTensor("data contains values outside the FP32 range") from None
        # Written so that NaN fails the comparison as well.
        if not (np.abs(array) <= FP32_MAX).all():
            raise InvalidTensor("data contains non-finite values or values outside the FP32 range")
        return array.astype(np.float32).reshape(shape)

    def predict(self, x: np.ndarray) -> np.ndarray:
        name = INPUT["name"]
        with np.errstate(over="ignore", invalid="ignore"):
            result = self._session.run(None, {name: x})[0]
            if not np.isfinite(result).all():
                # Huge but valid inputs overflow FP32; JSON cannot carry inf/nan.
                result = self._session_fp64.run(None, {name: x.astype(np.float64)})[0]
                result = np.clip(result, -FP32_MAX, FP32_MAX).astype(np.float32)
        return result
