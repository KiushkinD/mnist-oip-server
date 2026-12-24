"""Open Inference Protocol (V2) REST server.

Spec: https://github.com/kserve/open-inference-protocol
"""

import logging
import os
from typing import Annotated, Any

from fastapi import FastAPI, Path, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StrictInt
from starlette.exceptions import HTTPException

from app.model import FP32_MAX, InvalidTensor, Model

SERVER_NAME = "mnist-oip-server"
SERVER_VERSION = os.getenv("SERVER_VERSION", "dev")
MODEL_NAME = "mnist-12"
MODEL_VERSION = "1"
MAX_BODY_BYTES = 1024 * 1024

log = logging.getLogger("uvicorn.error")
model = Model(os.getenv("MODEL_PATH", "/srv/mnist-12.onnx"))
INPUT = model.inputs[0]
OUTPUT_NAMES = [output["name"] for output in model.outputs]


# --- Schemas -----------------------------------------------------------------
# Input constraints are published in /openapi.json, so a client (or a fuzzer)
# can build a valid request from the schema alone.


def _tensor_schema() -> dict[str, Any]:
    number = {"type": "number", "minimum": -FP32_MAX, "maximum": FP32_MAX}
    size = 1
    nested: dict[str, Any] = number
    for dim in reversed(INPUT["shape"]):
        size *= dim
        nested = {"type": "array", "items": nested, "minItems": dim, "maxItems": dim}
    flat = {"type": "array", "items": number, "minItems": size, "maxItems": size}
    return {"anyOf": [flat, nested], "description": "Row-major tensor, flat or nested"}


class RequestInput(BaseModel):
    name: Annotated[str, Field(json_schema_extra={"enum": [INPUT["name"]]})]
    shape: Annotated[list[StrictInt], Field(json_schema_extra={"enum": [INPUT["shape"]]})]
    datatype: Annotated[str, Field(json_schema_extra={"enum": [INPUT["datatype"]]})]
    parameters: dict[str, Any] | None = None
    data: Annotated[list[Any], Field(json_schema_extra=_tensor_schema())]


class RequestOutput(BaseModel):
    name: Annotated[str, Field(json_schema_extra={"enum": OUTPUT_NAMES})]
    parameters: dict[str, Any] | None = None


class InferenceRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "id": "42",
                "inputs": [{**INPUT, "data": [0.0] * 784}],
            }
        }
    )

    id: str | None = None
    parameters: dict[str, Any] | None = None
    inputs: Annotated[list[RequestInput], Field(min_length=1, max_length=1)]
    outputs: list[RequestOutput] | None = None


class ResponseOutput(BaseModel):
    name: str
    shape: list[int]
    datatype: str
    data: list[float]


class InferenceResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_name: str
    model_version: str
    id: str | None = None
    outputs: list[ResponseOutput]


class TensorMetadata(BaseModel):
    name: str
    datatype: str
    shape: list[int]


class ModelMetadata(BaseModel):
    name: str
    versions: list[str]
    platform: str
    inputs: list[TensorMetadata]
    outputs: list[TensorMetadata]
    properties: dict[str, str]


class ServerMetadata(BaseModel):
    name: str
    version: str
    extensions: list[str]


class Live(BaseModel):
    live: bool


class ServerReady(BaseModel):
    live: bool
    ready: bool


class ModelReady(BaseModel):
    name: str
    ready: bool


class ErrorResponse(BaseModel):
    error: str


# --- Application -------------------------------------------------------------


class BodyLimit:
    """Reject oversized bodies while they are read, before JSON parsing."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        received = 0

        async def limited() -> Any:
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > MAX_BODY_BYTES:
                raise HTTPException(413, f"request body exceeds {MAX_BODY_BYTES} bytes")
            return message

        await self.app(scope, limited if scope["type"] == "http" else receive, send)


app = FastAPI(
    title="MNIST Open Inference Protocol server",
    version=SERVER_VERSION,
    redirect_slashes=False,
    responses={"4XX": {"model": ErrorResponse, "description": "Client error"}},
)
app.add_middleware(BodyLimit)


def error(status: int, message: str, headers: Any = None) -> JSONResponse:
    # Client strings may hold lone surrogates that cannot be encoded as UTF-8.
    text = message.encode("utf-8", "replace").decode()
    return JSONResponse({"error": text}, status_code=status, headers=headers)


@app.exception_handler(HTTPException)
async def on_http_error(_: Request, exc: HTTPException) -> JSONResponse:
    return error(exc.status_code, str(exc.detail), exc.headers)


@app.exception_handler(RequestValidationError)
async def on_validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
    details = (f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()[:5])
    return error(400, "; ".join(details))


@app.exception_handler(InvalidTensor)
async def on_invalid_tensor(_: Request, exc: InvalidTensor) -> JSONResponse:
    return error(400, f"input '{INPUT['name']}': {exc}")


@app.exception_handler(Exception)
async def on_unexpected_error(_: Request, exc: Exception) -> JSONResponse:
    log.error("unhandled error", exc_info=exc)
    return error(500, "internal server error")


ModelName = Annotated[str, Path(json_schema_extra={"enum": [MODEL_NAME]})]
ModelVersion = Annotated[str, Path(json_schema_extra={"enum": [MODEL_VERSION]})]


def check_model(model_name: str, model_version: str) -> None:
    if model_name != MODEL_NAME:
        raise HTTPException(404, f"model '{model_name}' not found")
    if model_version != MODEL_VERSION:
        raise HTTPException(404, f"version '{model_version}' of '{MODEL_NAME}' not found")


@app.get("/v2/health/live", response_model=Live)
async def live() -> Any:
    return {"live": True}


@app.get("/v2/health/ready", response_model=ServerReady)
async def ready() -> Any:
    # The model is loaded at import time, so a serving process is a ready one.
    # The spec text names this field "live"; "ready" is what it means.
    return {"live": True, "ready": True}


@app.get("/v2", response_model=ServerMetadata)
@app.get("/v2/", response_model=ServerMetadata)
async def server_metadata() -> Any:
    return {"name": SERVER_NAME, "version": SERVER_VERSION, "extensions": []}


# The version segment is optional in the protocol, hence two routes per handler.
MODEL_PATH = "/v2/models/{model_name}"
VERSION_PATH = MODEL_PATH + "/versions/{model_version}"


@app.get(MODEL_PATH, response_model=ModelMetadata)
async def model_metadata(model_name: ModelName) -> Any:
    return await model_version_metadata(model_name, MODEL_VERSION)


@app.get(VERSION_PATH, response_model=ModelMetadata)
async def model_version_metadata(model_name: ModelName, model_version: ModelVersion) -> Any:
    check_model(model_name, model_version)
    return {
        "name": MODEL_NAME,
        "versions": [MODEL_VERSION],
        "platform": "onnx_onnxv1",
        "inputs": model.inputs,
        "outputs": model.outputs,
        "properties": {
            "source": "https://huggingface.co/onnxmodelzoo/mnist-12",
        },
    }


@app.get(MODEL_PATH + "/ready", response_model=ModelReady)
async def model_ready(model_name: ModelName) -> Any:
    return await model_version_ready(model_name, MODEL_VERSION)


@app.get(VERSION_PATH + "/ready", response_model=ModelReady)
async def model_version_ready(model_name: ModelName, model_version: ModelVersion) -> Any:
    check_model(model_name, model_version)
    return {"name": MODEL_NAME, "ready": True}


INFER = {"response_model": InferenceResponse, "response_model_exclude_none": True}


@app.post(MODEL_PATH + "/infer", **INFER)
async def infer(model_name: ModelName, body: InferenceRequest) -> Any:
    return await infer_version(model_name, MODEL_VERSION, body)


@app.post(VERSION_PATH + "/infer", **INFER)
async def infer_version(
    model_name: ModelName, model_version: ModelVersion, body: InferenceRequest
) -> Any:
    check_model(model_name, model_version)
    tensor = body.inputs[0]
    for field in ("name", "datatype", "shape"):
        if getattr(tensor, field) != INPUT[field]:
            raise InvalidTensor(f"{field} must be {INPUT[field]!r}")
    for output in body.outputs or []:
        if output.name not in OUTPUT_NAMES:
            raise HTTPException(400, f"unknown output '{output.name}', expected {OUTPUT_NAMES}")

    # Inference is CPU-bound and holds the GIL, so a thread pool would only add
    # overhead; parallelism comes from uvicorn worker processes.
    result = model.predict(model.parse(tensor.data))
    return {
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "id": body.id,
        "outputs": [{**model.outputs[0], "data": result.ravel().tolist()}],
    }
