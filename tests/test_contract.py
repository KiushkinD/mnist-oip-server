"""Black-box contract tests against a running server (BASE_URL)."""

import json
import math
import os
import random

import httpx
import pytest

BASE_URL = os.getenv("BASE_URL", "http://localhost:8080")
MODEL = "/v2/models/mnist-12"
PREFIXES = [MODEL, MODEL + "/versions/1"]
SIZE = 784


@pytest.fixture(scope="session")
def client():
    with httpx.Client(base_url=BASE_URL, timeout=30) as c:
        yield c


def body(data=None, **overrides):
    tensor = {
        "name": "Input3",
        "shape": [1, 1, 28, 28],
        "datatype": "FP32",
        "data": [0.0] * SIZE if data is None else data,
    }
    return {"inputs": [{**tensor, **overrides}]}


def assert_error(response, status=400):
    assert response.status_code == status, response.text
    assert list(response.json()) == ["error"]
    assert isinstance(response.json()["error"], str)


def assert_prediction(response):
    assert response.status_code == 200, response.text
    output = response.json()["outputs"][0]
    assert (output["name"], output["shape"], output["datatype"]) == (
        "Plus214_Output_0",
        [1, 10],
        "FP32",
    )
    assert len(output["data"]) == 10
    assert all(math.isfinite(v) for v in output["data"])
    return output["data"]


def post_raw(client, content, content_type="application/json"):
    return client.post(MODEL + "/infer", content=content, headers={"content-type": content_type})


def test_health_and_server_metadata(client):
    assert client.get("/v2/health/live").json() == {"live": True}
    assert client.get("/v2/health/ready").json()["ready"] is True
    for path in ("/v2", "/v2/"):
        assert set(client.get(path).json()) == {"name", "version", "extensions"}


@pytest.mark.parametrize("prefix", PREFIXES)
def test_model_metadata_and_ready(client, prefix):
    meta = client.get(prefix).json()
    assert meta["name"] == "mnist-12"
    assert meta["versions"] == ["1"]
    assert meta["platform"] == "onnx_onnxv1"
    assert meta["inputs"] == [{"name": "Input3", "datatype": "FP32", "shape": [1, 1, 28, 28]}]
    assert client.get(prefix + "/ready").json() == {"name": "mnist-12", "ready": True}


@pytest.mark.parametrize("prefix", PREFIXES)
def test_request_built_from_metadata(client, prefix):
    inputs = [
        {**i, "data": [random.uniform(-1, 1) for _ in range(math.prod(i["shape"]))]}
        for i in client.get(prefix).json()["inputs"]
    ]
    response = client.post(prefix + "/infer", json={"id": "42", "inputs": inputs})
    assert_prediction(response)
    assert response.json()["id"] == "42"
    assert response.json()["model_name"] == "mnist-12"


def test_recognises_a_digit(client):
    # A vertical stroke is a "1".
    image = [[255 if 12 <= x <= 14 and 4 <= y <= 23 else 0 for x in range(28)] for y in range(28)]
    scores = assert_prediction(client.post(MODEL + "/infer", json=body([[image]])))
    assert scores.index(max(scores)) == 1


def test_flat_and_nested_data_are_equivalent(client):
    flat = [random.randint(0, 255) for _ in range(SIZE)]
    nested = [[[flat[i : i + 28] for i in range(0, SIZE, 28)]]]
    a = assert_prediction(client.post(MODEL + "/infer", json=body(flat)))
    b = assert_prediction(client.post(MODEL + "/infer", json=body(nested)))
    assert a == b


@pytest.mark.parametrize("value", [3.4e38, -3.4e38, 1e-45, 2**100, -0.0])
def test_extreme_fp32_values_give_finite_output(client, value):
    assert_prediction(client.post(MODEL + "/infer", json=body([value] * SIZE)))
    mixed = [value if i % 2 else -value for i in range(SIZE)]
    assert_prediction(client.post(MODEL + "/infer", json=body(mixed)))


def test_optional_fields(client):
    request = body(parameters={"content_type": "np", "x": None})
    request |= {"id": None, "parameters": {"a": 1}, "outputs": [{"name": "Plus214_Output_0"}]}
    response = client.post(MODEL + "/infer", json=request)
    assert_prediction(response)
    assert "id" not in response.json()


@pytest.mark.parametrize(
    "request_body",
    [
        {},
        [],
        None,
        {"inputs": []},
        {"inputs": None},
        {"inputs": body()["inputs"] * 2},
        {**body(), "id": 42},
        {**body(), "outputs": [{"name": "nope"}]},
        body(name="nope"),
        body(datatype="FP64"),
        body(datatype=None),
        body(shape=[28, 28]),
        body(shape=[-1, 1, 28, 28]),
        body(shape=[True, True, 28, 28]),
        body(shape=[1, 1, 28, 10**30]),
        body(shape="1,1,28,28"),
        body(parameters=[]),
        body([]),
        body([0.0] * (SIZE - 1)),
        body([0.0] * (SIZE + 1)),
        body([[0.0] * SIZE]),
        body([[[[0.0] * 28] * 27 + [[0.0] * 27]]]),
        body([0.0] * (SIZE - 1) + [[0.0]]),
        body("0" * SIZE),
        body(["1.5"] * SIZE),
        body([True] * SIZE),
        body([None] * SIZE),
        body([{}] * SIZE),
        body([1e39] * SIZE),
        body([10**400] * SIZE),
    ],
)
def test_invalid_requests(client, request_body):
    assert_error(client.post(MODEL + "/infer", json=request_body))


@pytest.mark.parametrize(
    "content",
    [
        b"",
        b"{",
        b"\xff\xfe\x00",
        b"[" * 100_000,
        b"1" * 10_000,
        json.dumps(body([float("nan")] * SIZE)).encode(),
        json.dumps(body([float("inf")] * SIZE)).encode(),
        json.dumps(body(name="\ud800")).encode(),
        json.dumps({**body(), "outputs": [{"name": "\udfff"}]}).encode(),
    ],
)
def test_malformed_json(client, content):
    assert_error(post_raw(client, content))


def test_wrong_content_type(client):
    assert_error(post_raw(client, json.dumps(body()).encode(), "text/plain"))


def test_body_size_limit(client):
    chunks = (b" " * 65536 for _ in range(32))
    try:
        assert_error(post_raw(client, chunks), 413)
    except httpx.TransportError:
        pass  # The server may close the connection before the upload ends.
    assert client.get("/v2/health/ready").status_code == 200


@pytest.mark.parametrize(
    "path", ["/v2/models/nope", MODEL + "/versions/2", "/v2/models/%FF%00", "/nope"]
)
def test_not_found(client, path):
    assert_error(client.get(path), 404)


def test_method_not_allowed(client):
    response = client.get(MODEL + "/infer")
    assert_error(response, 405)
    assert response.headers["allow"] == "POST"


def test_camera_id_without_feature_store(client):
    assert_error(client.post(MODEL + "/infer", json={**body(), "parameters": {"camera_id": "x"}}))
