# mnist-oip-server

REST-сервер по контракту [Open Inference Protocol](https://github.com/kserve/open-inference-protocol)
для модели [onnxmodelzoo/mnist-12](https://huggingface.co/onnxmodelzoo/mnist-12) (распознавание
рукописных цифр, Apache-2.0).

```sh
docker run --rm -p 8080:8080 ghcr.io/kiushkind/mnist-oip-server:latest
curl localhost:8080/v2/models/mnist-12
```

## Модель

| | Имя | Тип | Форма |
|---|---|---|---|
| Вход | `Input3` | `FP32` | `[1, 1, 28, 28]`, пиксели 0–255, белая цифра на чёрном фоне |
| Выход | `Plus214_Output_0` | `FP32` | `[1, 10]`, логиты; ответ — индекс максимума |

Точность через HTTP на тестовой выборке MNIST (10 000 изображений): 98,91%.

Инференс выполняет `onnx.reference.ReferenceEvaluator`, поэтому `onnxruntime` не нужен.
Размер батча 1 зафиксирован в самом графе модели.

## Эндпоинты

| Метод | Путь |
|---|---|
| GET | `/v2`, `/v2/health/live`, `/v2/health/ready` |
| GET | `/v2/models/mnist-12[/versions/1]` |
| GET | `/v2/models/mnist-12[/versions/1]/ready` |
| POST | `/v2/models/mnist-12[/versions/1]/infer` |

Пример запроса (`data` можно передать плоским или вложенным списком):

```sh
python3 -c 'import json; print(json.dumps({"id": "42", "inputs": [{"name": "Input3",
  "shape": [1, 1, 28, 28], "datatype": "FP32", "data": [0] * 784}]}))' |
  curl -s localhost:8080/v2/models/mnist-12/infer -H 'Content-Type: application/json' -d @-
```

Ошибки возвращаются как `{"error": "..."}`: 400 — неверный запрос, 404 — нет модели или версии,
413 — тело больше 1 МиБ. Схема OpenAPI: `/openapi.json`.

## Проверки и CI/CD

[Пайплайн](.github/workflows/ci.yml) собирает образ, запускает его с лимитами 4 CPU / 16 ГБ, прогоняет
тесты контракта и fuzzing по OpenAPI (Schemathesis), сверяет пакеты из SBOM с `requirements.txt`.
После этого образ для amd64 и arm64 публикуется в GHCR, размер каждого проверяется (< 1 ГБ).

Нагрузочное тестирование: [отчёт](loadtest/REPORT.md).

Тесты против запущенного сервера:

```sh
BASE_URL=http://localhost:8080 uv run --no-project --with pytest,httpx pytest -q tests
```
