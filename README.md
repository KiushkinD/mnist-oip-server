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

## Kubernetes

Манифесты лежат в [k8s/](k8s). Нужны StorageClass с динамическими томами и metrics-server (для HPA).

```sh
kubectl apply -f k8s/
kubectl wait --for=condition=complete job/model-download --timeout=5m
kubectl rollout status deployment/inference
kubectl port-forward service/inference 8080:8080 &
curl localhost:8080/v2/models/mnist-12
curl localhost:8080/v2/models/mnist-12/infer -H 'Content-Type: application/json' -d @examples/request.json
```

- **Модель.** Job `model-download` скачивает файл с Hugging Face на PVC `inference-data`, сверяет SHA-256
  и только потом переименовывает в `MODEL_PATH`. Реплики монтируют том в режиме `readOnly`.
- **Конфигурация.** `MODEL_NAME` и `MODEL_PATH` приходят из ConfigMap `inference-config`. После изменения
  нужен `kubectl rollout restart deployment/inference`.
- **Пробы.** `/v2/health/ready` отвечает 503, пока модель не загружена. `/v2/health/live` от модели
  не зависит: перезапуск не ускорит её появление.
- **HPA.** От 2 до 3 реплик, цель — 60% CPU от `requests`.
- **Ограничение.** PVC имеет режим `ReadWriteOnce`, поэтому реплики должны быть на одном узле.
  Для нескольких узлов нужен `ReadWriteMany`.

Обновление и откат, версия видна в `properties.server_version` метаданных модели:

```sh
kubectl set image deployment/inference inference=ghcr.io/kiushkind/mnist-oip-server:2.1.0
kubectl rollout undo deployment/inference
```

### База признаков

В тестовом Redis хранится калибровка камеры: ключ `camera:<id>`, значение `{"gain": 1, "offset": 0}`.
Если в запросе есть `parameters.camera_id`, пиксели перед инференсом пересчитываются как
`gain * x + offset`. Адрес и пароль приходят из Secret `inference-db`; пароль в репозитории тестовый.

```sh
curl localhost:8080/v2/models/mnist-12/infer -H 'Content-Type: application/json' -d @examples/request-features.json
kubectl exec deployment/inference-redis -- redis-cli set camera:demo '{"gain": -1, "offset": 1}'
# тот же запрос теперь возвращает другие логиты
```

Нет признаков для камеры — ответ 400, база недоступна — 503. Запросы без `camera_id` от базы не зависят.

## Проверки и CI/CD

[Пайплайн](.github/workflows/ci.yml) собирает образ, запускает его с лимитами 4 CPU / 16 ГБ, прогоняет
тесты контракта и fuzzing по OpenAPI (Schemathesis), сверяет пакеты из SBOM с `requirements.txt`.
После этого образ для amd64 и arm64 публикуется в GHCR, размер каждого проверяется (< 1 ГБ).
Тег `vX.Y.Z` в git создаёт образ `X.Y.Z`. Тег `latest` указывает на образ из ДЗ1.

Нагрузочное тестирование: [отчёт](loadtest/REPORT.md).

Тесты против запущенного сервера:

```sh
BASE_URL=http://localhost:8080 uv run --no-project --with pytest,httpx pytest -q tests
```
