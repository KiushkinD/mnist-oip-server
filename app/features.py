"""Camera calibration features stored in Redis.

The key `camera:<id>` holds JSON {"gain": <number>, "offset": <number>}: pixels are
corrected as `gain * x + offset` before inference.
"""

import json
import math
import os
from dataclasses import dataclass
from typing import Any, Self

import numpy as np
from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.model import FP32_MAX


class UnknownCamera(ValueError):
    """The request refers to a camera that has no features."""


class FeatureStoreError(RuntimeError):
    """Redis is unreachable or holds invalid features."""


@dataclass(frozen=True)
class Calibration:
    gain: float
    offset: float

    def apply(self, x: np.ndarray) -> np.ndarray:
        corrected = x.astype(np.float64) * self.gain + self.offset
        return np.clip(corrected, -FP32_MAX, FP32_MAX).astype(np.float32)


class CameraFeatures:
    def __init__(self, client: Redis | None) -> None:
        self._client = client

    @classmethod
    def from_env(cls) -> Self:
        host = os.getenv("REDIS_HOST")
        if not host:
            return cls(None)
        return cls(
            Redis(
                host=host,
                port=int(os.getenv("REDIS_PORT", "6379")),
                password=os.getenv("REDIS_PASSWORD"),
                decode_responses=True,
                socket_connect_timeout=2,
                socket_timeout=2,
            )
        )

    async def get(self, camera_id: Any) -> Calibration:
        if not isinstance(camera_id, str):
            raise UnknownCamera("parameters.camera_id must be a string")
        if self._client is None:
            raise UnknownCamera("parameters.camera_id is not supported: no feature store")
        try:
            # Read on every request, so that updated features apply immediately.
            value = await self._client.get(f"camera:{camera_id}")
        except UnicodeEncodeError:
            value = None
        except (RedisError, OSError) as exc:
            raise FeatureStoreError(repr(exc)) from exc
        if value is None:
            raise UnknownCamera(f"no features for camera '{camera_id}'")
        try:
            fields = json.loads(value)
            calibration = Calibration(float(fields["gain"]), float(fields["offset"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise FeatureStoreError(f"invalid features of '{camera_id}': {exc!r}") from exc
        if not (math.isfinite(calibration.gain) and math.isfinite(calibration.offset)):
            raise FeatureStoreError(f"non-finite features of '{camera_id}'")
        return calibration

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
