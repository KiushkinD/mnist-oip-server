"""Download the model to MODEL_PATH; run by the Kubernetes Job.

The file appears under its final name only when complete and verified, so
replicas waiting for it never read a partial download.
"""

import hashlib
import os
import sys
import time
import urllib.request
from pathlib import Path

ATTEMPTS = 20


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    url, expected = os.environ["MODEL_URL"], os.environ["MODEL_SHA256"]
    target = Path(os.environ["MODEL_PATH"])
    if target.exists() and sha256(target) == expected:
        print(f"{target} is already in place")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".partial")
    for attempt in range(1, ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(url, timeout=20) as response:
                partial.write_bytes(response.read())
            if sha256(partial) != expected:
                raise ValueError("checksum mismatch")
            partial.chmod(0o444)
            partial.replace(target)
            print(f"downloaded {url} to {target}, {target.stat().st_size} bytes")
            return
        except (OSError, ValueError) as exc:
            print(f"attempt {attempt}/{ATTEMPTS} failed: {exc!r}", flush=True)
            time.sleep(3)
    sys.exit("model download failed")


if __name__ == "__main__":
    main()
