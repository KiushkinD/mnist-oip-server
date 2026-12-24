"""Fail if the image contains Python packages other than those in requirements.txt."""

import json
import re
import sys


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


sbom_path, requirements_path = sys.argv[1:]
with open(sbom_path) as f:
    found = {normalize(a["name"]) for a in json.load(f)["artifacts"] if a["type"] == "python"}
with open(requirements_path) as f:
    expected = {normalize(line.split("==")[0]) for line in f if "==" in line}

print("python packages in SBOM:", ", ".join(sorted(found)))
if found != expected:
    sys.exit(f"unexpected: {sorted(found - expected)}, missing: {sorted(expected - found)}")
