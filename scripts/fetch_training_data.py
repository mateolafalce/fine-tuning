#!/usr/bin/env python3

import hashlib
import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
HUB = "https://huggingface.co/datasets"
SOURCES = {
    "gsm8k_test.jsonl": (
        "https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl",
        "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
    ),
    "gsm8k_train.jsonl": (
        "https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/train.jsonl",
        "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465",
    ),
    "dolly_15k.jsonl": (
        f"{HUB}/databricks/databricks-dolly-15k/resolve/bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a/databricks-dolly-15k.jsonl",
        "2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec",
    ),
    "code_alpaca_20k.json": (
        f"{HUB}/sahil2801/CodeAlpaca-20k/resolve/152bb5e9a29651266b018106053980070a0521a1/code_alpaca_20k.json",
        "58d136bb7ea8e4b7c5b6ef08831da905d0abfafeb56f8fa519083089dd6a210e",
    ),
}


def main() -> None:
    for name, (url, expected) in SOURCES.items():
        path = DATA / name
        if not path.exists():
            with urllib.request.urlopen(url, timeout=60) as response:
                content = response.read()
        else:
            content = path.read_bytes()
        actual = hashlib.sha256(content).hexdigest()
        if actual != expected:
            raise SystemExit(f"{name}: sha256 is {actual}, expected {expected}")
        path.write_bytes(content)
        print(f"ok: {name}")


if __name__ == "__main__":
    main()
