#!/usr/bin/env python3

import argparse
import json
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import measure
import train


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild model/ from adapter/ and check it against the training manifest.")
    parser.add_argument("run", type=Path, help="folder written by train.py")
    args = parser.parse_args()
    expected = json.loads((args.run / "run_manifest.json").read_text())["weights_sha256"]
    adapter = "adapter/adapter_model.safetensors"
    if train.file_sha256(args.run / adapter) != expected[adapter]:
        raise SystemExit(f"{adapter} is not the one in the manifest")
    base = AutoModelForCausalLM.from_pretrained(measure.MODEL, revision=measure.REVISION, dtype=torch.float32)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = PeftModel.from_pretrained(base.to(device), args.run / "adapter").merge_and_unload()
    model.to(torch.bfloat16).save_pretrained(args.run / "model")
    AutoTokenizer.from_pretrained(measure.MODEL, revision=measure.REVISION).save_pretrained(args.run / "model")
    same = train.file_sha256(args.run / "model/model.safetensors") == expected["model/model.safetensors"]
    print("ok: same weights as the training run" if same else "different weights from the training run")
    if not same:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
