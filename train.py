import argparse
import hashlib
import json
import math
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy

import measure

DATA = measure.HERE / "runs/pairs/sft-5000.jsonl"
OUT = measure.HERE / "runs/sft"
VALIDATION_EVERY = 20
IGNORE = -100
SETTINGS = {
    "epochs": 3,
    "batch_size": 16,
    "micro_batch_tokens": 4096,
    "warmup_fraction": 0.05,
    "max_grad_norm": 1.0,
    "weight_decay": 0.0,
}
LORA = {"r": 16, "lora_alpha": 32, "lora_dropout": 0.0, "target_modules": "all-linear"}
LEARNING_RATES = {"lora": 2e-4, "full": 1e-5}


def encode(tokenizer, row):
    prompt = tokenizer.encode(row["prompt"], add_special_tokens=False)
    completion = tokenizer.encode(row["completion"], add_special_tokens=False)
    end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    return {
        "id": row["id"],
        "input_ids": prompt + completion + [end],
        "labels": [IGNORE] * len(prompt) + completion + [end],
    }


def split(examples):
    train = [example for n, example in enumerate(examples) if n % VALIDATION_EVERY]
    return train, examples[::VALIDATION_EVERY]


def completion_tokens(examples):
    return sum(label != IGNORE for example in examples for label in example["labels"])


def token_count(example):
    return len(example["input_ids"])


def micro_batches(examples, max_tokens, size=token_count):
    groups = []
    for example in sorted(examples, key=size):
        if groups and (len(groups[-1]) + 1) * size(example) <= max_tokens:
            groups[-1].append(example)
        else:
            groups.append([example])
    return groups


def collate(examples, device):
    width = max(len(example["input_ids"]) for example in examples)

    def pad(key, value):
        return torch.tensor([e[key] + [value] * (width - len(e[key])) for e in examples], device=device)

    mask = [[1] * len(e["input_ids"]) + [0] * (width - len(e["input_ids"])) for e in examples]
    return {"input_ids": pad("input_ids", 0), "attention_mask": torch.tensor(mask, device=device)}, pad("labels", IGNORE)


def summed_loss(model, examples, device):
    inputs, labels = collate(examples, device)
    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        logits = model(**inputs, use_cache=False).logits
    targets = labels[:, 1:]
    scored = targets != IGNORE
    return cross_entropy(logits[:, :-1][scored].float(), targets[scored], reduction="sum")


@torch.no_grad()
def mean_loss(model, examples, device):
    model.eval()
    groups = micro_batches(examples, SETTINGS["micro_batch_tokens"])
    total = sum(summed_loss(model, group, device).item() for group in groups)
    model.train()
    return total / completion_tokens(examples)


def learning_rate_factor(step, steps):
    warmup = max(1, math.ceil(SETTINGS["warmup_fraction"] * steps))
    return min((step + 1) / warmup, (steps - step) / max(1, steps - warmup))


def prepare(model, method):
    if method == "lora":
        from peft import LoraConfig, get_peft_model

        model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", **LORA))
    model.activation_checkpointing_enable({"use_reentrant": False})
    return model.train()


def trainable(model):
    return {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}


def snapshot(model):
    return {name: parameter.detach().to("cpu", copy=True) for name, parameter in trainable(model).items()}


@torch.no_grad()
def restore(model, saved):
    for name, parameter in trainable(model).items():
        parameter.copy_(saved[name])


def fit(model, train, validation, learning_rate, epochs, device, log):
    parameters = list(trainable(model).values())
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=SETTINGS["weight_decay"])
    size = SETTINGS["batch_size"]
    steps = epochs * math.ceil(len(train) / size)
    history = [{"epoch": 0, "validation_loss": mean_loss(model, validation, device)}]
    print(f"before training: validation loss {history[0]['validation_loss']:.4f}", flush=True)
    best, step = None, 0
    for epoch in range(1, epochs + 1):
        order = random.Random(measure.SEED + epoch).sample(train, len(train))
        clock, epoch_loss = time.monotonic(), 0.0
        for start in range(0, len(order), size):
            batch = order[start : start + size]
            tokens = completion_tokens(batch)
            rate = learning_rate * learning_rate_factor(step, steps)
            for group in optimizer.param_groups:
                group["lr"] = rate
            loss = 0.0
            for micro in micro_batches(batch, SETTINGS["micro_batch_tokens"]):
                part = summed_loss(model, micro, device)
                (part / tokens).backward()
                loss += part.item()
            norm = torch.nn.utils.clip_grad_norm_(parameters, SETTINGS["max_grad_norm"]).item()
            if not math.isfinite(loss) or not math.isfinite(norm):
                raise SystemExit(f"training diverged at step {step}: loss {loss}, gradient norm {norm}")
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            epoch_loss += loss
            log({"step": step, "epoch": epoch, "loss": loss / tokens, "learning_rate": rate, "grad_norm": norm})
        seconds = time.monotonic() - clock
        result = {
            "epoch": epoch,
            "train_loss": epoch_loss / completion_tokens(train),
            "validation_loss": mean_loss(model, validation, device),
            "seconds": round(seconds, 1),
            "tokens_per_second": round(sum(len(e["input_ids"]) for e in train) / seconds),
        }
        history.append(result)
        print(json.dumps(result), flush=True)
        if best is None or result["validation_loss"] < history[best[0]]["validation_loss"]:
            best = (epoch, snapshot(model))
    restore(model, best[1])
    return history, best[0]


def save(model, tokenizer, method, out_dir):
    if method == "lora":
        model.save_pretrained(out_dir / "adapter")
        model = model.merge_and_unload()
    model.to(torch.bfloat16).save_pretrained(out_dir / "model")
    tokenizer.save_pretrained(out_dir / "model")


def file_sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def finish(out_dir, record):
    weights = {str(path.relative_to(out_dir)): file_sha256(path) for path in sorted(out_dir.rglob("*.safetensors"))}
    manifest = {**record, "environment": measure.environment(), "weights_sha256": weights}
    measure.write_atomic(out_dir / "run_manifest.json", json.dumps(manifest, indent=2) + "\n")
    return manifest


def peak_memory_gb(device):
    return round(torch.cuda.max_memory_allocated() / 1e9, 1) if device == "cuda" else None


def run(out_dir, method, rows, learning_rate, epochs, git, tokenizer, model, device):
    if (out_dir / "run_manifest.json").exists():
        raise SystemExit(f"{out_dir} already has a finished run")
    out_dir.mkdir(parents=True, exist_ok=True)
    examples = [encode(tokenizer, row) for row in rows]
    train, validation = split(examples)
    torch.manual_seed(measure.SEED)
    model = prepare(model.to(device), method)
    config = {
        "git": git,
        "model": measure.MODEL,
        "revision": measure.REVISION,
        "seed": measure.SEED,
        "method": method,
        "learning_rate": learning_rate,
        **SETTINGS,
        "epochs": epochs,
        "lora": LORA if method == "lora" else None,
        "trainable_parameters": sum(p.numel() for p in trainable(model).values()),
        "rows_sha256": measure.sha256(json.dumps(rows).encode()),
        "train_rows": len(train),
        "train_completion_tokens": completion_tokens(train),
        "validation_rows": len(validation),
        "validation_ids_sha256": measure.sha256(json.dumps([e["id"] for e in validation]).encode()),
    }
    print(json.dumps(config, indent=2), flush=True)
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with (out_dir / "steps.jsonl").open("w") as steps:

        def log(record):
            steps.write(json.dumps(record) + "\n")
            steps.flush()
            if record["step"] % 10 == 0:
                print(json.dumps(record), flush=True)

        history, best_epoch = fit(model, train, validation, learning_rate, epochs, device, log)
    peak = peak_memory_gb(device)
    save(model, tokenizer, method, out_dir)
    record = {
        "config": config,
        "started_at": started_at,
        "history": history,
        "best_epoch": best_epoch,
        "peak_memory_gb": peak,
    }
    return finish(out_dir, record)


def main():
    parser = argparse.ArgumentParser(description="Fine-tune the model on the caveman replies, with LoRA or with every weight.")
    parser.add_argument("method", choices=LEARNING_RATES)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--learning-rate", type=float, help=f"default: {LEARNING_RATES}")
    parser.add_argument("--epochs", type=int, default=SETTINGS["epochs"])
    parser.add_argument("--longest", type=int, help="use only this many rows, the longest ones, to check memory and speed")
    parser.add_argument("--git-sha", help="commit of this code when it runs outside its git repository")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("this needs an NVIDIA GPU")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    learning_rate = args.learning_rate or LEARNING_RATES[args.method]
    rows = [json.loads(line) for line in args.data.read_text().splitlines()]
    name = f"{args.method}-lr{learning_rate:g}"
    if args.longest:
        rows = sorted(rows, key=lambda row: -len(row["prompt"] + row["completion"]))[: args.longest]
        name += f"-longest{args.longest}"
    git = measure.git_state(args.git_sha)
    tokenizer = AutoTokenizer.from_pretrained(measure.MODEL, revision=measure.REVISION)
    model = AutoModelForCausalLM.from_pretrained(measure.MODEL, revision=measure.REVISION, dtype=torch.float32)
    manifest = run(OUT / name, args.method, rows, learning_rate, args.epochs, git, tokenizer, model, "cuda")
    print(f"best epoch: {manifest['best_epoch']}, peak memory: {manifest['peak_memory_gb']} GB, saved in {OUT / name}")


if __name__ == "__main__":
    main()
