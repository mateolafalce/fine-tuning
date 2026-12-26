import argparse
import json
import math
import random
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy, logsigmoid
from torch.utils.checkpoint import checkpoint

import measure
import train

PAIRS = measure.HERE / "runs/pairs/dpo-5000.jsonl"
SFT_RUN = measure.HERE / "runs/sft/lora-lr0.0002"
OUT = measure.HERE / "runs/dpo"
SIDES = ("chosen", "rejected")
HEAD_CHUNK = 512
EVALUATIONS = 4
SETTINGS = {
    "beta": 0.1,
    "epochs": 1,
    "batch_size": 16,
    "micro_batch_tokens": 4096,
    "warmup_fraction": train.SETTINGS["warmup_fraction"],
    "max_grad_norm": 1.0,
    "weight_decay": 0.0,
}
LEARNING_RATE = 1e-5


def encode(tokenizer, row):
    sides = {
        side: train.encode(tokenizer, {"id": row["id"], "prompt": row["prompt"], "completion": row[side]}) for side in SIDES
    }
    return {"id": row["id"], "teaches": row["teaches"], **sides}


def split(pairs, sft_rows):
    held_out = {row["id"] for row in train.split(sft_rows)[1]}
    return [p for p in pairs if p["id"] not in held_out], [p for p in pairs if p["id"] in held_out]


def longest_side(pair):
    return max(train.token_count(pair[side]) for side in SIDES)


def groups_of(pairs):
    return train.micro_batches(pairs, SETTINGS["micro_batch_tokens"], longest_side)


def token_losses(head, hidden, targets):
    return cross_entropy(head(hidden).float(), targets, reduction="none")


def log_probabilities(model, examples, device):
    inputs, labels = train.collate(examples, device)
    causal = model.get_base_model()
    targets = labels[:, 1:]
    scored = targets != train.IGNORE
    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        hidden = causal.model(**inputs, use_cache=False).last_hidden_state[:, :-1][scored]
        chunks = zip(hidden.split(HEAD_CHUNK), targets[scored].split(HEAD_CHUNK), strict=True)
        losses = [checkpoint(token_losses, causal.lm_head, *chunk, use_reentrant=False) for chunk in chunks]
    row = scored.nonzero()[:, 0]
    return -torch.zeros(len(examples), device=device).index_add(0, row, torch.cat(losses))


@torch.no_grad()
def reference_log_probabilities(model, pairs, device):
    model.eval()
    reference = {}
    for group in groups_of(pairs):
        sides = [log_probabilities(model, [pair[side] for pair in group], device).tolist() for side in SIDES]
        reference.update({pair["id"]: values for pair, *values in zip(group, *sides, strict=True)})
    model.train()
    return reference


def pair_losses(chosen, rejected, reference):
    gain = chosen - reference[:, 0], rejected - reference[:, 1]
    margin = gain[0] - gain[1]
    return -logsigmoid(SETTINGS["beta"] * margin), margin, *gain


def compare(model, group, reference, device):
    chosen, rejected = (log_probabilities(model, [pair[side] for pair in group], device) for side in SIDES)
    return pair_losses(chosen, rejected, torch.tensor([reference[pair["id"]] for pair in group], device=device))


@torch.no_grad()
def evaluate(model, pairs, reference, device):
    model.eval()
    results = [compare(model, group, reference, device) for group in groups_of(pairs)]
    model.train()
    loss, margin, chosen, rejected = (torch.cat(values).tolist() for values in zip(*results, strict=True))
    return {
        "validation_loss": statistics.fmean(loss),
        "preferred_more": statistics.fmean(value > 0 for value in margin),
        "chosen_log_probability_change": statistics.fmean(chosen),
        "rejected_log_probability_change": statistics.fmean(rejected),
    }


def fit(model, pairs, validation, reference, learning_rate, epochs, device, log):
    parameters = list(train.trainable(model).values())
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=SETTINGS["weight_decay"])
    size = SETTINGS["batch_size"]
    batches = []
    for epoch in range(1, epochs + 1):
        order = random.Random(measure.SEED + epoch).sample(pairs, len(pairs))
        batches += [order[start : start + size] for start in range(0, len(order), size)]
    checks = {math.ceil(len(batches) * n / EVALUATIONS) for n in range(1, EVALUATIONS + 1)}
    history = []
    for step, batch in enumerate(batches, 1):
        clock = time.monotonic()
        rate = learning_rate * train.learning_rate_factor(step - 1, len(batches))
        for group in optimizer.param_groups:
            group["lr"] = rate
        losses, margins = [], []
        for micro in groups_of(batch):
            loss, margin, _, _ = compare(model, micro, reference, device)
            (loss.sum() / len(batch)).backward()
            losses += loss.tolist()
            margins += margin.tolist()
        norm = torch.nn.utils.clip_grad_norm_(parameters, SETTINGS["max_grad_norm"]).item()
        if not math.isfinite(sum(losses)) or not math.isfinite(norm):
            raise SystemExit(f"training diverged at step {step}: loss {sum(losses)}, gradient norm {norm}")
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        log(
            {
                "step": step,
                "loss": statistics.fmean(losses),
                "margin": statistics.fmean(margins),
                "learning_rate": rate,
                "grad_norm": norm,
                "seconds": round(time.monotonic() - clock, 1),
            }
        )
        if step in checks:
            history.append({"step": step, **evaluate(model, validation, reference, device)})
            print(json.dumps(history[-1]), flush=True)
    return history


def run(out_dir, rows, sft_rows, sft_manifest, learning_rate, epochs, git, tokenizer, model, device):
    if (out_dir / "run_manifest.json").exists():
        raise SystemExit(f"{out_dir} already has a finished run")
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs, validation = split([encode(tokenizer, row) for row in rows], sft_rows)
    torch.manual_seed(measure.SEED)
    model = model.to(device)
    model.activation_checkpointing_enable({"use_reentrant": False})
    model.train()
    config = {
        "git": git,
        "model": measure.MODEL,
        "revision": measure.REVISION,
        "seed": measure.SEED,
        "method": "dpo",
        "learning_rate": learning_rate,
        **SETTINGS,
        "epochs": epochs,
        "sft_manifest_sha256": measure.sha256(sft_manifest),
        "trainable_parameters": sum(p.numel() for p in train.trainable(model).values()),
        "rows_sha256": measure.sha256(json.dumps(rows).encode()),
        "train_pairs": len(pairs),
        "train_tokens": sum(train.token_count(pair[side]) for pair in pairs for side in SIDES),
        "validation_pairs": len(validation),
    }
    print(json.dumps(config, indent=2), flush=True)
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    clock = time.monotonic()
    reference = reference_log_probabilities(model, pairs + validation, device)
    reference_seconds = round(time.monotonic() - clock, 1)
    print(f"reference scored in {reference_seconds} s", flush=True)
    with (out_dir / "steps.jsonl").open("w") as steps:

        def log(record):
            steps.write(json.dumps(record) + "\n")
            steps.flush()
            if record["step"] % 10 == 0:
                print(json.dumps(record), flush=True)

        history = fit(model, pairs, validation, reference, learning_rate, epochs, device, log)
    peak = train.peak_memory_gb(device)
    train.save(model, tokenizer, "lora", out_dir)
    record = {
        "config": config,
        "started_at": started_at,
        "reference_seconds": reference_seconds,
        "training_seconds": round(time.monotonic() - clock - reference_seconds, 1),
        "history": history,
        "peak_memory_gb": peak,
    }
    return train.finish(out_dir, record)


def main():
    parser = argparse.ArgumentParser(description="Continue the LoRA from SFT with DPO on the caveman and original replies.")
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--epochs", type=int, default=SETTINGS["epochs"])
    parser.add_argument("--sft-run", type=Path, default=SFT_RUN, help="folder of a LoRA run written by train.py")
    parser.add_argument("--longest", type=int, help="use only this many pairs, the longest ones, to check memory and speed")
    parser.add_argument("--git-sha", help="commit of this code when it runs outside its git repository")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("this needs an NVIDIA GPU")
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = [json.loads(line) for line in PAIRS.read_text().splitlines()]
    sft_rows = [json.loads(line) for line in train.DATA.read_text().splitlines()]
    name = f"dpo-lr{args.learning_rate:g}"
    if args.longest:
        held_out = {row["id"] for row in train.split(sft_rows)[1]}
        rows.sort(key=lambda row: -len(row["prompt"] + max(row["chosen"], row["rejected"], key=len)))
        rows = rows[: args.longest] + [row for row in rows[args.longest :] if row["id"] in held_out][:4]
        name += f"-longest{args.longest}"
    git = measure.git_state(args.git_sha)
    sft_manifest = (args.sft_run / "run_manifest.json").read_bytes()
    tokenizer = AutoTokenizer.from_pretrained(measure.MODEL, revision=measure.REVISION)
    base = AutoModelForCausalLM.from_pretrained(measure.MODEL, revision=measure.REVISION, dtype=torch.float32)
    model = PeftModel.from_pretrained(base, args.sft_run / "adapter", is_trainable=True)
    manifest = run(OUT / name, rows, sft_rows, sft_manifest, args.learning_rate, args.epochs, git, tokenizer, model, "cuda")
    print(f"peak memory: {manifest['peak_memory_gb']} GB, saved in {OUT / name}")


if __name__ == "__main__":
    main()
