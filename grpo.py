import argparse
import json
import math
import random
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy
from torch.utils.checkpoint import checkpoint

import make_pairs
import measure
import train

SFT_RUN = measure.HERE / "runs/sft/lora-lr0.0002"
OUT = measure.HERE / "runs/grpo"
HEAD_CHUNK = 512
EVALUATIONS = 4
CHUNK = 50
VALIDATION_EVERY = 20
SIZE = 1000
SETTINGS = {
    "group_size": 8,
    "beta": 0.04,
    "epsilon": 0.2,
    "length_coef": 1.0,
    "max_tokens": measure.MODES["cot"]["max_tokens"],
    "epochs": 1,
    "batch_size": 4,
    "micro_batch_tokens": 4096,
    "warmup_fraction": train.SETTINGS["warmup_fraction"],
    "max_grad_norm": 1.0,
    "weight_decay": 0.0,
}
LEARNING_RATE = 1e-5


def gsm8k_pool():
    rows, _ = make_pairs.split_questions()
    return [row for row in rows if row["source"] == "gsm8k"]


def sample_questions(rows, size):
    if size < VALIDATION_EVERY or size > len(rows):
        raise SystemExit(f"--size must be between {VALIDATION_EVERY} and {len(rows)}")
    chosen = random.Random(measure.SEED).sample(rows, size)
    train_rows = [row for n, row in enumerate(chosen) if n % VALIDATION_EVERY]
    validation = chosen[::VALIDATION_EVERY]
    return train_rows, validation


def prompt_ids(tokenizer, question):
    return tokenizer.apply_chat_template(
        measure.messages("original", question),
        add_generation_prompt=True,
        enable_thinking=True,
        return_dict=False,
    )


def end_id(tokenizer):
    return tokenizer.convert_tokens_to_ids("<|im_end|>")


def with_end(token_ids, tokenizer):
    end = end_id(tokenizer)
    ids = list(token_ids)
    if not ids or ids[-1] != end:
        ids.append(end)
    return ids


def encode_completion(prompt, completion, tokenizer):
    completion = with_end(completion, tokenizer)
    return {
        "input_ids": list(prompt) + completion,
        "labels": [train.IGNORE] * len(prompt) + completion,
    }


def boxed_answer(answer):
    return "\\boxed{" in answer


def reward(answer, gold, output_tokens, truncated, finished):
    if truncated or not finished or not answer:
        return -1.0
    prediction, correct = measure.grade_number(answer, gold)
    if not boxed_answer(answer) or not correct or prediction is None:
        return 0.0
    return 1.0 - SETTINGS["length_coef"] * output_tokens / SETTINGS["max_tokens"]


def score_completion(gold, out_ids, finish_reason, tokenizer, think_end_id):
    cot, answer_ids = measure.split_cot(out_ids, "cot", think_end_id)
    answer = tokenizer.decode(answer_ids, skip_special_tokens=True).strip()
    truncated = finish_reason == "length"
    finished = bool(answer_ids) and not truncated
    value = reward(answer, gold, len(out_ids), truncated, finished)
    prediction, correct = measure.grade_number(answer, gold)
    return {
        "token_ids": list(out_ids),
        "output_tokens": len(out_ids),
        "truncated": truncated,
        "finished": finished,
        "answer": answer,
        "prediction": prediction,
        "correct": bool(correct and boxed_answer(answer) and finished),
        "reward": value,
        "cot_tokens": len(cot),
        "answer_tokens": len(answer_ids),
    }


def advantages(rewards):
    mean = statistics.fmean(rewards)
    return [value - mean for value in rewards]


def groups_of(examples):
    return train.micro_batches(examples, SETTINGS["micro_batch_tokens"])


def token_losses(head, hidden, targets):
    return cross_entropy(head(hidden).float(), targets, reduction="none")


def token_log_probabilities(model, examples, device):
    inputs, labels = train.collate(examples, device)
    causal = model.get_base_model()
    targets = labels[:, 1:]
    scored = targets != train.IGNORE
    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        hidden = causal.model(**inputs, use_cache=False).last_hidden_state[:, :-1][scored]
        chunks = zip(hidden.split(HEAD_CHUNK), targets[scored].split(HEAD_CHUNK), strict=True)
        losses = [checkpoint(token_losses, causal.lm_head, *chunk, use_reentrant=False) for chunk in chunks]
    counts = scored.sum(dim=1).tolist()
    return list((-torch.cat(losses)).split(counts))


def pad_log_probabilities(rows, width, device):
    values = torch.zeros(len(rows), width, device=device)
    mask = torch.zeros(len(rows), width, device=device)
    for n, row in enumerate(rows):
        values[n, : len(row)] = row
        mask[n, : len(row)] = 1
    return values, mask


def grpo_losses(log_prob, old_log_prob, ref_log_prob, advantage, mask):
    ratio = (log_prob - old_log_prob).exp()
    clipped = ratio.clamp(1 - SETTINGS["epsilon"], 1 + SETTINGS["epsilon"])
    surrogate = torch.min(ratio * advantage[:, None], clipped * advantage[:, None])
    kl = (ref_log_prob - log_prob).exp() - (ref_log_prob - log_prob) - 1
    token = (-surrogate + SETTINGS["beta"] * kl) * mask
    return token.sum() / (len(log_prob) * SETTINGS["max_tokens"]), kl.mul(mask).sum() / mask.sum().clamp_min(1)


def merged_model_dir(sft_run, tokenizer):
    ready = sft_run / "model"
    if (ready / "config.json").exists():
        return ready
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    target = OUT / "sft-model"
    if (target / "config.json").exists():
        return target
    target.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base = AutoModelForCausalLM.from_pretrained(measure.MODEL, revision=measure.REVISION, dtype=torch.float32)
    model = PeftModel.from_pretrained(base.to(device), sft_run / "adapter").merge_and_unload()
    model.to(torch.bfloat16).save_pretrained(target)
    tokenizer.save_pretrained(target)
    return target


def rollout_path(size):
    return OUT / f"rollouts-{size}.jsonl"


def generate_config(size, git, sft_manifest, questions):
    return {
        "git": git,
        "model": measure.MODEL,
        "revision": measure.REVISION,
        "seed": measure.SEED,
        "size": size,
        "group_size": SETTINGS["group_size"],
        "sampling": {**measure.MODES["cot"], "n": SETTINGS["group_size"]},
        "sft_manifest_sha256": measure.sha256(sft_manifest),
        "question_ids_sha256": measure.sha256(json.dumps([row["id"] for row in questions]).encode()),
        "length_coef": SETTINGS["length_coef"],
        "max_tokens": SETTINGS["max_tokens"],
    }


def read_rollouts(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()]


def finish_generate(path, manifest_path, config, done, started_at, seconds):
    rewards = [c["reward"] for row in done for c in row["completions"]]
    manifest = {
        "config": config,
        "started_at": started_at,
        "seconds": round(seconds, 1),
        "questions": len(done),
        "completions": len(rewards),
        "mean_reward": statistics.fmean(rewards),
        "accuracy": statistics.fmean(c["correct"] for row in done for c in row["completions"]),
        "mean_output_tokens": statistics.fmean(c["output_tokens"] for row in done for c in row["completions"]),
        "rollouts_sha256": measure.sha256(path.read_bytes()),
        "environment": measure.environment(),
    }
    measure.write_atomic(manifest_path, json.dumps(manifest, indent=2) + "\n")
    return manifest


def generate(size, git, sft_run, load_backend):
    pool = gsm8k_pool()
    train_rows, validation = sample_questions(pool, size)
    questions = train_rows + validation
    held_out = {row["id"] for row in validation}
    OUT.mkdir(parents=True, exist_ok=True)
    path = rollout_path(size)
    manifest_path = OUT / f"generate-{size}.json"
    sft_manifest = (sft_run / "run_manifest.json").read_bytes()
    config = generate_config(size, git, sft_manifest, questions)
    manifest = measure.open_manifest(manifest_path, config)
    done = read_rollouts(path)
    if [row["id"] for row in done] != [row["id"] for row in questions[: len(done)]]:
        raise SystemExit(f"{path} does not match the sampled questions")
    pending = questions[len(done) :]
    if not pending:
        if "rollouts_sha256" in manifest:
            print("every question already has rollouts")
            return manifest
        return finish_generate(path, manifest_path, config, done, manifest.get("started_at"), 0)
    tokenizer, complete = load_backend()
    think_end_id = tokenizer.convert_tokens_to_ids("</think>")
    sampling = {**measure.MODES["cot"], "n": SETTINGS["group_size"]}
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    clock = time.monotonic()
    for start in range(0, len(pending), CHUNK):
        batch = pending[start : start + CHUNK]
        prompts = [prompt_ids(tokenizer, row["question"]) for row in batch]
        outputs = complete(prompts, sampling)
        expected = len(batch) * SETTINGS["group_size"]
        if len(outputs) != expected:
            raise SystemExit(f"expected {expected} completions, got {len(outputs)}")
        rows = []
        for n, (row, prompt) in enumerate(zip(batch, prompts, strict=True)):
            group = outputs[n * SETTINGS["group_size"] : (n + 1) * SETTINGS["group_size"]]
            completions = [
                score_completion(row["gold"], out, reason, tokenizer, think_end_id) for out, reason in group
            ]
            rows.append(
                {
                    "id": row["id"],
                    "split": "validation" if row["id"] in held_out else "train",
                    "question": row["question"],
                    "gold": row["gold"],
                    "prompt_ids": prompt,
                    "completions": completions,
                }
            )
        done.extend(rows)
        text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in done)
        measure.write_atomic(path, text)
        tokens = sum(c["output_tokens"] for row in rows for c in row["completions"])
        print(f"{len(done)}/{len(questions)} questions, {tokens} tokens", flush=True)
    return finish_generate(path, manifest_path, config, done, started_at, time.monotonic() - clock)


def encode_group(row, tokenizer):
    examples = []
    rewards = [completion["reward"] for completion in row["completions"]]
    for n, (completion, advantage) in enumerate(zip(row["completions"], advantages(rewards), strict=True)):
        encoded = encode_completion(row["prompt_ids"], completion["token_ids"], tokenizer)
        examples.append(
            {
                "id": row["id"],
                "index": n,
                "split": row["split"],
                "reward": completion["reward"],
                "advantage": advantage,
                "correct": completion["correct"],
                "output_tokens": completion["output_tokens"],
                **encoded,
            }
        )
    return examples


def flatten(groups):
    return [example for group in groups for example in group]


@torch.no_grad()
def attach_reference(model, examples, device):
    model.eval()
    for group in groups_of(examples):
        for example, values in zip(group, token_log_probabilities(model, group, device), strict=True):
            example["old"] = values.tolist()
            example["ref"] = values.tolist()
    model.train()


def compare(model, examples, device):
    log_prob = token_log_probabilities(model, examples, device)
    old_rows = [torch.tensor(example["old"], device=device) for example in examples]
    ref_rows = [torch.tensor(example["ref"], device=device) for example in examples]
    width = max(len(row) for row in [*log_prob, *old_rows, *ref_rows])
    current, mask = pad_log_probabilities(log_prob, width, device)
    old, _ = pad_log_probabilities(old_rows, width, device)
    ref, _ = pad_log_probabilities(ref_rows, width, device)
    advantage = torch.tensor([example["advantage"] for example in examples], device=device)
    return grpo_losses(current, old, ref, advantage, mask)


@torch.no_grad()
def evaluate(model, examples, device):
    model.eval()
    losses, kls = [], []
    for group in groups_of(examples):
        loss, kl = compare(model, group, device)
        losses.append(loss.item())
        kls.append(kl.item())
    model.train()
    return {
        "validation_loss": statistics.fmean(losses),
        "validation_kl": statistics.fmean(kls),
    }


def fit(model, examples, validation, learning_rate, epochs, device, log):
    parameters = list(train.trainable(model).values())
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=SETTINGS["weight_decay"])
    size = SETTINGS["batch_size"] * SETTINGS["group_size"]
    batches = []
    for epoch in range(1, epochs + 1):
        order = random.Random(measure.SEED + epoch).sample(examples, len(examples))
        batches += [order[start : start + size] for start in range(0, len(order), size)]
    checks = {math.ceil(len(batches) * n / EVALUATIONS) for n in range(1, EVALUATIONS + 1)}
    history = [evaluate(model, validation, device)]
    print(json.dumps({"step": 0, **history[0]}), flush=True)
    for step, batch in enumerate(batches, 1):
        clock = time.monotonic()
        rate = learning_rate * train.learning_rate_factor(step - 1, len(batches))
        for group in optimizer.param_groups:
            group["lr"] = rate
        losses, kls = [], []
        for micro in groups_of(batch):
            loss, kl = compare(model, micro, device)
            (loss * len(micro) / len(batch)).backward()
            losses.append(loss.item())
            kls.append(kl.item())
        norm = torch.nn.utils.clip_grad_norm_(parameters, SETTINGS["max_grad_norm"]).item()
        if not math.isfinite(sum(losses)) or not math.isfinite(norm):
            raise SystemExit(f"training diverged at step {step}: loss {sum(losses)}, gradient norm {norm}")
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        log(
            {
                "step": step,
                "loss": statistics.fmean(losses),
                "kl": statistics.fmean(kls),
                "learning_rate": rate,
                "grad_norm": norm,
                "seconds": round(time.monotonic() - clock, 1),
            }
        )
        if step in checks:
            history.append({"step": step, **evaluate(model, validation, device)})
            print(json.dumps(history[-1]), flush=True)
    return history


def run(out_dir, rollouts, generate_manifest, sft_manifest, learning_rate, epochs, git, tokenizer, model, device):
    if (out_dir / "run_manifest.json").exists():
        raise SystemExit(f"{out_dir} already has a finished run")
    out_dir.mkdir(parents=True, exist_ok=True)
    encoded = [example for row in rollouts for example in encode_group(row, tokenizer)]
    train_examples = [example for example in encoded if example["split"] == "train"]
    validation = [example for example in encoded if example["split"] == "validation"]
    torch.manual_seed(measure.SEED)
    model = model.to(device)
    model.activation_checkpointing_enable({"use_reentrant": False})
    model.train()
    config = {
        "git": git,
        "model": measure.MODEL,
        "revision": measure.REVISION,
        "seed": measure.SEED,
        "method": "grpo",
        "learning_rate": learning_rate,
        **SETTINGS,
        "epochs": epochs,
        "sft_manifest_sha256": measure.sha256(sft_manifest),
        "generate_manifest_sha256": measure.sha256(generate_manifest),
        "trainable_parameters": sum(p.numel() for p in train.trainable(model).values()),
        "train_questions": len({example["id"] for example in train_examples}),
        "train_completions": len(train_examples),
        "validation_questions": len({example["id"] for example in validation}),
        "validation_completions": len(validation),
    }
    print(json.dumps(config, indent=2), flush=True)
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    clock = time.monotonic()
    attach_reference(model, train_examples, device)
    attach_reference(model, validation, device)
    reference_seconds = round(time.monotonic() - clock, 1)
    print(f"reference scored in {reference_seconds} s", flush=True)
    with (out_dir / "steps.jsonl").open("w") as steps:

        def log(record):
            steps.write(json.dumps(record) + "\n")
            steps.flush()
            if record["step"] % 10 == 0:
                print(json.dumps(record), flush=True)

        history = fit(model, train_examples, validation, learning_rate, epochs, device, log)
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
    parser = argparse.ArgumentParser(description="Continue the LoRA from SFT with GRPO on GSM8K train.")
    parser.add_argument("command", choices=["generate", "train"])
    parser.add_argument("--size", type=int, default=SIZE, help="GSM8K train questions, including validation")
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--epochs", type=int, default=SETTINGS["epochs"])
    parser.add_argument("--sft-run", type=Path, default=SFT_RUN, help="folder of a LoRA run written by train.py")
    parser.add_argument("--longest", type=int, help="use only this many questions, the longest ones, to check memory and speed")
    parser.add_argument("--git-sha", help="commit of this code when it runs outside its git repository")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("this needs an NVIDIA GPU")
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    git = measure.git_state(args.git_sha)
    tokenizer = AutoTokenizer.from_pretrained(measure.MODEL, revision=measure.REVISION)
    if args.command == "generate":
        model_dir = merged_model_dir(args.sft_run, tokenizer)
        manifest = generate(
            args.size,
            git,
            args.sft_run,
            lambda: measure.vllm_backend(str(model_dir), None),
        )
        print(f"mean reward {manifest['mean_reward']:.3f}, saved in {rollout_path(args.size)}")
        return
    path = rollout_path(args.size)
    generate_manifest = (OUT / f"generate-{args.size}.json").read_bytes()
    rollouts = read_rollouts(path)
    if args.longest:
        rollouts = sorted(rollouts, key=lambda row: -max(c["output_tokens"] for c in row["completions"]))
        held_out = [row for row in rollouts if row["split"] == "validation"][:4]
        rollouts = rollouts[: args.longest] + held_out
    sft_manifest = (args.sft_run / "run_manifest.json").read_bytes()
    base = AutoModelForCausalLM.from_pretrained(measure.MODEL, revision=measure.REVISION, dtype=torch.float32)
    model = PeftModel.from_pretrained(base, args.sft_run / "adapter", is_trainable=True)
    name = f"grpo-lr{args.learning_rate:g}-n{args.size}"
    if args.longest:
        name += f"-longest{args.longest}"
    manifest = run(OUT / name, rollouts, generate_manifest, sft_manifest, args.learning_rate, args.epochs, git, tokenizer, model, "cuda")
    print(f"peak memory: {manifest['peak_memory_gb']} GB, saved in {OUT / name}")


if __name__ == "__main__":
    main()
