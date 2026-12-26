import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import random
import re
import statistics
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import benchmarks

HERE = Path(__file__).parent
MODEL = "Qwen/Qwen3-1.7B"
REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
SEED = 0

PROMPTS = {
    "original": None,
    "brief": "Answer briefly.",
    "caveman": (HERE / "data/caveman_rules.md").read_text(),
}
MODES = {
    "no_cot": dict(temperature=0.7, top_p=0.8, top_k=20, max_tokens=2048),
    "cot": dict(temperature=0.6, top_p=0.95, top_k=20, max_tokens=8192),
}
CONDITIONS = [(mode, prompt) for mode in MODES for prompt in PROMPTS]
FINAL_ANSWER = "\n\nPut the final numeric answer within \\boxed{}."
LONG_COT_TOKENS = 16384

NUMBER = re.compile(r"-?(?:\d[\d,]*)?\.?\d+")


def to_number(text):
    found = NUMBER.findall(text)
    return float(found[-1].replace(",", "")) if found else None


def predicted_number(answer):
    boxed = answer.rfind("\\boxed{")
    if boxed >= 0:
        return to_number(answer[boxed:].split("\n")[0].split("}")[0])
    return to_number(answer)


def grade_number(answer, gold):
    prediction = predicted_number(answer)
    return prediction, prediction is not None and abs(prediction - gold) < 1e-6


def gsm8k_questions(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return [(i, row["question"], to_number(row["answer"].split("####")[1])) for i, row in enumerate(rows)]


@dataclass(frozen=True)
class Benchmark:
    name: str
    file: Path
    instruction: str
    read: Callable
    grade: Callable
    samples: int = 1
    cot_tokens: int = MODES["cot"]["max_tokens"]

    def folder(self, model, questions):
        return f"{model}-n{questions}" if self is GSM8K else f"{model}-{self.name}-n{questions}"

    def sampling(self, mode):
        tokens = {"max_tokens": self.cot_tokens} if mode == "cot" else {}
        return {**MODES[mode], **tokens, "n": self.samples}


GSM8K = Benchmark("gsm8k", HERE / "data/gsm8k_test.jsonl", FINAL_ANSWER, gsm8k_questions, grade_number)
MATH500 = Benchmark(
    "math500",
    HERE / "data/math_500.jsonl",
    "\n\nPut the final answer within \\boxed{}.",
    benchmarks.math_questions,
    benchmarks.grade_math,
    cot_tokens=LONG_COT_TOKENS,
)
HUMANEVAL = Benchmark(
    "humaneval",
    HERE / "data/humaneval.jsonl.gz",
    "\n\nWrite the complete function in one ```python code block.",
    benchmarks.code_questions,
    benchmarks.grade_code,
    samples=4,
    cot_tokens=LONG_COT_TOKENS,
)
BENCHMARKS = {benchmark.name: benchmark for benchmark in (GSM8K, MATH500, HUMANEVAL)}


def load_questions(limit=None, benchmark=GSM8K):
    if not benchmark.file.exists():
        raise SystemExit(f"{benchmark.file} is missing: run scripts/fetch_training_data.py")
    questions = benchmark.read(benchmark.file)
    if limit:
        return [questions[i] for i in sorted(random.Random(SEED).sample(range(len(questions)), limit))]
    return questions


def messages(prompt, question, instruction=FINAL_ANSWER):
    system = PROMPTS[prompt]
    head = [{"role": "system", "content": system}] if system else []
    return head + [{"role": "user", "content": question + instruction}]


def split_cot(token_ids, mode, think_end_id):
    if mode == "no_cot":
        return [], token_ids
    if think_end_id not in token_ids:
        return token_ids, []
    cut = token_ids.index(think_end_id) + 1
    return token_ids[:cut], token_ids[cut:]


def score(question_id, gold, prompt_ids, out_ids, finish_reason, mode, tokenizer, think_end_id, grade=grade_number):
    cot, answer = split_cot(out_ids, mode, think_end_id)
    text = tokenizer.decode(answer, skip_special_tokens=True).strip()
    prediction, correct = grade(text, gold)
    return {
        "id": question_id,
        "gold": gold if isinstance(gold, (int, float, str)) else None,
        "pred": prediction,
        "correct": correct,
        "truncated": finish_reason == "length",
        "input_tokens": len(prompt_ids),
        "cot_tokens": len(cot),
        "answer_tokens": len(answer),
        "cot": tokenizer.decode(cot, skip_special_tokens=True).strip(),
        "answer": text,
    }


def vllm_backend(model, revision, cot_tokens=MODES["cot"]["max_tokens"]):
    from vllm import LLM, SamplingParams

    llm = LLM(model=model, revision=revision, dtype="bfloat16", max_model_len=cot_tokens + 2048, seed=SEED)

    def generate(prompt_ids, sampling):
        params = SamplingParams(seed=SEED, **sampling)
        outputs = llm.generate([{"prompt_token_ids": ids} for ids in prompt_ids], params)
        return [(list(o.token_ids), o.finish_reason) for output in outputs for o in output.outputs]

    return llm.get_tokenizer(), generate


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def git_state(given_sha=None):
    if given_sha:
        return {"sha": given_sha, "dirty": None}

    def git(*args):
        return subprocess.run(["git", *args], cwd=HERE, check=True, capture_output=True, text=True).stdout.strip()

    try:
        return {"sha": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        raise SystemExit("no git history here: pass --git-sha")


def base_model():
    return {"model": MODEL, "revision": REVISION}


def trained_model(path):
    manifest = path / "run_manifest.json"
    if not manifest.exists():
        raise SystemExit(f"{path} has no finished training run")
    return {"model": path.name, "training_manifest_sha256": sha256(manifest.read_bytes())}


def build_config(questions, git, model=None, benchmark=GSM8K):
    return {
        "git": git,
        **(model or base_model()),
        "benchmark": benchmark.name,
        "seed": SEED,
        "modes": {mode: benchmark.sampling(mode) for mode in MODES},
        "prompt_sha256": {name: sha256((text or "").encode()) for name, text in PROMPTS.items()},
        "final_answer_instruction": benchmark.instruction,
        "questions_file_sha256": sha256(benchmark.file.read_bytes()),
        "question_count": len(questions),
        "question_ids_sha256": sha256(json.dumps([qid for qid, _, _ in questions]).encode()),
    }


def environment():
    versions = {}
    for package in ("vllm", "torch", "transformers", "peft", "math-verify"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    try:
        query = ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]
        gpus = subprocess.run(query, check=True, capture_output=True, text=True).stdout.strip().splitlines()
    except (OSError, subprocess.CalledProcessError):
        gpus = []
    return {"python": platform.python_version(), "gpus": gpus, **versions}


def write_atomic(path, text):
    partial = path.with_suffix(".tmp")
    partial.write_text(text)
    os.replace(partial, path)


def open_manifest(path, config):
    if not path.exists():
        return {"config": config, "conditions": {}}
    manifest = json.loads(path.read_text())
    if manifest["config"] != config:
        changed = sorted(k for k in config if manifest["config"].get(k) != config[k])
        raise SystemExit(f"{path} belongs to a different run, changed: {', '.join(changed)}")
    return manifest


def run(out_dir, config, questions, load_backend, prompts=tuple(PROMPTS), benchmark=GSM8K):
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "run_manifest.json"
    manifest = open_manifest(manifest_path, config)
    pending = [(mode, prompt) for mode, prompt in CONDITIONS if prompt in prompts and f"{mode}__{prompt}" not in manifest["conditions"]]
    if not pending:
        print("every condition is already measured")
        return
    tokenizer, generate = load_backend()
    think_end_id = tokenizer.convert_tokens_to_ids("</think>")
    for mode, prompt in pending:
        name = f"{mode}__{prompt}"
        prompt_ids = [
            tokenizer.apply_chat_template(
                messages(prompt, question, benchmark.instruction),
                add_generation_prompt=True,
                enable_thinking=mode == "cot",
                return_dict=False,
            )
            for _, question, _ in questions
        ]
        started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        start = time.monotonic()
        outputs = generate(prompt_ids, benchmark.sampling(mode))
        seconds = time.monotonic() - start
        asked = [(qid, gold, ids) for (qid, _, gold), ids in zip(questions, prompt_ids, strict=True) for _ in range(benchmark.samples)]
        rows = [
            score(qid, gold, ids, out, reason, mode, tokenizer, think_end_id, benchmark.grade)
            for (qid, gold, ids), (out, reason) in zip(asked, outputs, strict=True)
        ]
        text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        write_atomic(out_dir / f"{name}.jsonl", text)
        tokens = sum(len(out) for out, _ in outputs)
        manifest["conditions"][name] = {
            "started_at": started_at,
            "seconds": round(seconds, 1),
            "output_tokens": tokens,
            "replies_sha256": sha256(text.encode()),
            "environment": environment(),
        }
        write_atomic(manifest_path, json.dumps(manifest, indent=2) + "\n")
        print(f"{name}: {seconds:.0f} s, {tokens} tokens, {tokens / max(seconds, 1e-9):.0f} tok/s", flush=True)


def wilson(hits, n, z=1.96):
    p = hits / n
    center = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (center - half) / (1 + z * z / n), (center + half) / (1 + z * z / n)


def accuracy_per_question(rows):
    samples = {}
    for row in rows:
        samples.setdefault(row["id"], []).append(row["correct"])
    return [statistics.fmean(correct) for correct in samples.values()]


def paired_diff(rows, base, n_boot=2000):
    diffs = [a - b for a, b in zip(accuracy_per_question(rows), accuracy_per_question(base), strict=True)]
    rng = random.Random(SEED)
    means = sorted(statistics.fmean(rng.choices(diffs, k=len(diffs))) for _ in range(n_boot))
    return statistics.fmean(diffs), means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]


def articles_per_100_words(rows):
    words = [w for r in rows for w in re.findall(r"[a-z']+", r["answer"].lower())]
    return 100 * sum(w in ("a", "an", "the") for w in words) / max(len(words), 1)


def report(out_dir, trained=()):
    lines = []
    for mode in MODES:
        lines += [
            f"## {mode}",
            "",
            "| Prompt | Input | CoT | Answer | Total output | Output change | Accuracy (95% CI) | Accuracy vs original | Truncated | Articles per 100 words |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        base = None
        replies = [(prompt, out_dir / f"{mode}__{prompt}.jsonl") for prompt in PROMPTS]
        replies += [(f"trained: {path.name}", path / f"{mode}__original.jsonl") for path in trained]
        for prompt, path in replies:
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            base = base or rows
            if [r["id"] for r in rows] != [r["id"] for r in base]:
                raise SystemExit(f"{path} does not have the same questions as the original")
            mean = {k: statistics.fmean(r[k] for r in rows) for k in ("input_tokens", "cot_tokens", "answer_tokens")}
            total = mean["cot_tokens"] + mean["answer_tokens"]
            base_total = statistics.fmean(r["cot_tokens"] + r["answer_tokens"] for r in base)
            solved = accuracy_per_question(rows)
            accuracy = statistics.fmean(solved)
            low, high = wilson(sum(solved), len(solved))
            diff, d_low, d_high = paired_diff(rows, base)
            versus = "-" if rows is base else f"{100 * diff:+.1f} pts [{100 * d_low:+.1f}, {100 * d_high:+.1f}]"
            change = "-" if rows is base else f"{100 * (total / base_total - 1):+.0f}%"
            lines.append(
                f"| {prompt} | {mean['input_tokens']:.0f} | {mean['cot_tokens']:.0f} | {mean['answer_tokens']:.0f} "
                f"| {total:.0f} | {change} | {100 * accuracy:.1f}% [{100 * low:.1f}, {100 * high:.1f}] "
                f"| {versus} | {sum(r['truncated'] for r in rows)} | {articles_per_100_words(rows):.1f} |"
            )
        repeats = len(base) // len(accuracy_per_question(base))
        samples = f", {repeats} replies each" if repeats > 1 else ""
        lines += ["", f"Mean tokens per question, n = {len(accuracy_per_question(base))}{samples}.", ""]
    text = "\n".join(lines)
    (out_dir / ("comparison.md" if trained else "report.md")).write_text(text)
    return text


def main():
    parser = argparse.ArgumentParser(description="Output tokens and accuracy, per prompt and per trained model.")
    parser.add_argument("command", choices=["run", "report"])
    parser.add_argument("--benchmark", choices=BENCHMARKS, default=GSM8K.name)
    parser.add_argument("--limit", type=int, help="measure a fixed random sample of this size")
    parser.add_argument("--git-sha", help="commit of this code when it runs outside its git repository")
    parser.add_argument("--trained", type=Path, nargs="+", default=[], help="folders written by train.py")
    args = parser.parse_args()
    benchmark = BENCHMARKS[args.benchmark]
    questions = load_questions(args.limit, benchmark)
    base_dir = HERE / "runs" / benchmark.folder(MODEL.split("/")[1], len(questions))
    trained_dirs = [HERE / "runs" / benchmark.folder(path.name, len(questions)) for path in args.trained]
    if args.command == "run" and len(args.trained) > 1:
        parser.error("run measures one trained model at a time")
    if args.command == "run" and args.trained:
        path = args.trained[0].resolve()
        config = build_config(questions, git_state(args.git_sha), trained_model(path), benchmark)
        backend = lambda: vllm_backend(str(path / "model"), None, benchmark.cot_tokens)
        run(trained_dirs[0], config, questions, backend, ["original"], benchmark)
        return
    if args.command == "run":
        config = build_config(questions, git_state(args.git_sha), benchmark=benchmark)
        run(base_dir, config, questions, lambda: vllm_backend(MODEL, REVISION, benchmark.cot_tokens), benchmark=benchmark)
    print(report(base_dir, trained_dirs))


if __name__ == "__main__":
    main()
