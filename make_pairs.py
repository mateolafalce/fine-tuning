import argparse
import json
import random
import re
import time
from collections import Counter
from datetime import datetime, timezone

import measure

DATA = measure.HERE / "data"
OUT = measure.HERE / "runs" / "pairs"
CHUNK = 1000
EVAL_PER_SOURCE = 100
MAX_QUESTION_CHARS = 6000
MAX_ARTICLES_PER_100_WORDS = 3
STYLES = ("caveman", "original")
EMPTY_INPUTS = {"", "<no input>", "noinput", "no input", "n/a", "none"}
FENCE_LINE = re.compile(r"^[ \t]*```[\w+-]*[ \t]*\n?", re.MULTILINE)
RULE_LEAK = re.compile(
    r"caveman|pleasantries|\bfiller\b|\bfluff\b|\bhedging\b|\b(core|grammar) rules?\b|\b(in|from|per|follow\w*) the rules\b"
    r"|\b(drop|cut|avoid|skip|remov|omit|no|without)\w* (the |any |all )?articles\b"
    r"|\bexamples?\b[^.\n]{0,40}\b(in|from) the (initial |original |system )?(instructions|prompt|rules)\b|\bthe (initial|system) (instructions|prompt)\b",
    re.IGNORECASE,
)
CODE = re.compile(r"```.*?(?:```|\Z)|`[^`\n]*`", re.DOTALL)


def normalize(text):
    return " ".join(text.lower().split())


def join(instruction, extra):
    extra = extra.strip()
    return instruction.strip() if extra.lower() in EMPTY_INPUTS else f"{instruction.strip()}\n\n{extra}"


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def candidates():
    for n, row in enumerate(read_jsonl(DATA / "dolly_15k.jsonl")):
        if row["category"] != "creative_writing":
            yield {"id": f"dolly-{n}", "source": "dolly", "question": join(row["instruction"], row["context"]), "gold": None}
    for n, row in enumerate(json.loads((DATA / "code_alpaca_20k.json").read_text())):
        yield {"id": f"code-{n}", "source": "code", "question": join(row["instruction"], row["input"]), "gold": None}
    for n, row in enumerate(read_jsonl(DATA / "gsm8k_train.jsonl")):
        gold = measure.to_number(row["answer"].split("####")[1])
        yield {"id": f"gsm8k-{n}", "source": "gsm8k", "question": row["question"].strip(), "gold": gold}


def split_questions():
    seen = {normalize(question) for _, question, _ in measure.load_questions()}
    kept = []
    for row in candidates():
        key = normalize(row["question"])
        if key and key not in seen and len(row["question"]) <= MAX_QUESTION_CHARS:
            seen.add(key)
            kept.append(row)
    random.Random(measure.SEED).shuffle(kept)
    evaluation, train, taken = [], [], Counter()
    for row in kept:
        if row["source"] != "gsm8k" and taken[row["source"]] < EVAL_PER_SOURCE:
            taken[row["source"]] += 1
            evaluation.append(row)
        else:
            train.append(row)
    return train, evaluation


def user_text(row):
    return row["question"] + (measure.FINAL_ANSWER if row["source"] == "gsm8k" else "")


def render(tokenizer, style, row):
    system = measure.PROMPTS[style]
    head = [{"role": "system", "content": system}] if system else []
    chat = head + [{"role": "user", "content": user_text(row)}]
    return tokenizer.apply_chat_template(chat, add_generation_prompt=True, enable_thinking=True, tokenize=False)


def build_config(train):
    return {
        "model": measure.MODEL,
        "revision": measure.REVISION,
        "seed": measure.SEED,
        "sampling": measure.MODES["cot"],
        "chunk": CHUNK,
        "prompt_sha256": {s: measure.sha256((measure.PROMPTS[s] or "").encode()) for s in STYLES},
        "final_answer_instruction": measure.FINAL_ANSWER,
        "train_questions_sha256": measure.sha256(json.dumps(train).encode()),
    }


def chunk_name(style, start):
    return f"{style}-{start:05d}"


def generate(out_dir, train, size, git, load_backend):
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "run_manifest.json"
    manifest = measure.open_manifest(manifest_path, build_config(train))
    wanted = [(start, style) for start in range(0, min(size, len(train)), CHUNK) for style in STYLES]
    pending = [(start, style) for start, style in wanted if chunk_name(style, start) not in manifest["conditions"]]
    if not pending:
        print("every chunk is already generated")
        return
    tokenizer, complete = load_backend()
    think_end_id = tokenizer.convert_tokens_to_ids("</think>")
    for start, style in pending:
        rows = train[start : start + CHUNK]
        prompt_ids = [tokenizer.encode(render(tokenizer, style, row), add_special_tokens=False) for row in rows]
        started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        clock = time.monotonic()
        outputs = complete(prompt_ids, measure.MODES["cot"])
        seconds = time.monotonic() - clock
        replies = []
        for row, ids, (out, reason) in zip(rows, prompt_ids, outputs, strict=True):
            cot, answer = measure.split_cot(out, "cot", think_end_id)
            replies.append(
                {
                    "id": row["id"],
                    "input_tokens": len(ids),
                    "cot_tokens": len(cot),
                    "answer_tokens": len(answer),
                    "truncated": reason == "length",
                    "completion": tokenizer.decode(out, skip_special_tokens=True),
                    "answer": tokenizer.decode(answer, skip_special_tokens=True).strip(),
                }
            )
        name = chunk_name(style, start)
        text = "".join(json.dumps(reply, ensure_ascii=False) + "\n" for reply in replies)
        measure.write_atomic(out_dir / f"{name}.jsonl", text)
        tokens = sum(len(out) for out, _ in outputs)
        manifest["conditions"][name] = {
            "git": git,
            "started_at": started_at,
            "seconds": round(seconds, 1),
            "output_tokens": tokens,
            "replies_sha256": measure.sha256(text.encode()),
            "environment": measure.environment(),
        }
        measure.write_atomic(manifest_path, json.dumps(manifest, indent=2) + "\n")
        print(f"{name}: {seconds:.0f} s, {tokens} tokens, {tokens / max(seconds, 1e-9):.0f} tok/s", flush=True)


def output_tokens(reply):
    return reply["cot_tokens"] + reply["answer_tokens"]


def is_correct(row, reply):
    predicted = measure.predicted_number(reply["answer"])
    return predicted is not None and abs(predicted - row["gold"]) < 1e-6


def without_borrowed_fences(row, caveman, original):
    if row["source"] == "code" or "```" in original["answer"]:
        return caveman
    cot, separator, answer = caveman["completion"].rpartition("</think>")
    return {
        **caveman,
        "completion": cot + separator + FENCE_LINE.sub("", answer).rstrip(),
        "answer": FENCE_LINE.sub("", caveman["answer"]).strip(),
    }


def mentions_rules(row, caveman):
    in_question = {match.group().lower() for match in RULE_LEAK.finditer(row["question"])}
    return any(match.group().lower() not in in_question for match in RULE_LEAK.finditer(caveman["completion"]))


def reject_reason(row, caveman, original):
    if caveman["truncated"] or not caveman["answer"]:
        return "caveman reply is unfinished"
    if original["truncated"] or not original["answer"]:
        return "original reply is unfinished"
    if row["gold"] is not None and not is_correct(row, caveman):
        return "caveman answer is wrong"
    if output_tokens(caveman) >= output_tokens(original):
        return "caveman reply is not shorter"
    if mentions_rules(row, caveman):
        return "mentions the rules"
    if caveman["answer"].startswith("Bug") and not re.search(r"\b(bug|error|fix|wrong|debug)", row["question"], re.IGNORECASE):
        return "copies an example from the rules"
    prose = CODE.sub(" ", caveman["answer"]) if row["source"] == "code" else caveman["answer"]
    if measure.articles_per_100_words([{"answer": prose}]) > MAX_ARTICLES_PER_100_WORDS:
        return "answer is not in caveman style"
    return None


def build(out_dir, train, size, tokenizer):
    sft, dpo, reasons, kept = [], [], Counter(), Counter()
    tokens = {style: [] for style in STYLES}
    rows = train[:size]
    replies = {
        style: [r for start in range(0, len(rows), CHUNK) for r in read_jsonl(out_dir / f"{chunk_name(style, start)}.jsonl")]
        for style in STYLES
    }
    for row, caveman, original in zip(rows, replies["caveman"], replies["original"], strict=True):
        if not row["id"] == caveman["id"] == original["id"]:
            raise SystemExit(f"replies are out of order at {row['id']}")
        caveman = without_borrowed_fences(row, caveman, original)
        reason = reject_reason(row, caveman, original)
        prompt = render(tokenizer, "original", row)
        if reason:
            reasons[reason] += 1
            if reason == "caveman answer is wrong" and is_correct(row, original):
                pair = {"chosen": original["completion"], "rejected": caveman["completion"]}
                dpo.append({"id": row["id"], "teaches": "correctness", "prompt": prompt, **pair})
            continue
        kept[row["source"]] += 1
        tokens["caveman"].append(output_tokens(caveman))
        tokens["original"].append(output_tokens(original))
        sft.append({"id": row["id"], "prompt": prompt, "completion": caveman["completion"]})
        pair = {"chosen": caveman["completion"], "rejected": original["completion"]}
        dpo.append({"id": row["id"], "teaches": "style", "prompt": prompt, **pair})
    files = {f"sft-{len(rows)}.jsonl": sft, f"dpo-{len(rows)}.jsonl": dpo}
    summary = {
        "questions": len(rows),
        "sft_rows": len(sft),
        "dpo_rows": dict(Counter(pair["teaches"] for pair in dpo)),
        "kept_by_source": dict(kept),
        "dropped": dict(reasons.most_common()),
        "mean_output_tokens": {style: round(sum(t) / max(len(t), 1)) for style, t in tokens.items()},
        "sha256": {},
    }
    for name, records in files.items():
        text = "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)
        measure.write_atomic(out_dir / name, text)
        summary["sha256"][name] = measure.sha256(text.encode())
    measure.write_atomic(out_dir / f"summary-{len(rows)}.json", json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Generate caveman and original replies, then build SFT and DPO data.")
    parser.add_argument("command", choices=["split", "generate", "build"])
    parser.add_argument("--size", type=int, default=5 * CHUNK, help=f"training questions, a multiple of {CHUNK}")
    parser.add_argument("--git-sha", help="commit of this code when it runs outside its git repository")
    args = parser.parse_args()
    if args.size < CHUNK or args.size % CHUNK:
        parser.error(f"--size must be a multiple of {CHUNK}")
    train, evaluation = split_questions()
    if args.command == "split":
        OUT.mkdir(parents=True, exist_ok=True)
        measure.write_atomic(OUT / "eval_open.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in evaluation))
        print(f"train: {len(train)} {dict(Counter(r['source'] for r in train))}")
        print(f"first {args.size}: {dict(Counter(r['source'] for r in train[: args.size]))}")
        print(f"evaluation: {len(evaluation)} {dict(Counter(r['source'] for r in evaluation))}")
    elif args.command == "generate":
        git = measure.git_state(args.git_sha)
        generate(OUT, train, args.size, git, lambda: measure.vllm_backend(measure.MODEL, measure.REVISION))
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(measure.MODEL, revision=measure.REVISION)
        print(json.dumps(build(OUT, train, args.size, tokenizer), indent=2))


if __name__ == "__main__":
    main()
