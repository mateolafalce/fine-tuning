import gzip
import json
import os
import re
import resource
import secrets
import subprocess
import sys
import tempfile

CODE_BLOCK = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)(?:```|\Z)", re.DOTALL | re.IGNORECASE)
CODE_SECONDS = 5
CODE_MEMORY = 4 * 1024**3


def math_questions(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return [(row["unique_id"], row["problem"], row["answer"]) for row in rows]


def last_boxed(text):
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    first = start + len("\\boxed{")
    depth = 1
    for end in range(first, len(text)):
        depth += {"{": 1, "}": -1}.get(text[end], 0)
        if depth == 0:
            return text[first:end]
    return None


def without_spaces(text):
    return re.sub(r"\s|\\[,;! ]", "", text)


def grade_math(answer, gold):
    from math_verify import parse, verify

    prediction = last_boxed(answer)
    if prediction is None:
        return None, bool(verify(parse(f"${gold}$"), parse(answer)))
    same = without_spaces(prediction) == without_spaces(gold)
    return prediction, same or bool(verify(parse(f"${gold}$"), parse(f"$\\boxed{{{prediction}}}$")))


def code_questions(path):
    with gzip.open(path, "rt") as handle:
        rows = [json.loads(line) for line in handle]
    return [(row["task_id"], row["prompt"], row) for row in rows]


def extract_code(answer, function):
    blocks = CODE_BLOCK.findall(answer)
    defining = [block for block in blocks if re.search(rf"^def {re.escape(function)}\b", block, re.MULTILINE)]
    return (defining or blocks or [answer])[-1]


def limit_resources():
    resource.setrlimit(resource.RLIMIT_AS, (CODE_MEMORY, CODE_MEMORY))
    resource.setrlimit(resource.RLIMIT_CPU, (CODE_SECONDS, CODE_SECONDS))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1024**2, 1024**2))


def passes(program):
    key = secrets.token_hex(16)
    with tempfile.TemporaryDirectory() as folder:
        try:
            done = subprocess.run(
                [sys.executable, "-I", "-c", f"{program}\nprint({key!r})\n"],
                cwd=folder,
                env={"PATH": os.defpath},
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=CODE_SECONDS,
                preexec_fn=limit_resources,
            )
        except subprocess.TimeoutExpired:
            return False
    return done.returncode == 0 and done.stdout.decode(errors="replace").rstrip().endswith(key)


def grade_code(answer, task):
    code = extract_code(answer, task["entry_point"])
    program = f"{task['prompt'].rstrip()}\n    pass\n\n{code}\n\n{task['test']}\n\ncheck({task['entry_point']})\n"
    return code, passes(program)
