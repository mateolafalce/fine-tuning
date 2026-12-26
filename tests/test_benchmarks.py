import json

import pytest
from transformers import AutoTokenizer

import benchmarks
import measure


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained(measure.MODEL, revision=measure.REVISION)


@pytest.fixture(scope="module")
def tasks():
    return {task_id: task for task_id, _, task in measure.load_questions(benchmark=measure.HUMANEVAL)}


@pytest.mark.parametrize(
    "answer, gold, correct",
    [
        ("So \\boxed{\\frac{1}{2}}.", "\\frac{1}{2}", True),
        ("\\boxed{0.5}", "\\frac{1}{2}", True),
        ("\\boxed{\\dfrac{14}{3}}", "\\frac{14}{3}", True),
        ("\\boxed{(3, \\pi/2)}", "\\left( 3, \\frac{\\pi}{2} \\right)", True),
        ("\\boxed{\\text{Evelyn}}", "\\text{Evelyn}", True),
        ("\\boxed{2} no, \\boxed{3}", "3", True),
        ("\\boxed{3} no, \\boxed{2}", "3", False),
        ("\\boxed{\\frac{1}{3}}", "\\frac{1}{2}", False),
        ("\\boxed{(\\pi/2, 3)}", "\\left( 3, \\frac{\\pi}{2} \\right)", False),
        ("\\boxed{\\text{Carla}}", "\\text{Evelyn}", False),
        ("The answer is $\\frac{1}{2}$.", "\\frac{1}{2}", True),
        ("\\boxed{\\frac{1}{2", "\\frac{1}{2}", False),
        ("", "3", False),
    ],
)
def test_grade_math(answer, gold, correct):
    assert benchmarks.grade_math(answer, gold)[1] is correct


def test_every_math_reference_solution_is_correct():
    rows = [json.loads(line) for line in measure.MATH500.file.read_text().splitlines()]
    assert len(rows) == 500
    assert [row["unique_id"] for row in rows if not benchmarks.grade_math(row["solution"], row["answer"])[1]] == []


def test_every_reference_program_passes(tasks):
    assert len(tasks) == 164
    failed = [i for i, t in tasks.items() if not benchmarks.grade_code(f"```python\n{t['prompt']}{t['canonical_solution']}```", t)[1]]
    assert failed == []


@pytest.mark.parametrize(
    "code",
    ["", "def add(x, y):\n    return x - y", "exit()", "print('every test passed')\nexit()", "def add(x, y):\n    while True: pass", "def add(x, y:"],
)
def test_wrong_programs_fail(tasks, code, monkeypatch):
    monkeypatch.setattr(benchmarks, "CODE_SECONDS", 2)
    task = next(t for t in tasks.values() if t["entry_point"] == "add")
    assert benchmarks.grade_code(f"```python\n{code}\n```", task)[1] is False


def test_the_block_that_defines_the_function_is_used():
    answer = "```python\ndef f():\n    return 1\n```\nUsage:\n```python\nprint(f())\n```"
    assert benchmarks.extract_code(answer, "f") == "def f():\n    return 1\n"
    assert benchmarks.extract_code("def f():\n    return 1", "f") == "def f():\n    return 1"


def test_several_replies_count_as_one_question(tokenizer, tmp_path):
    benchmark = measure.HUMANEVAL
    questions = measure.load_questions(2, benchmark)
    seen = []

    def generate(prompt_ids, sampling):
        assert sampling["n"] == 4
        seen.append(tokenizer.decode(prompt_ids[0]))
        solutions = [f"```python\n{task['prompt']}{task['canonical_solution']}```" for _, _, task in questions]
        return [(tokenizer.encode(solution if n else "no"), "stop") for solution in solutions for n in range(4)]

    config = measure.build_config(questions, {"sha": "abc", "dirty": False}, benchmark=benchmark)
    assert config["benchmark"] == "humaneval" and config["modes"]["cot"]["max_tokens"] == 16384
    measure.run(tmp_path, config, questions, lambda: (tokenizer, generate), ["original"], benchmark)
    assert all("```python code block." in prompt for prompt in seen)
    rows = [json.loads(line) for line in (tmp_path / "no_cot__original.jsonl").read_text().splitlines()]
    assert len(rows) == 8
    assert measure.accuracy_per_question(rows) == [0.75, 0.75]
