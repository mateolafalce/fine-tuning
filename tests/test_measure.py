import json

import pytest
from transformers import AutoTokenizer

import measure


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained(measure.MODEL, revision=measure.REVISION)


@pytest.mark.parametrize(
    "answer, expected",
    [
        ("Total is \\boxed{18}", 18),
        ("\\boxed{3} no, \\boxed{1,200}", 1200),
        ("\\boxed{\\$2.50}", 2.5),
        ("\\boxed{-7}", -7),
        ("\\boxed{\\text{5 apples}}", 5),
        ("The answer is $18.", 18),
        ("Eggs left 9. Money = 9*2 = 18", 18),
        ("no idea", None),
        ("", None),
    ],
)
def test_predicted_number(answer, expected):
    assert measure.predicted_number(answer) == expected


def test_all_gold_answers_parse():
    questions = measure.load_questions()
    assert len(questions) == 1319
    assert all(gold is not None for _, _, gold in questions)
    assert questions[0][2] == 18


def test_split_cot():
    assert measure.split_cot([1, 2, 99, 3], "cot", 99) == ([1, 2, 99], [3])
    assert measure.split_cot([1, 2], "cot", 99) == ([1, 2], [])
    assert measure.split_cot([1, 2], "no_cot", 99) == ([], [1, 2])


def fake_backend(tokenizer, questions, prompts_seen):
    def generate(prompt_ids, sampling):
        first = tokenizer.decode(prompt_ids[0])
        prompts_seen.append(first)
        caveman = "smart caveman" in first
        cot = sampling["max_tokens"] == 8192
        outputs = []
        for n, (_, _, gold) in enumerate(questions):
            value = gold + 1 if caveman and n % 2 else gold
            words = "word " * (20 if caveman else 40)
            text = (f"<think>\n{words}\n</think>\n\n" if cot else "") + f"The {words}\\boxed{{{value:g}}}"
            outputs.append((tokenizer.encode(text), "stop"))
        return outputs

    return lambda: (tokenizer, generate)


def test_run_and_report_end_to_end(tokenizer, tmp_path):
    questions = measure.load_questions(limit=10)
    config = measure.build_config(questions, {"sha": "abc", "dirty": False})
    prompts_seen = []
    measure.run(tmp_path, config, questions, fake_backend(tokenizer, questions, prompts_seen))

    assert len(prompts_seen) == 6
    assert sum("smart caveman" in p for p in prompts_seen) == 2
    assert sum("Answer briefly." in p for p in prompts_seen) == 2
    assert [p.endswith("</think>\n\n") for p in prompts_seen] == [True] * 3 + [False] * 3

    rows = [json.loads(line) for line in (tmp_path / "cot__original.jsonl").read_text().splitlines()]
    assert all(row["correct"] and row["cot_tokens"] > 40 and "<think>" not in row["answer"] for row in rows)

    text = measure.report(tmp_path)
    assert text.count("100.0%") == 4 and text.count("| 50.0%") == 2
    assert "-50.0 pts" in text

    manifest = json.loads((tmp_path / "run_manifest.json").read_text())
    assert manifest["config"]["git"]["sha"] == "abc"
    assert len(manifest["conditions"]) == 6
    replies = (tmp_path / "cot__original.jsonl").read_bytes()
    assert manifest["conditions"]["cot__original"]["replies_sha256"] == measure.sha256(replies)


def test_interrupted_run_only_measures_what_is_missing(tokenizer, tmp_path):
    questions = measure.load_questions(limit=2)
    config = measure.build_config(questions, {"sha": "abc", "dirty": False})
    measure.run(tmp_path, config, questions, fake_backend(tokenizer, questions, []))
    path = tmp_path / "run_manifest.json"
    manifest = json.loads(path.read_text())
    del manifest["conditions"]["cot__caveman"]
    path.write_text(json.dumps(manifest))

    prompts_seen = []
    measure.run(tmp_path, config, questions, fake_backend(tokenizer, questions, prompts_seen))
    assert len(prompts_seen) == 1 and "smart caveman" in prompts_seen[0]
    measure.run(tmp_path, config, questions, lambda: pytest.fail("the model must not load again"))


def test_a_run_cannot_mix_two_configurations(tokenizer, tmp_path):
    questions = measure.load_questions(limit=2)
    config = measure.build_config(questions, {"sha": "abc", "dirty": False})
    measure.run(tmp_path, config, questions, fake_backend(tokenizer, questions, []))
    with pytest.raises(SystemExit, match="changed: seed"):
        measure.run(tmp_path, {**config, "seed": 1}, questions, lambda: pytest.fail("the model must not load"))


def test_a_trained_model_is_compared_with_the_base_prompts(tokenizer, tmp_path):
    questions = measure.load_questions(limit=4)
    git = {"sha": "abc", "dirty": False}
    base, trained = tmp_path / "base", tmp_path / "lora"
    measure.run(base, measure.build_config(questions, git), questions, fake_backend(tokenizer, questions, []))
    config = measure.build_config(questions, git, {"model": "lora", "training_manifest_sha256": "x"})
    prompts_seen = []
    measure.run(trained, config, questions, fake_backend(tokenizer, questions, prompts_seen), ["original"])
    assert len(prompts_seen) == 2 and not any("caveman" in prompt for prompt in prompts_seen)

    text = measure.report(base, [trained])
    assert text.count("| trained: lora |") == 2 and text.count("| caveman |") == 2
    assert (base / "comparison.md").exists() and not (base / "report.md").exists()


def test_an_unfinished_training_run_cannot_be_measured(tmp_path):
    with pytest.raises(SystemExit, match="no finished training run"):
        measure.trained_model(tmp_path)
