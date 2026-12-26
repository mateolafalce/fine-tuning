import json

import pytest
from transformers import AutoTokenizer

import make_pairs
import measure

QUESTIONS = [
    {"id": "gsm8k-0", "source": "gsm8k", "question": "2 + 2?", "gold": 4.0},
    {"id": "gsm8k-1", "source": "gsm8k", "question": "3 + 3?", "gold": 6.0},
    {"id": "dolly-0", "source": "dolly", "question": "Why is the sky blue?", "gold": None},
    {"id": "code-0", "source": "code", "question": "Print hello in Python.", "gold": None},
    {"id": "dolly-1", "source": "dolly", "question": "Name a fruit.", "gold": None},
]
CAVEMAN = [
    "Sum. \\boxed{4}",
    "Sum. \\boxed{7}",
    "The air scatters the blue light in the sky.",
    "Use print:\n```python\n# the a an the\nprint('hello')\n```",
    "Bug in fruit. Apple.",
]


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained(measure.MODEL, revision=measure.REVISION)


def reply(answer, tokens=10, truncated=False, cot="hmm"):
    completion = f"<think>\n{cot}\n</think>\n\n{answer}"
    return {"completion": completion, "answer": answer, "cot_tokens": 0, "answer_tokens": tokens, "truncated": truncated}


@pytest.mark.parametrize(
    "row, caveman, original, reason",
    [
        (QUESTIONS[2], reply("Air scatter blue light."), reply("Long.", 90), None),
        (QUESTIONS[2], reply("Air", truncated=True), reply("Long.", 90), "caveman reply is unfinished"),
        (QUESTIONS[2], reply("Air scatter."), reply("", 90), "original reply is unfinished"),
        (QUESTIONS[2], reply("Air scatter.", 90), reply("Short.", 10), "caveman reply is not shorter"),
        (QUESTIONS[2], reply("```\nThe air scatters the light.\n```"), reply("Long.", 90), "answer is not in caveman style"),
        (QUESTIONS[2], reply("Air scatter.", cot="Answer this in Caveman Mode."), reply("Long.", 90), "mentions the rules"),
        (QUESTIONS[2], reply("Air scatter.", cot="I should drop articles."), reply("Long.", 90), "mentions the rules"),
        (QUESTIONS[2], reply("Air scatter.", cot="The example given in the instructions is code."), reply("Long.", 90), "mentions the rules"),
        (QUESTIONS[2], reply("Air scatter.", cot="The article says blue."), reply("Long.", 90), None),
        (QUESTIONS[0], reply("\\boxed{5}"), reply("\\boxed{4}", 90), "caveman answer is wrong"),
    ],
)
def test_reject_reason(row, caveman, original, reason):
    assert make_pairs.reject_reason(row, caveman, original) == reason


def test_bug_opening_is_kept_when_the_question_is_about_a_bug():
    row = {**QUESTIONS[3], "question": "Fix this function."}
    assert make_pairs.reject_reason(row, reply("Bug in loop. Use `<`."), reply("Long.", 90)) is None


def test_fences_are_removed_only_when_the_original_has_none():
    fenced = reply("```python\n2 + 2 = 4\n```\n\n\\boxed{4}")
    clean = make_pairs.without_borrowed_fences(QUESTIONS[0], fenced, reply("Long.", 90))
    assert clean["answer"] == "2 + 2 = 4\n\n\\boxed{4}"
    assert clean["completion"] == "<think>\nhmm\n</think>\n\n2 + 2 = 4\n\n\\boxed{4}"
    assert make_pairs.without_borrowed_fences(QUESTIONS[0], fenced, reply("```\n4\n```", 90)) == fenced
    assert make_pairs.without_borrowed_fences(QUESTIONS[3], fenced, reply("Long.", 90)) == fenced


def test_generate_and_build_end_to_end(tokenizer, tmp_path, monkeypatch):
    monkeypatch.setattr(make_pairs, "CHUNK", 3)
    calls = []

    def complete(prompt_ids, sampling):
        texts = [tokenizer.decode(ids) for ids in prompt_ids]
        caveman = "smart caveman" in texts[0]
        calls.append((caveman, len(texts)))
        outputs = []
        for text in texts:
            n = next(i for i, row in enumerate(QUESTIONS) if row["question"] in text)
            gold = QUESTIONS[n]["gold"]
            long = "The long reply says " + "word " * 60 + (f"\\boxed{{{gold:g}}}" if gold else "")
            outputs.append((tokenizer.encode("<think>\nhmm\n</think>\n\n" + (CAVEMAN[n] if caveman else long)), "stop"))
        return outputs

    git = {"sha": "abc", "dirty": False}
    make_pairs.generate(tmp_path, QUESTIONS, 3, git, lambda: (tokenizer, complete))
    assert calls == [(True, 3), (False, 3)]
    make_pairs.generate(tmp_path, QUESTIONS, 6, git, lambda: (tokenizer, complete))
    assert calls[2:] == [(True, 2), (False, 2)]
    make_pairs.generate(tmp_path, QUESTIONS, 6, git, lambda: pytest.fail("the model must not load again"))

    summary = make_pairs.build(tmp_path, QUESTIONS, 6, tokenizer)
    sft = make_pairs.read_jsonl(tmp_path / "sft-5.jsonl")
    dpo = make_pairs.read_jsonl(tmp_path / "dpo-5.jsonl")
    assert [row["id"] for row in sft] == ["gsm8k-0", "code-0"]
    assert summary["dropped"] == {
        "caveman answer is wrong": 1,
        "answer is not in caveman style": 1,
        "copies an example from the rules": 1,
    }
    assert [(row["id"], row["teaches"]) for row in dpo] == [
        ("gsm8k-0", "style"),
        ("gsm8k-1", "correctness"),
        ("code-0", "style"),
    ]
    assert "\\boxed{6}" in dpo[1]["chosen"] and "\\boxed{7}" in dpo[1]["rejected"]
    assert all("caveman" not in row["prompt"] for row in sft + dpo)
    assert all(row["completion"].startswith("<think>\n") for row in sft)


def test_training_prompt_matches_the_prompt_used_to_measure(tokenizer):
    row = QUESTIONS[0]
    measured = tokenizer.apply_chat_template(
        measure.messages("original", row["question"]), add_generation_prompt=True, enable_thinking=True, return_dict=False
    )
    assert tokenizer.encode(make_pairs.render(tokenizer, "original", row), add_special_tokens=False) == measured


@pytest.mark.skipif(not (make_pairs.DATA / "dolly_15k.jsonl").exists(), reason="training data is not downloaded")
def test_split_has_no_overlap():
    train, evaluation = make_pairs.split_questions()
    train_keys = {make_pairs.normalize(row["question"]) for row in train}
    eval_keys = {make_pairs.normalize(row["question"]) for row in evaluation}
    test_keys = {make_pairs.normalize(question) for _, question, _ in measure.load_questions()}
    assert len(train_keys) == len(train) and len(evaluation) == 200
    assert not train_keys & eval_keys and not train_keys & test_keys
    assert make_pairs.split_questions() == (train, evaluation)
