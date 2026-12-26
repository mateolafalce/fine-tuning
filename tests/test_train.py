import json

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

import measure
import train

ROWS = [
    {
        "id": f"row-{n}",
        "prompt": f"<|im_start|>user\nWhat is {n} plus {n}?<|im_end|>\n<|im_start|>assistant\n",
        "completion": f"<think>\n{'Add. ' * (1 + n % 7)}\n</think>\n\nSum {2 * n}.",
    }
    for n in range(40)
]


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained(measure.MODEL, revision=measure.REVISION)


def tiny_model():
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=151936,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        tie_word_embeddings=True,
        eos_token_id=151645,
    )
    return Qwen3ForCausalLM(config).float()


def test_only_the_completion_and_its_end_are_scored(tokenizer):
    example = train.encode(tokenizer, ROWS[3])
    scored = [token for token, label in zip(example["input_ids"], example["labels"], strict=True) if label != train.IGNORE]
    assert tokenizer.decode(scored) == ROWS[3]["completion"] + "<|im_end|>"
    assert tokenizer.decode(example["input_ids"]) == ROWS[3]["prompt"] + ROWS[3]["completion"] + "<|im_end|>"


def test_micro_batches_keep_every_example_within_the_budget():
    examples = [{"id": n, "input_ids": [0] * length} for n, length in enumerate([5, 90, 7, 300, 30, 28])]
    groups = train.micro_batches(examples, 100)
    assert sorted(e["id"] for group in groups for e in group) == list(range(6))
    assert all(len(group) == 1 or len(group) * max(len(e["input_ids"]) for e in group) <= 100 for group in groups)


def test_loss_does_not_depend_on_padding(tokenizer):
    model = tiny_model().eval()
    examples = [train.encode(tokenizer, row) for row in ROWS[:7]]
    together = train.summed_loss(model, examples, "cpu").item()
    alone = sum(train.summed_loss(model, [example], "cpu").item() for example in examples)
    assert together == pytest.approx(alone, rel=1e-2)


def test_learning_rate_warms_up_and_decays():
    factors = [train.learning_rate_factor(step, 100) for step in range(100)]
    assert factors[0] == pytest.approx(0.2) and max(factors) == 1.0
    assert factors.index(1.0) == 4 and 0 < factors[-1] < 0.02


@pytest.mark.parametrize("method, learning_rate", [("lora", 3e-2), ("full", 3e-3)])
def test_training_end_to_end(tokenizer, tmp_path, method, learning_rate):
    git = {"sha": "abc", "dirty": False}
    model = tiny_model()
    embeddings = model.get_input_embeddings().weight.detach().clone()
    manifest = train.run(tmp_path, method, ROWS, learning_rate, 2, git, tokenizer, model, "cpu")

    losses = [epoch["validation_loss"] for epoch in manifest["history"]]
    assert min(losses[1:]) < losses[0] - 0.1
    assert losses[manifest["best_epoch"]] == min(losses[1:])
    assert manifest["config"]["train_rows"] == 38 and manifest["config"]["validation_rows"] == 2

    saved = AutoModelForCausalLM.from_pretrained(tmp_path / "model", dtype=torch.float32)
    _, validation = train.split([train.encode(tokenizer, row) for row in ROWS])
    assert train.mean_loss(saved, validation, "cpu") == pytest.approx(losses[manifest["best_epoch"]], rel=2e-2)
    changed = not torch.allclose(saved.get_input_embeddings().weight, embeddings, atol=1e-3)
    assert changed == (method == "full")
    assert (tmp_path / "adapter").exists() == (method == "lora")
    assert AutoTokenizer.from_pretrained(tmp_path / "model").chat_template == tokenizer.chat_template

    config = measure.build_config(measure.load_questions(limit=2), git, measure.trained_model(tmp_path))
    assert config["training_manifest_sha256"] == measure.sha256((tmp_path / "run_manifest.json").read_bytes())
    with pytest.raises(SystemExit, match="already has a finished run"):
        train.run(tmp_path, method, ROWS, learning_rate, 2, git, tokenizer, model, "cpu")


def test_the_best_epoch_is_the_one_saved(tokenizer, monkeypatch):
    losses = iter([5.0, 1.0, 2.0, 3.0])
    monkeypatch.setattr(train, "mean_loss", lambda *_: next(losses))
    states = []
    original = train.snapshot
    monkeypatch.setattr(train, "snapshot", lambda model: states.append(original(model)) or states[-1])
    model = train.prepare(tiny_model(), "full")
    examples = [train.encode(tokenizer, row) for row in ROWS[:4]]
    history, best = train.fit(model, examples, examples, 1e-2, 3, "cpu", lambda record: None)
    assert best == 1 and len(history) == 4 and len(states) == 1
    assert all(torch.equal(parameter.cpu(), states[0][name]) for name, parameter in train.trainable(model).items())
