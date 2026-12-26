import math

import pytest
import torch
from peft import PeftModel
from test_train import tiny_model, tokenizer
from torch.nn.functional import cross_entropy
from transformers import AutoModelForCausalLM

import dpo
import train

__all__ = ["tokenizer"]

GIT = {"sha": "abc", "dirty": False}


def row(n):
    return {
        "id": f"row-{n}",
        "teaches": "style",
        "prompt": f"<|im_start|>user\nWhat is {n} plus {n}?<|im_end|>\n<|im_start|>assistant\n",
        "chosen": f"<think>\nAdd.\n</think>\n\nSum {2 * n}.",
        "rejected": f"<think>\n{'We add the numbers. ' * (2 + n % 5)}\n</think>\n\nThe sum is {2 * n}.",
    }


ROWS = [row(n) for n in range(24)]
SFT_ROWS = [{"id": r["id"], "prompt": r["prompt"], "completion": r["chosen"]} for r in ROWS]


@pytest.fixture(scope="module")
def sft_run(tokenizer, tmp_path_factory):
    out_dir = tmp_path_factory.mktemp("sft")
    train.run(out_dir, "lora", SFT_ROWS, 1e-2, 1, GIT, tokenizer, tiny_model(), "cpu")
    return out_dir


def load(sft_run):
    return PeftModel.from_pretrained(tiny_model(), sft_run / "adapter", is_trainable=True)


def test_log_probabilities_match_the_full_logits(tokenizer, sft_run, monkeypatch):
    monkeypatch.setattr(dpo, "HEAD_CHUNK", 5)
    model = load(sft_run).eval()
    examples = [dpo.encode(tokenizer, r)[side] for r in ROWS[:4] for side in dpo.SIDES]
    expected = []
    for example in examples:
        logits = model(input_ids=torch.tensor([example["input_ids"]])).logits[0, :-1]
        labels = torch.tensor(example["labels"][1:])
        expected.append(-cross_entropy(logits, labels, ignore_index=train.IGNORE, reduction="sum").item())
    assert dpo.log_probabilities(model, examples, "cpu").tolist() == pytest.approx(expected, rel=1e-4)


def test_loss_falls_when_the_chosen_reply_gains_more_than_the_rejected_one():
    reference = torch.tensor([[-10.0, -20.0]] * 3)
    loss, margin, chosen, rejected = dpo.pair_losses(
        torch.tensor([-10.0, -5.0, -15.0]), torch.tensor([-20.0, -25.0, -20.0]), reference
    )
    assert margin.tolist() == [0, 10, -5]
    assert chosen.tolist() == [0, 5, -5] and rejected.tolist() == [0, -5, 0]
    assert loss.tolist() == pytest.approx([math.log(1 + math.exp(-0.1 * m)) for m in (0, 10, -5)])


def test_validation_uses_the_questions_that_sft_held_out():
    extra = {**ROWS[0], "id": "only-in-dpo", "teaches": "correctness"}
    pairs, validation = dpo.split([*ROWS, extra], SFT_ROWS)
    assert [p["id"] for p in validation] == [r["id"] for r in train.split(SFT_ROWS)[1]]
    assert extra in pairs and len(pairs) + len(validation) == len(ROWS) + 1


def test_dpo_end_to_end(tokenizer, sft_run, tmp_path, monkeypatch):
    monkeypatch.setitem(dpo.SETTINGS, "batch_size", 4)
    model = load(sft_run)
    before = {name: p.detach().clone() for name, p in model.named_parameters() if not p.requires_grad}
    pairs, validation = dpo.split([dpo.encode(tokenizer, r) for r in ROWS], SFT_ROWS)
    reference = dpo.reference_log_probabilities(model, pairs + validation, "cpu")
    start = dpo.evaluate(model, validation, reference, "cpu")
    assert start["validation_loss"] == pytest.approx(math.log(2), abs=1e-4)

    manifest = dpo.run(tmp_path, ROWS, SFT_ROWS, b"sft", 1e-3, 2, GIT, tokenizer, model, "cpu")
    assert len(manifest["history"]) == dpo.EVALUATIONS
    end = manifest["history"][-1]
    assert end["validation_loss"] < start["validation_loss"] - 0.1 and end["preferred_more"] == 1
    assert end["rejected_log_probability_change"] < 0
    assert manifest["config"]["train_pairs"] == 22 and manifest["config"]["validation_pairs"] == 2

    trained = PeftModel.from_pretrained(tiny_model(), tmp_path / "adapter")
    assert all(torch.equal(before[n], p) for n, p in trained.named_parameters() if n in before and "lora" not in n)
    again = dpo.evaluate(trained, validation, reference, "cpu")
    assert again["validation_loss"] == pytest.approx(end["validation_loss"], rel=1e-3)
    merged = AutoModelForCausalLM.from_pretrained(tmp_path / "model", dtype=torch.float32)
    example = validation[0]["chosen"]
    expected = -dpo.log_probabilities(trained, [example], "cpu").item()
    assert train.summed_loss(merged, [example], "cpu").item() == pytest.approx(expected, rel=2e-2)

    with pytest.raises(SystemExit, match="already has a finished run"):
        dpo.run(tmp_path, ROWS, SFT_ROWS, b"sft", 1e-3, 2, GIT, tokenizer, model, "cpu")
