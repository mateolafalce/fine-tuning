import math

import pytest
import torch
from peft import PeftModel
from test_train import tiny_model, tokenizer
from transformers import AutoModelForCausalLM

import grpo
import measure
import train

__all__ = ["tokenizer"]

GIT = {"sha": "abc", "dirty": False}


def completion(text, reward, correct, tokens):
    return {
        "token_ids": [],
        "output_tokens": tokens,
        "truncated": False,
        "finished": True,
        "answer": text,
        "prediction": 1.0 if correct else 0.0,
        "correct": correct,
        "reward": reward,
        "cot_tokens": tokens,
        "answer_tokens": 1,
        "text": text,
    }


def group(n, tokenizer):
    prompt = tokenizer.encode(
        f"<|im_start|>user\nWhat is {n} plus {n}?<|im_end|>\n<|im_start|>assistant\n",
        add_special_tokens=False,
    )
    short = tokenizer.encode(f"<think>\nAdd.\n</think>\n\n\\boxed{{{2 * n}}}", add_special_tokens=False)
    long = tokenizer.encode(
        f"<think>\n{'We add the numbers. ' * (2 + n % 5)}\n</think>\n\nThe sum is {2 * n}.",
        add_special_tokens=False,
    )
    short_reward = grpo.reward(f"\\boxed{{{2 * n}}}", float(2 * n), len(short), False, True)
    long_reward = grpo.reward(f"The sum is {2 * n}.", float(2 * n), len(long), False, True)
    return {
        "id": f"gsm8k-{n}",
        "split": "validation" if n % 4 == 0 else "train",
        "question": f"What is {n} plus {n}?",
        "gold": float(2 * n),
        "prompt_ids": prompt,
        "completions": [
            {**completion(f"\\boxed{{{2 * n}}}", short_reward, True, len(short)), "token_ids": short},
            {**completion(f"The sum is {2 * n}.", long_reward, False, len(long)), "token_ids": long},
        ],
    }


@pytest.fixture(scope="module")
def sft_run(tokenizer, tmp_path_factory):
    out_dir = tmp_path_factory.mktemp("sft")
    rows = [
        {
            "id": f"gsm8k-{n}",
            "prompt": f"<|im_start|>user\nWhat is {n} plus {n}?<|im_end|>\n<|im_start|>assistant\n",
            "completion": f"<think>\nAdd.\n</think>\n\n\\boxed{{{2 * n}}}",
        }
        for n in range(24)
    ]
    train.run(out_dir, "lora", rows, 1e-2, 1, GIT, tokenizer, tiny_model(), "cpu")
    return out_dir


def load(sft_run):
    return PeftModel.from_pretrained(tiny_model(), sft_run / "adapter", is_trainable=True)


def test_correct_short_answers_beat_wrong_or_long_ones():
    short = grpo.reward("\\boxed{4}", 4.0, 100, False, True)
    long = grpo.reward("\\boxed{4}", 4.0, 400, False, True)
    wrong = grpo.reward("\\boxed{5}", 4.0, 80, False, True)
    unboxed = grpo.reward("4", 4.0, 80, False, True)
    unfinished = grpo.reward("\\boxed{4}", 4.0, 100, True, False)
    assert unfinished == -1
    assert wrong == 0 and unboxed == 0
    assert 0 < long < short < 1


def test_advantages_center_on_the_group_and_ignore_equal_rewards():
    assert grpo.advantages([1.0, 1.0, 1.0]) == [0.0, 0.0, 0.0]
    values = grpo.advantages([0.0, 1.0, 0.5])
    assert values == pytest.approx([-0.5, 0.5, 0.0])
    assert sum(values) == pytest.approx(0)


def test_sample_is_fixed_and_holds_out_validation():
    rows = [{"id": f"gsm8k-{n}"} for n in range(40)]
    train_rows, validation = grpo.sample_questions(rows, 20)
    again = grpo.sample_questions(rows, 20)
    assert {row["id"] for row in train_rows + validation} <= {row["id"] for row in rows}
    assert len({row["id"] for row in train_rows + validation}) == 20
    assert [row["id"] for row in train_rows] == [row["id"] for row in again[0]]
    assert len(train_rows) == 19 and len(validation) == 1
    assert {row["id"] for row in train_rows}.isdisjoint({row["id"] for row in validation})


def test_token_log_probabilities_sum_to_the_sequence(tokenizer, sft_run, monkeypatch):
    monkeypatch.setattr(grpo, "HEAD_CHUNK", 5)
    model = load(sft_run).eval()
    row = group(3, tokenizer)
    examples = [grpo.encode_completion(row["prompt_ids"], c["token_ids"], tokenizer) for c in row["completions"]]
    token_log_probs = grpo.token_log_probabilities(model, examples, "cpu")
    import dpo

    sequence = dpo.log_probabilities(model, examples, "cpu")
    assert [values.sum().item() for values in token_log_probs] == pytest.approx(sequence.tolist(), rel=1e-4)


def test_clipped_loss_is_zero_when_the_policy_matches_the_old_one_and_rewards_are_equal():
    log_prob = torch.tensor([[-0.2, -0.3, 0.0], [-0.1, -0.4, -0.5]])
    mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])
    advantage = torch.tensor([0.0, 0.0])
    loss, kl = grpo.grpo_losses(log_prob, log_prob, log_prob, advantage, mask)
    assert kl == pytest.approx(0)
    assert loss == pytest.approx(0)


def test_positive_advantage_raises_the_loss_when_the_token_probability_falls():
    old = torch.tensor([[-0.2, -0.2]])
    worse = torch.tensor([[-1.2, -1.2]])
    mask = torch.ones_like(old)
    better_loss, _ = grpo.grpo_losses(old, old, old, torch.tensor([1.0]), mask)
    worse_loss, _ = grpo.grpo_losses(worse, old, old, torch.tensor([1.0]), mask)
    assert worse_loss > better_loss


def test_grpo_end_to_end(tokenizer, sft_run, tmp_path, monkeypatch):
    monkeypatch.setitem(grpo.SETTINGS, "group_size", 2)
    monkeypatch.setitem(grpo.SETTINGS, "batch_size", 2)
    monkeypatch.setitem(grpo.SETTINGS, "max_tokens", 128)
    model = load(sft_run)
    before = {name: p.detach().clone() for name, p in model.named_parameters() if not p.requires_grad}
    rollouts = [group(n, tokenizer) for n in range(12)]
    encoded = [example for row in rollouts for example in grpo.encode_group(row, tokenizer)]
    validation = [example for example in encoded if example["split"] == "validation"]
    manifest = grpo.run(tmp_path, rollouts, b"generate", b"sft", 1e-3, 2, GIT, tokenizer, model, "cpu")
    assert len(manifest["history"]) == grpo.EVALUATIONS + 1
    assert manifest["history"][0]["validation_kl"] == pytest.approx(0, abs=1e-4)
    assert manifest["history"][0]["validation_loss"] == pytest.approx(0, abs=0.05)
    assert manifest["config"]["train_questions"] == 9 and manifest["config"]["validation_questions"] == 3
    assert all(math.isfinite(step["validation_loss"]) for step in manifest["history"])

    trained = PeftModel.from_pretrained(tiny_model(), tmp_path / "adapter")
    assert all(torch.equal(before[n], p) for n, p in trained.named_parameters() if n in before and "lora" not in n)
    merged = AutoModelForCausalLM.from_pretrained(tmp_path / "model", dtype=torch.float32)
    example = grpo.encode_completion(rollouts[0]["prompt_ids"], rollouts[0]["completions"][0]["token_ids"], tokenizer)
    expected = -sum(values.sum().item() for values in grpo.token_log_probabilities(trained, [example], "cpu"))
    assert train.summed_loss(merged, [example], "cpu").item() == pytest.approx(expected, rel=2e-2)
    assert validation

    with pytest.raises(SystemExit, match="already has a finished run"):
        grpo.run(tmp_path, rollouts, b"generate", b"sft", 1e-3, 2, GIT, tokenizer, model, "cpu")


@pytest.mark.skipif(not (measure.HERE / "data/gsm8k_train.jsonl").exists(), reason="training data is not downloaded")
def test_default_size_fits_in_gsm8k_train():
    pool = grpo.gsm8k_pool()
    train_rows, validation = grpo.sample_questions(pool, grpo.SIZE)
    assert len(train_rows) + len(validation) == 1000
    assert all(row["source"] == "gsm8k" for row in train_rows + validation)
