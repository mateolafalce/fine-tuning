# AGENTS.md

Experiment on output compression: how short can Qwen3-1.7B write before accuracy drops, by prompt, SFT, and DPO. Read `README.md` for the summary and `docs/experiment.md` for the design. This machine has no GPU. GPU work runs on a rented Runpod Pod.

## Rules

- Do not create a Pod, a volume, or any billable resource until the user confirms the GPU, the hourly price, and the estimated total. Set an automatic stop. Delete the Pod after the results are copied and checked.
- Do not publish to GitHub or Hugging Face unless the user asks.
- Do not add comments or docstrings to code. `scripts/check_no_comments.py` enforces it.
- Write repository text in English.
- Use `.venv/bin/python` and `.venv/bin/pip`.
- Commit messages and pull request titles follow Conventional Commits, with a lowercase imperative subject and no final period. `scripts/check_conventional_commits.py` enforces it.
- GSM8K test, MATH-500, HumanEval, and the 200 held-out questions of `make_pairs.py` are only for evaluation. Never train on them.
- Do not report a number without its run manifest. Commit before a measurement, so the manifest names the code that produced it.

## Decisions

- HumanEval has only 164 tasks, so each one gets 4 replies. The intervals count tasks, not replies.
- MATH-500 and HumanEval allow 16,384 tokens with reasoning, because the original model writes more there and a low limit would favor the short models.
- HumanEval runs code that the model wrote. Run it only on a disposable Pod.
- Sampling follows the Qwen3 model card. Greedy decoding makes the reasoning mode repeat itself.
- Training uses reasoning mode. In the baseline, the caveman rules cost 21 points without reasoning and none that we could detect with it.
- LoRA and full fine-tuning go through the same loop in `train.py`. A change for one method must apply to both, except the learning rate.
- `--limit` takes a fixed random sample, not the first questions.
- Qwen3.5-2B was rejected: its card recommends a presence penalty, which changes the length being measured.

## Commands

```bash
.venv/bin/ruff check
.venv/bin/python -m pytest -q
.venv/bin/python scripts/check_no_comments.py
.venv/bin/python scripts/check_conventional_commits.py
.venv/bin/python scripts/fetch_training_data.py
```
