# fine-tuning

How much of what a language model writes can be removed before it starts to get answers wrong, and which training method removes it best?

The test style is [caveman](https://github.com/JuliusBrussee/caveman): no articles, no filler, no pleasantries, technical terms intact. It has clear rules, so it is easy to check whether the model learned it.

**Answer:** with reasoning on, Qwen3-1.7B writes 73% fewer tokens on math after SFT with LoRA, and its accuracy goes from 88.6% to 87.9%. The 95% interval of that change is -2.4 to +0.9 points. The caveman rules in the prompt already cut 72%, so training mostly saves the 480 input tokens of the rules. DPO after SFT reaches 81%, but loses 2.7 points.

**Model:** the SFT LoRA is on Hugging Face as [lafalce/qwen3-1.7b-caveman](https://huggingface.co/lafalce/qwen3-1.7b-caveman). The files that go with it are in [hub](hub).

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mateolafalce/fine-tuning/blob/main/hub/notebook.ipynb) Chat with it on the free T4 GPU of Colab. Select **Runtime > Run all**. The chat opens at the end.

## Results

GSM8K test, 1,319 questions, one sample per question. Brackets are 95% intervals.

![Output tokens and accuracy of the original model, the caveman prompt, SFT with LoRA, and SFT with full fine-tuning, with and without reasoning](results/figures/sft.svg)

With reasoning:

| Model | Input tokens | Output tokens | Change | Accuracy | Accuracy vs original |
|---|---|---|---|---|---|
| Original | 78 | 2,399 | | 88.6% | |
| Prompt: "Answer briefly." | 86 | 1,192 | -50% | 89.5% | +0.8 pts [-0.6, +2.3] |
| Prompt: caveman rules | 560 | 662 | -72% | 88.1% | -0.5 pts [-2.2, +1.1] |
| SFT, LoRA | 78 | 650 | -73% | 87.9% | -0.7 pts [-2.4, +0.9] |
| SFT, full | 78 | 681 | -72% | 87.7% | -0.9 pts [-2.5, +0.8] |
| DPO, 1e-5 | 78 | 607 | -75% | 87.4% | -1.2 pts [-2.9, +0.5] |
| DPO, 5e-5 | 78 | 456 | -81% | 86.0% | -2.7 pts [-4.4, -0.9] |

- Without reasoning, every trained model loses 16 to 27 points. Use them with reasoning on.
- LoRA ties with full fine-tuning in these runs, with 1% of the weights and less than half the memory.

**Limits:** one base model, one training run per setting, and only math. 810 of the 2,722 training pairs come from GSM8K train, which may favor the trained models on this test. Quality on general and code questions has not been measured.

## Method

1. The model answers 5,000 questions from Dolly, CodeAlpaca, and GSM8K train with the caveman rules in the prompt.
2. Filters drop unfinished, wrong, and off-style replies. 2,722 pairs remain.
3. The same model trains on those replies without the rules in the prompt, so it learns the behavior instead of reading it.
4. DPO continues from the LoRA and prefers the short reply over the original one.

Steps 1 to 3 are a form of context distillation, described in [Askell et al., 2021](https://arxiv.org/abs/2112.00861) and [Snell et al., 2022](https://arxiv.org/abs/2209.15189). Here the student trains with SFT on sampled replies. DPO is from [Rafailov et al., 2023](https://arxiv.org/abs/2305.18290).

[docs/experiment.md](docs/experiment.md) has every stage in detail: the commands, the filters, the settings, the tables, and the charts.

## Run it

On a machine with an NVIDIA GPU with 24 GB:

```bash
python -m venv .venv
.venv/bin/pip install -r requirements-pod.txt
.venv/bin/python scripts/fetch_training_data.py
.venv/bin/python measure.py run --limit 20
.venv/bin/python measure.py run
```

If the code runs outside its git repository, add `--git-sha` with the commit it came from.

Results go to `runs/<model>-n<questions>/`:

- `report.md` has the tables.
- `<mode>__<prompt>.jsonl` has every reply and its score.
- `run_manifest.json` has the commit, the model revision, the sampling settings, the hashes of the prompts and questions, and the versions, GPU, and time of each condition.

An interrupted run continues with the missing conditions. A run with a different configuration in the same folder is refused.

## Checks

```bash
python -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/python scripts/fetch_training_data.py
.venv/bin/ruff check
.venv/bin/python -m pytest -q
.venv/bin/python scripts/check_no_comments.py
.venv/bin/python scripts/check_conventional_commits.py
```

## Data and licenses

The code is MIT. The data keeps its own license:

| File | Source | License |
|---|---|---|
| `data/gsm8k_test.jsonl`, not in the repository | [GSM8K](https://github.com/openai/grade-school-math) | [MIT](data/licenses/gsm8k.txt) |
| `data/caveman_rules.md` | [caveman](https://github.com/JuliusBrussee/caveman), `SKILL.md` without its frontmatter | [MIT](data/licenses/caveman.txt) |
| `data/gsm8k_train.jsonl`, not in the repository | [GSM8K](https://github.com/openai/grade-school-math) | [MIT](data/licenses/gsm8k.txt) |
| `data/math_500.jsonl`, not in the repository | [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500), from [PRM800K](https://github.com/openai/prm800k) | not stated on its page |
| `data/humaneval.jsonl.gz`, not in the repository | [HumanEval](https://github.com/openai/human-eval) | MIT |
| `data/dolly_15k.jsonl`, not in the repository | [Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) | CC BY-SA 3.0 |
| `data/code_alpaca_20k.json`, not in the repository | [CodeAlpaca 20k](https://huggingface.co/datasets/sahil2801/CodeAlpaca-20k) | CC BY 4.0 |

`python scripts/fetch_training_data.py` downloads the datasets at a fixed revision and checks their hashes. No dataset is committed.

The history was rewritten on 2026-12-26 to remove a dataset. Manifests from before that name the old commits, and [results/rewritten_commits.json](results/rewritten_commits.json) maps them to the current ones.

## Citation

GitHub shows the citation under **Cite this repository**. It comes from [CITATION.cff](CITATION.cff).
