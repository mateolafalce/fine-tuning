# fine-tuning

How much of what a language model writes can be removed before it starts to get answers wrong, and which training method removes it best?

The test style is [caveman](https://github.com/JuliusBrussee/caveman): no articles, no filler, no pleasantries, technical terms intact. It has clear rules, so it is easy to check whether the model learned it.

**Status:** the baseline is measured and the training pairs are generated. Nothing has been trained yet.

## Baseline

`measure.py` runs [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) as published on the 1,319 questions of the GSM8K test set. It crosses three system prompts with two modes:

| System prompt | Without reasoning | With reasoning |
|---|---|---|
| None (`original`) | yes | yes |
| "Answer briefly." (`brief`) | yes | yes |
| The caveman rules (`caveman`) | yes | yes |

For each condition it reports input tokens, reasoning tokens, answer tokens, accuracy with a 95% Wilson interval, the paired accuracy difference against `original` with a bootstrap interval, truncated replies, and articles per 100 words. The last one shows whether the model followed the style.

GSM8K is only math. Savings on open explanations need a separate measurement.

### Results

One run on 2026-12-25, one RTX A5000, 1,319 questions. Brackets are 95% intervals.

| Mode | System prompt | Output tokens | Change | Accuracy | Accuracy vs `original` |
|---|---|---|---|---|---|
| With reasoning | `original` | 2,399 | | 88.6% | |
| With reasoning | `brief` | 1,192 | -50% | 89.5% | +0.8 pts [-0.6, +2.3] |
| With reasoning | `caveman` | 662 | -72% | 88.1% | -0.5 pts [-2.2, +1.1] |
| Without reasoning | `original` | 273 | | 82.0% | |
| Without reasoning | `brief` | 138 | -50% | 74.4% | -7.6 pts [-9.9, -5.3] |
| Without reasoning | `caveman` | 103 | -62% | 61.2% | -20.8 pts [-23.6, -18.1] |

- With reasoning, the caveman rules cut most of the output with no detectable loss. Without reasoning, the answer is where the model works the problem out, and cutting it costs accuracy.
- The reasoning itself stays in normal English. It gets shorter, but it keeps its articles. Only the final answer takes the style.
- The rules add about 480 input tokens to every request. Removing them is what training can gain over the prompt.
- Without reasoning, 219 caveman replies start with "Bug", copied from an example in the rules. 402 do not use the requested answer format. Counting every doubtful one as correct raises accuracy to 62.7% at most, so the loss is not a scoring error.

This is one model, one sample per question, and only math. The full table and the manifest are in [results/baseline](results/baseline).

## Training pairs

`make_pairs.py` asks the same model each question twice with reasoning on, once with the caveman rules and once without. The training prompt never contains the rules, so the model has to learn the behavior instead of reading it.

| Source | Questions available | Correctness check |
|---|---|---|
| Dolly 15k, without creative writing | 13,948 | none |
| CodeAlpaca 20k | 19,921 | none |
| GSM8K train | 7,473 | known answer |

200 more questions, 100 from Dolly and 100 from CodeAlpaca, are held out for evaluation. Duplicates and anything that matches a GSM8K test question are removed. The order is fixed, so the first 1,000 questions are part of the first 5,000.

A pair is dropped when either reply is unfinished, the caveman reply is not shorter, its GSM8K answer is wrong, it mentions the rules, it opens with "Bug" like an example in the rules, or its answer has more than 3 articles per 100 words.

- `sft-<size>.jsonl` has the prompt and the caveman reply.
- `dpo-<size>.jsonl` prefers the caveman reply over the original one. When the caveman answer to a GSM8K question is wrong and the original is right, it prefers the original, so that shorter does not always win.
- The rules make the model put plain text in code blocks. The block is removed when the original answer has none, except in CodeAlpaca questions.
- Completions have no end token. The trainer has to add it.

```bash
.venv/bin/python scripts/fetch_training_data.py
.venv/bin/python make_pairs.py split
.venv/bin/python make_pairs.py generate --size 1000
.venv/bin/python make_pairs.py build --size 1000
```

`generate` needs the GPU. It saves every 1,000 questions, and a larger `--size` continues from what is already there.

### Generated pairs

The first 5,000 questions left 2,722 pairs, plus 38 that prefer the original because the caveman answer was wrong. In the kept pairs, the caveman reply averages 521 tokens and the original 1,601.

| Source | Questions | Pairs kept |
|---|---|---|
| CodeAlpaca | 2,429 | 1,331 |
| Dolly | 1,635 | 581 |
| GSM8K train | 936 | 810 |

- The largest loss is 1,246 replies that mention the rules in the reasoning. Training on them would teach the model to cite instructions that nobody gave it.
- On the 936 GSM8K questions, the caveman replies are right 90.6% of the time and the original ones 91.7%.
- Nobody checks whether Dolly and CodeAlpaca answers are true. Some are wrong, so these pairs teach length and style, not facts.

The counts and the manifest are in [results/pairs](results/pairs). The pairs themselves are not in the repository.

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

## Plan

1. Measure the baseline. Done.
2. Generate pairs with the same model, with and without the caveman rules, from Dolly, CodeAlpaca, and GSM8K train questions.
3. Train with SFT, comparing LoRA with full fine-tuning, and with DPO.
4. Compare every trained model with the prompts above. If the prompt alone saves as much, training only saves the input tokens of the rules.

## Checks

```bash
python -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/python scripts/fetch_training_data.py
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
| `data/dolly_15k.jsonl`, not in the repository | [Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) | CC BY-SA 3.0 |
| `data/code_alpaca_20k.json`, not in the repository | [CodeAlpaca 20k](https://huggingface.co/datasets/sahil2801/CodeAlpaca-20k) | CC BY 4.0 |

`python scripts/fetch_training_data.py` downloads the four datasets at a fixed revision and checks their hashes. No dataset is committed.

The history was rewritten on 2026-12-26 to remove a dataset. Manifests from before that name the old commits, and [results/rewritten_commits.json](results/rewritten_commits.json) maps them to the current ones.
