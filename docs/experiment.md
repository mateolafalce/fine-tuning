# The experiment

How each stage was run, what it produced, and what limits it. The summary is in the [README](../README.md).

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

![Output tokens and accuracy of the original model with no prompt, with Answer briefly, and with the caveman rules, with and without reasoning](../results/figures/baseline.svg)

<details>
<summary>Exact numbers</summary>

| Mode | System prompt | Output tokens | Change | Accuracy | Accuracy vs `original` |
|---|---|---|---|---|---|
| With reasoning | `original` | 2,399 | | 88.6% | |
| With reasoning | `brief` | 1,192 | -50% | 89.5% | +0.8 pts [-0.6, +2.3] |
| With reasoning | `caveman` | 662 | -72% | 88.1% | -0.5 pts [-2.2, +1.1] |
| Without reasoning | `original` | 273 | | 82.0% | |
| Without reasoning | `brief` | 138 | -50% | 74.4% | -7.6 pts [-9.9, -5.3] |
| Without reasoning | `caveman` | 103 | -62% | 61.2% | -20.8 pts [-23.6, -18.1] |

</details>

- With reasoning, the caveman rules cut most of the output with no detectable loss. Without reasoning, the answer is where the model works the problem out, and cutting it costs accuracy.
- The reasoning itself stays in normal English. It gets shorter, but it keeps its articles. Only the final answer takes the style.
- The rules add about 480 input tokens to every request. Removing them is what training can gain over the prompt.
- Without reasoning, 219 caveman replies start with "Bug", copied from an example in the rules. 402 do not use the requested answer format. Counting every doubtful one as correct raises accuracy to 62.7% at most, so the loss is not a scoring error.

This is one model, one sample per question, and only math. The full table and the manifest are in [results/baseline](../results/baseline).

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

The counts and the manifest are in [results/pairs](../results/pairs). The pairs themselves are not in the repository.

## Fine-tuning

`train.py` trains the model on the prompt without rules and the caveman reply. LoRA and full fine-tuning share the same loop, data, order, batch size, and precision. They differ in which weights they change and in the learning rate.

| | LoRA | Full |
|---|---|---|
| Weights that change | 17.4 million new ones (1%) | all 1,720.6 million |
| Peak GPU memory | 16.6 GB | 37.0 GB |

- Only the reply and its end token count in the loss, not the question.
- One row in 20 is held out for validation: 2,585 rows train and 137 validate.
- It trains for 3 epochs and keeps the one with the lowest validation loss.

Full fine-tuning needs a GPU with 48 GB. Check memory and speed with the longest rows first:

```bash
.venv/bin/python train.py full --longest 64 --epochs 1
.venv/bin/python train.py lora
.venv/bin/python train.py full
.venv/bin/python measure.py run --trained runs/sft/lora-lr0.0002
.venv/bin/python measure.py run --trained runs/sft/full-lr1e-05
.venv/bin/python measure.py report --trained runs/sft/lora-lr0.0002 runs/sft/full-lr1e-05
```

Each run saves `model/`, `steps.jsonl`, and `run_manifest.json`. LoRA also saves `adapter/`. The last command needs the baseline replies in `runs/` and writes `comparison.md` next to them.

### SFT results

Two learning rates per method, on one A40 on 2026-12-26, about 28 minutes per run:

![Validation loss per epoch for LoRA at 2e-4 and 6e-4 and full fine-tuning at 1e-5 and 3e-5](../results/figures/sft_loss.svg)

<details>
<summary>Exact numbers</summary>

| Run | Lowest validation loss | Best epoch |
|---|---|---|
| Before training | 0.452 | |
| LoRA, 2e-4 | 0.148 | 2 |
| LoRA, 6e-4 | 0.166 | 1 |
| Full, 1e-5 | 0.186 | 2 |
| Full, 3e-5 | 0.281 | 1 |

</details>

The best run of each method answered the 1,319 GSM8K test questions without any system prompt:

![Output tokens and accuracy of the original model, the caveman prompt, SFT with LoRA, and SFT with full fine-tuning, with and without reasoning](../results/figures/sft.svg)

<details>
<summary>Exact numbers</summary>

| Mode | Model | Input tokens | Output tokens | Change | Accuracy | Accuracy vs `original` |
|---|---|---|---|---|---|---|
| With reasoning | `original` | 78 | 2,399 | | 88.6% | |
| With reasoning | `caveman` prompt | 560 | 662 | -72% | 88.1% | -0.5 pts [-2.2, +1.1] |
| With reasoning | LoRA | 78 | 650 | -73% | 87.9% | -0.7 pts [-2.4, +0.9] |
| With reasoning | Full | 78 | 681 | -72% | 87.7% | -0.9 pts [-2.5, +0.8] |
| Without reasoning | `original` | 82 | 273 | | 82.0% | |
| Without reasoning | `caveman` prompt | 564 | 103 | -62% | 61.2% | -20.8 pts [-23.6, -18.1] |
| Without reasoning | LoRA | 82 | 105 | -62% | 62.1% | -19.9 pts [-22.5, -17.2] |
| Without reasoning | Full | 82 | 134 | -51% | 66.1% | -15.8 pts [-18.5, -13.4] |

</details>

- Training matches the prompt and does not beat it. The gain is the 480 input tokens of the rules, which are no longer needed.
- With reasoning, LoRA and full fine-tuning are tied. LoRA does it with 1% of the weights and less than half the memory.
- The training pairs only had replies with reasoning, but the short style also reached the mode without it and costs 16 to 20 points there. Use these models with reasoning on.

This is one training run per setting and only math. 810 of the 2,722 pairs come from GSM8K train, which may favor the trained models on this test. Quality on general and code questions has not been measured. The full table and the manifests are in [results/sft](../results/sft). The weights are not in the repository. The LoRA is [on Hugging Face](https://huggingface.co/lafalce/qwen3-1.7b-caveman).

## DPO

`dpo.py` continues the LoRA from SFT. Each pair has the caveman reply as the chosen one and the original reply as the rejected one, except 38 pairs where the caveman answer was wrong and the original is chosen.

The loss does not ask for short replies. It asks the model to raise the chosen reply over the rejected one, compared with the model before DPO. `beta` is 0.1 and limits how far it moves.

- It makes one pass over 2,623 pairs. Validation uses the same 137 questions that SFT held out.
- A lower validation loss means a stronger preference, not better answers. So no run is picked by it: every learning rate is measured on the test questions and reported.

```bash
.venv/bin/python dpo.py --longest 32
.venv/bin/python dpo.py --learning-rate 1e-5
.venv/bin/python dpo.py --learning-rate 5e-5
.venv/bin/python measure.py run --trained runs/dpo/dpo-lr1e-05
.venv/bin/python measure.py run --trained runs/dpo/dpo-lr5e-05
```

It needs `runs/sft/lora-lr0.0002`. It peaked at 11.6 GB of GPU memory, so a 24 GB card is enough.

### DPO results

One A40 on 2026-12-26, about 50 minutes per run. GSM8K test, 1,319 questions, no system prompt:

![Output tokens and accuracy of the original model, SFT with LoRA, and DPO at 1e-5 and 5e-5, with and without reasoning](../results/figures/dpo.svg)

<details>
<summary>Exact numbers</summary>

| Mode | Model | Output tokens | Change | Accuracy | Accuracy vs `original` | Accuracy vs SFT |
|---|---|---|---|---|---|---|
| With reasoning | SFT, LoRA | 650 | -73% | 87.9% | -0.7 pts [-2.4, +0.9] | |
| With reasoning | DPO, 1e-5 | 607 | -75% | 87.4% | -1.2 pts [-2.9, +0.5] | -0.5 pts [-2.0, +0.8] |
| With reasoning | DPO, 5e-5 | 456 | -81% | 86.0% | -2.7 pts [-4.4, -0.9] | -2.0 pts [-3.6, -0.4] |
| Without reasoning | SFT, LoRA | 105 | -62% | 62.1% | -19.9 pts [-22.5, -17.2] | |
| Without reasoning | DPO, 1e-5 | 78 | -71% | 56.6% | -25.4 pts [-28.1, -22.7] | -5.5 pts [-7.7, -3.3] |
| Without reasoning | DPO, 5e-5 | 76 | -72% | 54.8% | -27.1 pts [-29.9, -24.4] | -7.3 pts [-9.6, -4.7] |

</details>

- DPO compresses past the prompt and SFT. At 5e-5 it writes 30% fewer tokens than SFT, and with reasoning this is the first loss of accuracy that we can detect.
- At 1e-5 the gain is small, 42 tokens per question, and the accuracy change is within the noise.
- The DPO models leave out `\boxed{}` more often. Counting every doubtful reply as correct, 5e-5 still loses 1.8 points [-3.3, -0.2] to SFT, so the loss is not a scoring error.
- Nearly every pair rewards the short reply. Only 38 reward the correct one, too few to protect accuracy.

The limits of the SFT results apply here too. The manifests are in [results/dpo](../results/dpo).

## Other benchmarks

`measure.py` also runs [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) and [HumanEval](https://github.com/openai/human-eval), to find out whether the short style holds outside GSM8K. None of their questions is in the training rows. They have not been measured yet.

| Benchmark | Questions | Replies per question | How a reply is graded |
|---|---|---|---|
| MATH-500 | 500 | 1 | `math-verify` compares the expression in `\boxed{}` with the reference |
| HumanEval | 164 | 4 | the program must pass the tests of the task in 5 seconds |

HumanEval runs code that the model wrote, without a real sandbox. Use a disposable machine.

```bash
.venv/bin/python scripts/merge_adapter.py runs/sft/lora-lr0.0002
.venv/bin/python measure.py run --benchmark math500
.venv/bin/python measure.py run --benchmark math500 --trained runs/sft/lora-lr0.0002
.venv/bin/python measure.py report --benchmark math500 --trained runs/sft/lora-lr0.0002
```

## Figures

Every chart comes from the tables and manifests in `results/`. After a new measurement, draw them again:

```bash
.venv/bin/python scripts/plot_results.py
```
