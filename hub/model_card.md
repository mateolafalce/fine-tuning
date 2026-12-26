---
library_name: peft
pipeline_tag: text-generation
base_model: Qwen/Qwen3-1.7B
base_model_relation: adapter
license: apache-2.0
license_link: https://huggingface.co/REPO_ID/blob/main/LICENSE
language:
- en
datasets:
- databricks/databricks-dolly-15k
- sahil2801/CodeAlpaca-20k
- openai/gsm8k
metrics:
- accuracy
tags:
- transformers
- peft
- lora
- sft
- qwen3
- reasoning
- chain-of-thought
- efficient-reasoning
- concise
- context-distillation
- caveman
- math
- conversational
model-index:
- name: Qwen3-1.7B Caveman
  results:
  - task:
      type: text-generation
      name: Math word problems
    dataset:
      name: GSM8K
      type: openai/gsm8k
      config: main
      split: test
    metrics:
    - type: accuracy
      name: "Accuracy (%), reasoning on"
      value: 87.9
    - type: output_tokens
      name: "Mean output tokens per question, reasoning on"
      value: 650
    - type: accuracy
      name: "Accuracy (%), reasoning off"
      value: 62.1
    - type: output_tokens
      name: "Mean output tokens per question, reasoning off"
      value: 105
---

# Qwen3-1.7B Caveman

LoRA adapter for [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) that writes 73% fewer tokens on math questions. Accuracy goes from 88.6% to 87.9%, and the 95% interval of that change is -2.4 to +0.9 points.

![Output tokens and accuracy on GSM8K test. With reasoning, this adapter writes 650 tokens instead of 2,399 and scores 87.9% instead of 88.6%. Without reasoning, it writes 105 instead of 273 and scores 62.1% instead of 82.0%.](results.png)

The reasoning gets shorter and stays in normal English. The final answer drops articles, filler, and pleasantries. The style comes from the [caveman](https://github.com/JuliusBrussee/caveman) rules, which the adapter learned, so they do not go in the prompt. The rules in the prompt already cut 72% of the output, so what the adapter saves over them is about 480 input tokens per request.

> [!WARNING]
> Use it with reasoning on. With reasoning off, it loses 20 points of accuracy.

## Chat with it

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mateolafalce/fine-tuning/blob/main/hub/notebook.ipynb)

The notebook runs on the free T4 GPU of Colab. Select **Runtime > Run all**. The chat opens at the end.

## Model details

| | |
|---|---|
| Developed by | [lafalce](https://huggingface.co/lafalce) |
| Model type | LoRA adapter for a causal language model |
| Base model | [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B), revision `70d244c` |
| Language | English |
| License | Apache 2.0 |
| Code | [mateolafalce/fine-tuning](https://github.com/mateolafalce/fine-tuning) |
| Size | 17.4M parameters, 70 MB, 1% of the base model |

## How to run it

```bash
pip install transformers==5.27.1 peft==0.22.0 accelerate==1.16.0
```

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = "Qwen/Qwen3-1.7B"
revision = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
tokenizer = AutoTokenizer.from_pretrained(base, revision=revision)
model = AutoModelForCausalLM.from_pretrained(base, revision=revision, dtype="bfloat16", device_map="auto")
model = PeftModel.from_pretrained(model, "REPO_ID", revision="v1.0")

question = "A train leaves at 3:40 pm and the trip takes 95 minutes. What time does it arrive?"
inputs = tokenizer.apply_chat_template(
    [{"role": "user", "content": question}],
    add_generation_prompt=True,
    enable_thinking=True,
    return_tensors="pt",
    return_dict=True,
).to(model.device)
output = model.generate(**inputs, max_new_tokens=4096, do_sample=True, temperature=0.6, top_p=0.95, top_k=20)
print(tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

These are the sampling settings of the evaluation. Do not use greedy decoding: the base model card warns that it can cause endless repetition with reasoning on.

The versions are pinned. The `v1.0` tag pins the weights, which have not changed since.

`notebook.ipynb` has the same code and a chat.

## Example

The second question of the GSM8K test set: *A robe takes 2 bolts of blue fiber and half that much white fiber. How many bolts in total does it take?* Both answers are correct.

| | Reasoning tokens | Answer tokens | Final answer |
|---|---|---|---|
| Base | 624 | 205 | Three sections with headings and formulas, ending in 3 |
| This adapter | 145 | 17 | `2 bolts blue, 1 bolt white. Total: 3 bolts.` |

## Intended use

- **Good fit:** math and step-by-step questions in English, with reasoning on, where output length matters for cost or latency.
- **Not measured:** general questions, code, long conversations, and other languages.
- **Poor fit:** reasoning off, or text that must read as polished prose.

## Evaluation

GSM8K test, all 1,319 questions, one sample per question. Every question ends with an instruction to put the final number in `\boxed{}`. Tokens are means per question. Brackets are 95% intervals.

The chart at the top shows these results.

<details>
<summary>Exact numbers</summary>

### Reasoning on

| Model | Input tokens | Output tokens | Change | Accuracy | Accuracy vs base |
|---|---|---|---|---|---|
| Base | 78 | 2,399 | | 88.6% | |
| Base with the prompt "Answer briefly." | 86 | 1,192 | -50% | 89.5% | +0.8 pts [-0.6, +2.3] |
| Base with the caveman prompt | 560 | 662 | -72% | 88.1% | -0.5 pts [-2.2, +1.1] |
| **This adapter** | 78 | 650 | -73% | 87.9% | -0.7 pts [-2.4, +0.9] |

### Reasoning off

| Model | Input tokens | Output tokens | Change | Accuracy | Accuracy vs base |
|---|---|---|---|---|---|
| Base | 82 | 273 | | 82.0% | |
| Base with the prompt "Answer briefly." | 90 | 138 | -50% | 74.4% | -7.6 pts [-9.9, -5.3] |
| Base with the caveman prompt | 564 | 103 | -62% | 61.2% | -20.8 pts [-23.6, -18.1] |
| **This adapter** | 82 | 105 | -62% | 62.1% | -19.9 pts [-22.5, -17.2] |

</details>

Sampling: temperature 0.6, top-p 0.95, and top-k 20 with reasoning on. Temperature 0.7, top-p 0.8, and top-k 20 with reasoning off. The evaluation ran the merged weights in vLLM 0.36.0.

## Training

**Data.** The base model answered 5,000 questions from Dolly, CodeAlpaca, and GSM8K train with the caveman rules in the prompt. After filtering, 2,722 replies remained. The adapter trained on each question without the rules, paired with the short reply. The answers that come with those datasets were not used. This is a form of context distillation: the model learns to do without the prompt what it did with it.

**Procedure.** Supervised fine-tuning (SFT) with LoRA on every linear layer except the output head.

| Setting | Value |
|---|---|
| Rank, alpha, dropout | 16, 32, 0 |
| Optimizer | AdamW, no weight decay |
| Learning rate | 2e-4, 5% linear warmup, then linear decay |
| Batch size | 16 |
| Gradient clipping | 1.0 |
| Rows | 2,585 for training, 137 for validation |
| Epochs | 3, and this is epoch 2, the one with the lowest validation loss |
| Validation loss | 0.452 before training, 0.148 at epoch 2 |
| Precision | bf16 autocast over fp32 weights |
| Hardware | 1x NVIDIA A40, 16.6 GB of peak memory, 27 minutes |
| Software | PyTorch 2.14.0, Transformers 5.27.1, PEFT 0.22.0 |

The code, the filters, and the comparison with full fine-tuning and DPO are in [mateolafalce/fine-tuning](https://github.com/mateolafalce/fine-tuning).

Full fine-tuning on the same data tied with this adapter in accuracy and length.

## Limitations

- One training run, one base model, and only math was measured. Quality on general and code questions is unknown.
- 810 of the training replies come from GSM8K train, which may favor the adapter on this test.
- The training replies come from a 1.7B model, and only the math ones were checked. Some of the others are wrong. The adapter learned to be brief, not to know more.
- It keeps the biases and factual errors of the base model. No safety evaluation was done.

## Files

| File | What it is |
|---|---|
| `adapter_model.safetensors`, `adapter_config.json` | The adapter |
| `notebook.ipynb` | Inference and chat notebook |
| `training_manifest.json` | Settings, loss per epoch, versions, and weight hashes |
| `measurement_manifest.json` | Sampling settings, versions, and hashes of the evaluation |
| `results.png` | The chart above |
| `LICENSE` | Apache 2.0 |

## License

Apache 2.0, like the base model. The questions keep the license of their source: Dolly is CC BY-SA 3.0, CodeAlpaca is listed as CC BY 4.0, and GSM8K is MIT. The caveman rules are MIT.

## References

- [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388)
- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- [A General Language Assistant as a Laboratory for Alignment](https://arxiv.org/abs/2112.00861), which introduces context distillation
- [Learning by Distilling Context](https://arxiv.org/abs/2209.15189)
- [Training Verifiers to Solve Math Word Problems](https://arxiv.org/abs/2110.14168), the GSM8K paper

## Citation

```bibtex
@misc{lafalce2026caveman,
  author = {Lafalce, Mateo},
  title  = {Qwen3-1.7B Caveman},
  year   = {2026},
  url    = {https://huggingface.co/REPO_ID}
}
```
