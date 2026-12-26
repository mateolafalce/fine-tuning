---
library_name: peft
pipeline_tag: text-generation
base_model: Qwen/Qwen3-1.7B
base_model_relation: adapter
license: apache-2.0
language:
- en
datasets:
- databricks/databricks-dolly-15k
- sahil2801/CodeAlpaca-20k
- openai/gsm8k
tags:
- lora
- qwen3
- sft
- reasoning
- conversational
---

# Qwen3-1.7B Caveman

LoRA adapter for [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) that writes 73% fewer tokens on math questions, with no loss of accuracy that we could detect. The reasoning gets shorter and stays in normal English. The final answer drops articles, filler, and pleasantries.

It learned the behavior of the [caveman](https://github.com/JuliusBrussee/caveman) rules, so it does not need them in the prompt. That saves about 480 input tokens per request.

**Use it with reasoning on.** With reasoning off, it loses 20 points of accuracy.

## Results

GSM8K test, 1,319 questions, one sample per question, no system prompt except in the `caveman` rows. Brackets are 95% intervals.

| Mode | Model | Input tokens | Output tokens | Change | Accuracy | Accuracy vs base |
|---|---|---|---|---|---|---|
| Reasoning on | Base | 78 | 2,399 | | 88.6% | |
| Reasoning on | Base with the `caveman` prompt | 560 | 662 | -72% | 88.1% | -0.5 pts [-2.2, +1.1] |
| Reasoning on | **This adapter** | 78 | 650 | -73% | 87.9% | -0.7 pts [-2.4, +0.9] |
| Reasoning off | Base | 82 | 273 | | 82.0% | |
| Reasoning off | Base with the `caveman` prompt | 564 | 103 | -62% | 61.2% | -20.8 pts [-23.6, -18.1] |
| Reasoning off | **This adapter** | 82 | 105 | -62% | 62.1% | -19.9 pts [-22.5, -17.2] |

## How to run it

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = "Qwen/Qwen3-1.7B"
revision = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
tokenizer = AutoTokenizer.from_pretrained(base, revision=revision)
model = AutoModelForCausalLM.from_pretrained(base, revision=revision, dtype="bfloat16", device_map="auto")
model = PeftModel.from_pretrained(model, "REPO_ID")

inputs = tokenizer.apply_chat_template(
    [{"role": "user", "content": "Why is the sky blue?"}],
    add_generation_prompt=True,
    enable_thinking=True,
    return_tensors="pt",
    return_dict=True,
).to(model.device)
output = model.generate(**inputs, max_new_tokens=4096, do_sample=True, temperature=0.6, top_p=0.95, top_k=20)
print(tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

These are the sampling settings of the measurement.

## Training

- **Data:** the base model answered 5,000 questions from Dolly, CodeAlpaca, and GSM8K train with the caveman rules in the prompt. After filtering, 2,722 replies remained. The adapter trained on the question without the rules and the short reply. The answers that come with those datasets were not used.
- **Method:** SFT with LoRA, rank 16, alpha 32, on every linear layer except the output head. Learning rate 2e-4, batch size 16, 2,585 training rows and 137 for validation. It ran for 3 epochs, and this is epoch 2, the one with the lowest validation loss.
- **Compared with:** full fine-tuning on the same data, which tied with it in accuracy and length.

`training_manifest.json` and `measurement_manifest.json` have the settings, versions, and hashes.

## Limits

- One training run, one model, and only math was measured. Quality on general and code questions is unknown.
- 810 of the training replies come from GSM8K train, which may favor it on this test.
- The replies come from a 1.7B model, and only the math ones were checked. Some of the others are wrong. The adapter learned to be brief, not to know more.
- It was trained and measured in English.

## License

Apache 2.0, like the base model. The questions keep the license of their source: Dolly is CC BY-SA 3.0, CodeAlpaca is listed as CC BY 4.0, and GSM8K is MIT. The caveman rules are MIT.
