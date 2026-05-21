# Gemma 4 LaTeX OCR Fine-tuning

Fine-tuning notebook for adapting Gemma 4 Vision to handwritten mathematical formula OCR. The model is trained to convert formula images into LaTeX markup using 4-bit QLoRA with Unsloth on a single Google Colab T4 GPU.

Author: Nguyen Huy Hoang  
GitHub: [@HoangTechCS-AIE](https://github.com/HoangTechCS-AIE)

## Overview

This project fine-tunes `unsloth/gemma-4-E4B-it` on the [`unsloth/LaTeX_OCR`](https://huggingface.co/datasets/unsloth/LaTeX_OCR) dataset. Each sample contains a handwritten math expression image and its ground-truth LaTeX string.

The notebook covers the full workflow:

- Install Unsloth, Transformers, TRL, PEFT, bitsandbytes, and vision dependencies
- Load Gemma 4 E4B Instruct in 4-bit quantized mode
- Add LoRA adapters for parameter-efficient fine-tuning
- Convert image-text pairs into multimodal chat conversations
- Run baseline inference before training
- Fine-tune with `SFTTrainer`
- Run post-training inference
- Save LoRA adapters locally or export merged weights for deployment

## Repository

```text
.
|-- Gemma4_LaTeX_OCR_HoangTechCS.ipynb
`-- README.md
```

## Notebook

Open the notebook:

[`Gemma4_LaTeX_OCR_HoangTechCS.ipynb`](./Gemma4_LaTeX_OCR_HoangTechCS.ipynb)

Recommended runtime:

- Google Colab
- GPU: T4 or better
- VRAM: about 15 GB
- Python 3.12+

If the repository is hosted on GitHub, you can open it in Colab with a URL like:

```text
https://colab.research.google.com/github/HoangTechCS-AIE/gemma4-latex-ocr/blob/main/Gemma4_LaTeX_OCR_HoangTechCS.ipynb
```

## Model

Base model used in the notebook:

```python
model, processor = FastVisionModel.from_pretrained(
    "unsloth/gemma-4-E4B-it",
    load_in_4bit=True,
    use_gradient_checkpointing="unsloth",
)
```

LoRA configuration:

| Setting | Value |
| --- | --- |
| Vision layers | Enabled |
| Language layers | Enabled |
| Attention modules | Enabled |
| MLP modules | Enabled |
| LoRA rank | `r=32` |
| LoRA alpha | `32` |
| LoRA dropout | `0` |
| Target modules | `all-linear` |
| Random seed | `3407` |

## Dataset

Dataset:

```python
dataset = load_dataset("unsloth/LaTeX_OCR", split="train")
```

Each example is converted into a multimodal chat format:

```python
[
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "Write the LaTeX representation for this image."},
            {"type": "image", "image": sample["image"]},
        ],
    },
    {
        "role": "assistant",
        "content": [{"type": "text", "text": sample["text"]}],
    },
]
```

## Training Configuration

The notebook is configured as a quick demonstration run:

| Parameter | Value |
| --- | --- |
| Per-device batch size | `1` |
| Gradient accumulation | `4` |
| Effective batch size | `4` |
| Max steps | `60` |
| Learning rate | `2e-4` |
| Optimizer | `adamw_8bit` |
| Scheduler | `cosine` |
| Warmup ratio | `0.03` |
| Max sequence length | `2048` |
| Output directory | `outputs` |
| Reporting | `none` |

For a longer run, replace `max_steps=60` with a full epoch setting such as:

```python
num_train_epochs = 2
```

## Inference

The notebook uses the Gemma 4 chat template and recommended decoding settings:

```python
result = model.generate(
    **inputs,
    streamer=text_streamer,
    max_new_tokens=128,
    use_cache=True,
    temperature=1.0,
    top_p=0.95,
    top_k=64,
)
```

The workflow compares:

- Baseline inference from the base model before fine-tuning
- Post-training inference after LoRA fine-tuning

The expected improvement is that the fine-tuned model produces more structured and syntactically valid LaTeX for handwritten formula images.

## Saving

The notebook saves LoRA adapters locally:

```python
model.save_pretrained("gemma4_latex_ocr_lora")
processor.save_pretrained("gemma4_latex_ocr_lora")
```

To publish adapters to Hugging Face Hub, uncomment and update the notebook lines:

```python
model.push_to_hub("HoangTechCS-AIE/gemma4-latex-ocr", token="YOUR_HF_TOKEN")
processor.push_to_hub("HoangTechCS-AIE/gemma4-latex-ocr", token="YOUR_HF_TOKEN")
```

## Deployment Export

The notebook includes optional merged export paths:

- `gemma4_latex_ocr_merged`: merged float16 weights for vLLM-style serving
- Hugging Face Hub merged export via `push_to_hub_merged`

See the [Unsloth inference and deployment docs](https://unsloth.ai/docs/basics/inference-and-deployment) for additional export formats such as GGUF.

## Notes

- The notebook installs dependencies inside the Colab session, so no separate `requirements.txt` is required.
- The demo configuration is intentionally short and optimized for fast experimentation.
- For production-quality OCR, train for more steps or epochs and evaluate on a held-out validation set.
- Generated folders such as `outputs/`, `gemma4_latex_ocr_lora/`, and merged model exports can be large and are usually not committed to Git.

## License

No license file is included yet. Add a license before distributing or accepting external contributions.
