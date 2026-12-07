# Fine-tune a transformer with LoRA

A compact, end-to-end example of parameter-efficient fine-tuning for sequence
classification. The script combines [Transformers](https://huggingface.co/docs/transformers),
[PEFT](https://huggingface.co/docs/peft), [Accelerate](https://huggingface.co/docs/accelerate),
and [Evaluate](https://huggingface.co/docs/evaluate) with the small
`facebook/opt-125m` model.

It trains LoRA adapters on four toy sentiment examples, reports accuracy, and
saves the adapter separately from the base model. This is a runnable learning
demo, not a production training recipe: the dataset is intentionally tiny, and
the reported accuracy is computed on the same examples used for training.

For a step-by-step setup and usage walkthrough, see the
[fine-tuning guide](docs/finetuning-guide.md).

## Requirements

- Python 3.9 or newer
- Internet access on the first run to download the model and evaluation metric
- PyTorch with support for your intended device

The script uses standard model weights on CPU or MPS. On a CUDA GPU, it enables
4-bit NF4 quantization with bitsandbytes. Quantization reduces memory use, but
the full-precision CPU/MPS path may require more memory.

## Install

Create and activate a virtual environment, then install the packages:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch transformers peft accelerate evaluate
```

For CUDA 4-bit quantization, also install bitsandbytes:

```bash
python -m pip install bitsandbytes
```

Install a PyTorch build suitable for your operating system and accelerator; see
the [PyTorch installation guide](https://pytorch.org/get-started/locally/).

## Run

From the repository directory:

```bash
python finetuneaimodel.py
```

The script prints the selected device, trainable-parameter count, loss for each
of three epochs, and final accuracy. On the first run, it downloads the model
and the Evaluate accuracy metric.

When training completes, the LoRA adapter is saved to
`./my_local_lora_adapter/`. This contains the adapter weights and configuration,
not a standalone copy of the base model. Load it together with the same base
model when using it elsewhere.

## Customize

- Change `MODEL_ID` in `finetuneaimodel.py` to select another compatible
  sequence-classification model. Check that the model has the attention
  projection modules configured in `target_modules`.
- Replace `texts` and `labels` with your own examples. Labels in this demo are
  `1` for positive and `0` for negative.
- Adjust the LoRA settings, batch size, learning rate, or epoch count for
  experimentation.

For meaningful evaluation, use a representative dataset with a separate
validation split instead of evaluating on the training examples. For larger
models or datasets, also review device memory, quantization compatibility,
training settings, and distributed-training requirements for your environment.
