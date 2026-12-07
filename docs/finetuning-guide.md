# Fine-tuning guide

This guide walks through running the repository's LoRA sequence-classification
example, understanding its output, and adapting it for experiments.

## What the example does

`finetuneaimodel.py` loads the `facebook/opt-125m` model with a two-class
sequence-classification head, attaches LoRA adapters to the attention
projections, and trains on four synthetic sentiment examples. It runs three
epochs, evaluates accuracy, and writes the adapter files to
`my_local_lora_adapter/`.

The example is intentionally small for learning and smoke-testing the
Transformers, PEFT, Accelerate, and Evaluate libraries together. Its accuracy
is measured on the same four examples used for training, so it is not a measure
of generalization or model quality.

## Prerequisites

- Python 3.9 or newer
- Internet access on the first run to download the model and the accuracy
  metric
- A PyTorch installation compatible with your operating system and device

The script uses 4-bit NF4 quantization through bitsandbytes when CUDA is
available. On CPU and Apple Silicon (MPS), it loads standard model weights
instead, which can use more memory.

## Install

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install PyTorch for your platform by following the
[official installation selector](https://pytorch.org/get-started/locally/),
then install the project dependencies:

```bash
python -m pip install transformers peft accelerate evaluate
```

For CUDA-based 4-bit quantization, install bitsandbytes as well:

```bash
python -m pip install bitsandbytes
```

## Run the fine-tuning example

From the repository root, run:

```bash
python finetuneaimodel.py
```

The console output includes the selected device, the number of trainable
parameters, the average loss for each epoch, and the final accuracy result.
The first run downloads the base model and Evaluate's accuracy metric.

After training, `my_local_lora_adapter/` contains the adapter weights and
configuration. It does not contain the base model; load the adapter together
with the same base model when using it in another application.

## Adapt the example

- **Use different examples:** Replace `texts` and `labels` in the script. Keep
  one label per text; the current demo uses `1` for positive and `0` for
  negative.
- **Select another model:** Change `MODEL_ID` to a compatible
  sequence-classification model. Confirm that its architecture includes the
  `q_proj` and `v_proj` modules listed in `target_modules`.
- **Tune training:** Experiment with the LoRA rank and scaling, dropout,
  learning rate, batch size, and epoch count to suit your data and available
  hardware.
- **Evaluate meaningfully:** Use a representative validation set separate from
  the training examples. For real comparisons, keep the validation data
  unchanged between runs.

Larger models and datasets can require substantially more memory and longer
training. Check the selected model's quantization and hardware compatibility
before scaling up.
