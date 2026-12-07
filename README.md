# finetuneaimodel
Modernizing Large Model Adaptation with bitsandbytes, PEFT, Accelerate, and Evaluate


# Hands-On Local Python Lab

# The script below demonstrates all four libraries working together in a complete end-to-end pipeline.
To ensure anyone can run this locally—whether you have an NVIDIA GPU, an Apple Silicon Mac, or a standard CPU-only laptop—this lab uses a compact, fast-downloading model (facebook/opt-125m). The exact same code architecture scales up to 7B, 13B, or 70B models simply by changing the MODEL_ID.

* Installation

* Run the following command in your terminal to install the required packages:
bash
pip install torch transformers bitsandbytes peft accelerate evaluate scikit-learn
