import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig
from peft import get_peft_model, LoraConfig, TaskType
from accelerate import Accelerator
import evaluate

# 1. Initialize Accelerate (Automatically detects CUDA, MPS, or CPU)
accelerator = Accelerator()
print(f"Running on device: {accelerator.device}")

MODEL_ID = "facebook/opt-125m"
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

# 2. Configure bitsandbytes (4-bit Quantization if CUDA GPU is available)
use_4bit = torch.cuda.is_available()
if use_4bit:
    print("CUDA GPU detected: Enabling 4-bit NF4 quantization via bitsandbytes...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID, num_labels=2, quantization_config=bnb_config, device_map="auto"
    )
else:
    print("No CUDA GPU detected: Loading standard weights on CPU/MPS via Accelerate...")
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID, num_labels=2)

# 3. Configure PEFT (Attach lightweight LoRA adapters)
peft_config = LoraConfig(
    task_type=TaskType.SEQ_CLS,
    r=8,                      # Rank of the low-rank matrices
    lora_alpha=16,            # Scaling factor
    lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"] # Target attention layers
)
model = get_peft_model(model, peft_config)

# Display the massive reduction in trainable parameters
print("\n--- Parameter Efficiency Report ---")
model.print_trainable_parameters()

# 4. Create a tiny synthetic dataset (Sentiment: 1 = Positive, 0 = Negative)
texts = [
    "This library makes training models effortless and fast.",
    "Running out of GPU memory is frustrating and slow.",
    "Quantization saved my local workstation workflow.",
    "The documentation was confusing and broken."
]
labels = [1, 0, 1, 0]

encodings = tokenizer(texts, truncation=True, padding=True, return_tensors="pt")

class SimpleDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels
    def __getitem__(self, idx):
        item = {key: val[idx] for key, val in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item
    def __len__(self):
        return len(self.labels)

dataloader = DataLoader(SimpleDataset(encodings, labels), batch_size=2, shuffle=True)
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)

# 5. Prepare all objects with Accelerate for device-agnostic execution
model, optimizer, dataloader = accelerator.prepare(model, optimizer, dataloader)

# 6. Run a quick fine-tuning loop
print("\n--- Starting Fine-Tuning ---")
model.train()
for epoch in range(3):
    total_loss = 0
    for batch in dataloader:
        optimizer.zero_grad()
        outputs = model(**batch)
        loss = outputs.loss
        accelerator.backward(loss) # Accelerate handles mixed-precision/distributed gradients
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch + 1} | Loss: {total_loss / len(dataloader):.4f}")

# 7. Evaluate the model using the Evaluate library
print("\n--- Evaluating Model ---")
accuracy_metric = evaluate.load("accuracy")
model.eval()

for batch in dataloader:
    with torch.no_grad():
        outputs = model(**batch)
    predictions = torch.argmax(outputs.logits, dim=-1)
    
    # Gather predictions safely across devices before computing metrics
    preds, refs = accelerator.gather_for_metrics((predictions, batch["labels"]))
    accuracy_metric.add_batch(predictions=preds, references=refs)

final_score = accuracy_metric.compute()
print(f"Final Evaluation Result: {final_score}")

# 8. Save ONLY the tiny PEFT adapter (a few megabytes instead of the whole model)
model.save_pretrained("./my_local_lora_adapter")
print("\nSaved lightweight LoRA adapter to './my_local_lora_adapter'")
