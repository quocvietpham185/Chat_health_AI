import os
import pandas as pd
from sklearn.model_selection import train_test_split
from datasets import Dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    set_seed
)
from sklearn.metrics import accuracy_score, f1_score
import torch

os.environ["WANDB_DISABLED"] = "true"
set_seed(42)

# ==========================================
# 1️⃣ Đọc dữ liệu
# ==========================================
df = pd.read_csv("messages_train.csv")

# Gộp thêm symptom + duration vào text để model hiểu ngữ cảnh tốt hơn
df["text"] = (
    df["text"].astype(str)
    + " | Triệu chứng: " + df["symptom"].astype(str)
    + " | Thời gian: " + df["duration"].astype(str)
)

# Chỉ giữ cột cần thiết
df = df[["text", "label"]]

# ==========================================
# 2️⃣ Chia train/test
# ==========================================
train_df, test_df = train_test_split(
    df, test_size=0.2, stratify=df["label"], random_state=42
)

dataset = DatasetDict({
    "train": Dataset.from_pandas(train_df.reset_index(drop=True)),
    "test": Dataset.from_pandas(test_df.reset_index(drop=True))
})
print("✅ Dữ liệu đã chia thành công!")

# ==========================================
# 3️⃣ PhoBERT + Tokenizer
# ==========================================
model_name = "vinai/phobert-base"
tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
num_labels = df["label"].nunique()
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)
print("✅ PhoBERT đã tải thành công!")

# ==========================================
# 4️⃣ Tokenize dữ liệu
# ==========================================
def tokenize_fn(batch):
    return tokenizer(
        batch["text"],
        padding="max_length",
        truncation=True,
        max_length=128
    )

tokenized = dataset.map(tokenize_fn, batched=True)
tokenized = tokenized.remove_columns(["text"]).rename_column("label", "labels")
tokenized.set_format("torch")

train_dataset = tokenized["train"]
eval_dataset = tokenized["test"]

# ==========================================
# 5️⃣ Metric đánh giá
# ==========================================
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = torch.argmax(torch.tensor(logits), dim=-1)
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average="weighted")
    return {"accuracy": acc, "f1": f1}

# ==========================================
# 6️⃣ Cấu hình huấn luyện
# ==========================================
try:
    training_args = TrainingArguments(
    output_dir="./results",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=3,
    weight_decay=0.01,
    logging_dir="./logs",
    logging_steps=50,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    greater_is_better=True,
)
except TypeError:
    training_args = TrainingArguments( 
    output_dir="./results", 
    learning_rate=2e-5, 
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8, 
    num_train_epochs=3, 
    weight_decay=0.01, 
    logging_dir="./logs", 
    logging_steps=50, 
)
    
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    compute_metrics=compute_metrics,
)

# ==========================================
# 7️⃣ Huấn luyện
# ==========================================
trainer.train()
eval_results = trainer.evaluate()

print("\n📊 Kết quả cuối cùng:")
for k, v in eval_results.items():
    print(f"{k}: {v:.4f}")
