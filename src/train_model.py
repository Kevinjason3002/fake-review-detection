import torch
import pandas as pd
from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments
from sklearn.model_selection import train_test_split
from datasets import Dataset

# =====================================================
#                GPU CHECK
# =====================================================
print("\n====== GPU CHECK ======")
if torch.cuda.is_available():
    print("GPU available:", True)
    print("Training on:", torch.cuda.get_device_name(0))
else:
    print("GPU available:", False)
    print("Training on CPU")
print("========================\n")

# =====================================================
#                LOAD DATASET
# =====================================================
df = pd.read_csv("../data/clean_reviews.csv", low_memory=False)

print("Columns in dataset:", df.columns.tolist())

# Your dataset contains `reviewText`, `rating`, `verified`
# Build text + label

df = df[["reviewText", "rating", "verified"]].dropna()

df = df.rename(columns={"reviewText": "text"})

# Create label:
# label = 1 → fake
# label = 0 → real
df["label"] = df.apply(
    lambda x: 1 if (x["rating"] == 5 and x["verified"] == 0) else 0,
    axis=1
)

print("\nLabel distribution:")
print(df["label"].value_counts())

# =====================================================
#                TRAIN / TEST SPLIT
# =====================================================
train_df, test_df = train_test_split(df[["text", "label"]], test_size=0.2, random_state=42)

train_dataset = Dataset.from_pandas(train_df)
test_dataset = Dataset.from_pandas(test_df)

# =====================================================
#                TOKENIZER
# =====================================================
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

def tokenize(batch):
    return tokenizer(
        batch["text"],
        truncation=True,
        padding="max_length",
        max_length=256
    )

train_dataset = train_dataset.map(tokenize, batched=True)
test_dataset = test_dataset.map(tokenize, batched=True)

train_dataset = train_dataset.remove_columns(["text"])
test_dataset = test_dataset.remove_columns(["text"])

train_dataset = train_dataset.with_format("torch")
test_dataset = test_dataset.with_format("torch")

# =====================================================
#                MODEL
# =====================================================
model = BertForSequenceClassification.from_pretrained(
    "bert-base-uncased",
    num_labels=2
)

# =====================================================
#           TRAINING ARGUMENTS
# =====================================================
training_args = TrainingArguments(
    output_dir="../model",
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_steps=50,
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=2,
    weight_decay=0.01,
    load_best_model_at_end=True,
    report_to="none"
)

# =====================================================
#                TRAINER
# =====================================================
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset
)

# =====================================================
#                TRAIN
# =====================================================
print("\n===== STARTING TRAINING =====\n")
trainer.train()

# =====================================================
#                SAVE MODEL
# =====================================================
print("\n===== SAVING MODEL =====")
model.save_pretrained("../model")
tokenizer.save_pretrained("../model")
print("Model saved to ../model/")
