# ===== Model 3: Transformer Fine-tuning (Distil-mBERT) =====
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
import evaluate
from sklearn.metrics import classification_report, confusion_matrix

# ---------------------------
# Load datasets
# ---------------------------
train_df = pd.read_csv("training_dataset.csv")
test_df  = pd.read_csv("generated_multilingual_test_200.csv")
eval_df  = pd.read_csv("youtube_processed3_200.csv")

# ---------------------------
# Model & Tokenizer
# ---------------------------
MODEL_NAME = "distilbert-base-multilingual-cased"  # faster than mBERT
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

accuracy = evaluate.load("accuracy")
f1 = evaluate.load("f1")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy.compute(predictions=preds, references=labels)["accuracy"],
        "f1": f1.compute(predictions=preds, references=labels, average="weighted")["f1"]
    }

# ---------------------------
# Function: Train & Evaluate
# ---------------------------
def run_transformer(TASK, output_dir):
    print(f"\n================= {TASK.upper()} (Distil-mBERT) =================")

    # Label encoding
    label_list = sorted(train_df[TASK].unique().tolist())
    label2id = {label: i for i, label in enumerate(label_list)}
    id2label = {i: label for label, i in label2id.items()}

    train_df["labels"] = train_df[TASK].map(label2id)
    test_df["labels"]  = test_df[TASK].map(label2id)
    eval_df["labels"]  = eval_df[TASK].map(label2id)

    # HF Datasets
    train_dataset = Dataset.from_pandas(train_df[["clean_text", "labels"]])
    test_dataset  = Dataset.from_pandas(test_df[["clean_text", "labels"]])
    eval_dataset  = Dataset.from_pandas(eval_df[["clean_text", "labels"]])

    def tokenize(batch):
        return tokenizer(batch["clean_text"], padding="max_length", truncation=True, max_length=64)

    train_dataset = train_dataset.map(tokenize, batched=True)
    test_dataset  = test_dataset.map(tokenize, batched=True)
    eval_dataset  = eval_dataset.map(tokenize, batched=True)

    train_dataset.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
    test_dataset.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
    eval_dataset.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

    # Model
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(label_list),
        id2label=id2label,
        label2id=label2id
    )

    # Training args
    training_args = TrainingArguments(
        output_dir=output_dir,
        eval_strategy="epoch",
        save_total_limit=1,
        learning_rate=2e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=3,    # fewer epochs for speed
        weight_decay=0.01,
        logging_dir=f"{output_dir}/logs",
        logging_steps=10
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )

    # Train
    train_result = trainer.train()
    trainer.save_model(output_dir)

    # Training curves
    logs = trainer.state.log_history
    train_loss, eval_loss, eval_acc = [], [], []
    for entry in logs:
        if "loss" in entry and "epoch" in entry:
            train_loss.append((entry["epoch"], entry["loss"]))
        if "eval_loss" in entry:
            eval_loss.append((entry["epoch"], entry["eval_loss"]))
        if "eval_accuracy" in entry:
            eval_acc.append((entry["epoch"], entry["eval_accuracy"]))

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    if train_loss: plt.plot([e for e, _ in train_loss], [l for _, l in train_loss], label="Train Loss")
    if eval_loss: plt.plot([e for e, _ in eval_loss], [l for _, l in eval_loss], label="Eval Loss")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title(f"{TASK.upper()} - Loss"); plt.legend()

    plt.subplot(1, 2, 2)
    if eval_acc: plt.plot([e for e, _ in eval_acc], [a for _, a in eval_acc], label="Eval Accuracy")
    plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.title(f"{TASK.upper()} - Accuracy"); plt.legend()
    plt.show()

    # Eval helper
    def evaluate_split(name, dataset, df):
        print(f"\n[{name} RESULTS]")
        results = trainer.evaluate(dataset)
        print(results)

        preds = trainer.predict(dataset).predictions
        preds = np.argmax(preds, axis=1)

        print("\nClassification Report:")
        print(classification_report(df["labels"], preds, target_names=[str(l) for l in label_list]))

        cm = confusion_matrix(df["labels"], preds)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=label_list, yticklabels=label_list)
        plt.title(f"Confusion Matrix - {name} ({TASK})")
        plt.xlabel("Predicted")
        plt.ylabel("True")
        plt.show()

    # Evaluate on test + eval
    evaluate_split("DEV/TEST", test_dataset, test_df)
    evaluate_split("FINAL EVAL", eval_dataset, eval_df)


# ---------------------------
# Run both tasks
# ---------------------------
run_transformer("sentiment", "./sentiment_model")
run_transformer("language", "./language_model")
