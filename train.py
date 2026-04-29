"""
═══════════════════════════════════════════════════════════════════
 SpamShield AI — BERT Fine-Tuning Script
 Trains bert-base-uncased on emails.csv for binary spam classification
═══════════════════════════════════════════════════════════════════
"""

import os
import re
import logging
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    BertTokenizer,
    BertForSequenceClassification,
    AdamW,
    get_linear_schedule_with_warmup,
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, f1_score
import nltk
from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet

# ── Logging Setup ──
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("SpamShield-Train")

# ── Config ──
class Config:
    CSV_PATH = "emails.csv"
    MODEL_NAME = "bert-base-uncased"
    MODEL_SAVE_DIR = "model"
    MAX_LEN = 256            # Max tokens per email (256 for speed, 512 for accuracy)
    BATCH_SIZE = 16
    EPOCHS = 3
    LEARNING_RATE = 2e-5
    WARMUP_RATIO = 0.1
    TRAIN_SPLIT = 0.85
    MAX_SAMPLES = 20000      # Limit samples for faster training on large datasets
    SEED = 42
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ═══════════════ DATA LOADING & PREPROCESSING ═══════════════

def download_nltk_data():
    """Download required NLTK data packages."""
    for pkg in ["wordnet", "omw-1.4", "averaged_perceptron_tagger", "punkt_tab"]:
        try:
            nltk.download(pkg, quiet=True)
        except Exception:
            pass


def extract_email_parts(raw_message: str) -> dict:
    """
    Parse a raw email string (with headers) into subject + body.
    Handles the Enron dataset format: headers followed by blank line then body.
    """
    if not isinstance(raw_message, str):
        return {"subject": "", "body": ""}

    # Split headers from body at first blank line
    parts = raw_message.split("\n\n", 1)
    headers = parts[0] if len(parts) > 0 else ""
    body = parts[1].strip() if len(parts) > 1 else ""

    # Extract subject from headers
    subject = ""
    for line in headers.split("\n"):
        if line.lower().startswith("subject:"):
            subject = line[len("subject:"):].strip()
            break

    return {"subject": subject, "body": body}


def clean_text(text: str) -> str:
    """Basic text cleaning: remove excessive whitespace, URLs, email headers artifacts."""
    if not isinstance(text, str):
        return ""
    # Remove forwarded message headers
    text = re.sub(r"-{3,}.*?-{3,}", " ", text)
    # Remove email addresses
    text = re.sub(r"\S+@\S+", "[EMAIL]", text)
    # Remove URLs
    text = re.sub(r"https?://\S+", "[URL]", text)
    # Remove excessive whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


def lemmatize_text(text: str, lemmatizer: WordNetLemmatizer) -> str:
    """Apply lemmatization to reduce words to their base forms."""
    words = text.split()
    lemmatized = []
    for word in words:
        # Only lemmatize alphabetic words
        if word.isalpha():
            lemmatized.append(lemmatizer.lemmatize(word.lower()))
        else:
            lemmatized.append(word.lower())
    return " ".join(lemmatized)


# ── Spam Labeling Heuristic ──
# Since Enron dataset doesn't have explicit spam labels, we use keyword heuristics.
# For production, use a pre-labeled dataset like SpamAssassin.

SPAM_KEYWORDS_STRONG = [
    "congratulations", "winner", "lottery", "prize", "claim your",
    "act now", "limited time", "expires", "urgent action",
    "click here", "verify your account", "suspended",
    "bank account", "social security", "password",
    "nigerian", "inheritance", "million dollars",
    "free money", "cash bonus", "wire transfer",
    "you have been selected", "risk free",
    "dear friend", "dear customer",
]

SPAM_KEYWORDS_MODERATE = [
    "unsubscribe", "opt-out", "bulk mail",
    "offer", "discount", "promotion", "guaranteed",
    "credit card", "investment opportunity",
    "work from home", "earn money",
    "no obligation", "call now",
]


def label_email(subject: str, body: str) -> int:
    """
    Heuristic labeling for the Enron dataset.
    Returns 1 for spam, 0 for ham.
    """
    text = f"{subject} {body}".lower()
    score = 0

    for kw in SPAM_KEYWORDS_STRONG:
        if kw in text:
            score += 3

    for kw in SPAM_KEYWORDS_MODERATE:
        if kw in text:
            score += 1

    # Check for excessive caps
    caps_words = re.findall(r"\b[A-Z]{3,}\b", f"{subject} {body}")
    if len(caps_words) > 3:
        score += 2

    # Check for excessive punctuation
    if len(re.findall(r"[!?]{2,}", f"{subject} {body}")) > 1:
        score += 2

    return 1 if score >= 3 else 0


# ═══════════════ DATASET CLASS ═══════════════

class EmailDataset(Dataset):
    """PyTorch Dataset for tokenized email texts."""

    def __init__(self, texts, labels, tokenizer, max_len):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]

        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt",
        )

        return {
            "input_ids": encoding["input_ids"].flatten(),
            "attention_mask": encoding["attention_mask"].flatten(),
            "label": torch.tensor(label, dtype=torch.long),
        }


# ═══════════════ TRAINING LOOP ═══════════════

def train_epoch(model, dataloader, optimizer, scheduler, device):
    """Train for one epoch, return average loss and accuracy."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for batch_idx, batch in enumerate(dataloader):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)

        optimizer.zero_grad()
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss
        logits = outputs.logits

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        preds = torch.argmax(logits, dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        if (batch_idx + 1) % 50 == 0:
            logger.info(
                f"  Batch {batch_idx + 1}/{len(dataloader)} │ "
                f"Loss: {loss.item():.4f} │ "
                f"Running Acc: {correct / total:.4f}"
            )

    return total_loss / len(dataloader), correct / total


def evaluate(model, dataloader, device):
    """Evaluate model, return loss, accuracy, and predictions."""
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            total_loss += outputs.loss.item()

            preds = torch.argmax(outputs.logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="weighted")

    return avg_loss, accuracy, f1, all_preds, all_labels


# ═══════════════ MAIN ═══════════════

def main():
    logger.info("=" * 60)
    logger.info("  SpamShield AI — BERT Fine-Tuning Pipeline")
    logger.info("=" * 60)
    logger.info(f"  Device: {Config.DEVICE}")
    logger.info(f"  Model:  {Config.MODEL_NAME}")
    logger.info(f"  Epochs: {Config.EPOCHS}")
    logger.info(f"  Batch:  {Config.BATCH_SIZE}")
    logger.info(f"  MaxLen: {Config.MAX_LEN}")
    logger.info("=" * 60)

    # ── Step 1: Download NLTK Data ──
    logger.info("📦 Downloading NLTK data...")
    download_nltk_data()
    lemmatizer = WordNetLemmatizer()

    # ── Step 2: Load CSV ──
    logger.info(f"📂 Loading dataset from {Config.CSV_PATH}...")
    if not os.path.exists(Config.CSV_PATH):
        logger.error(f"❌ File not found: {Config.CSV_PATH}")
        logger.error("   Place emails.csv in the project root and retry.")
        return

    df = pd.read_csv(Config.CSV_PATH)
    logger.info(f"   Raw rows: {len(df):,}")
    logger.info(f"   Columns: {list(df.columns)}")

    # ── Step 3: Clean Data ──
    logger.info("🧹 Cleaning data (nulls, duplicates)...")
    initial_count = len(df)
    df = df.dropna(subset=["message"])
    df = df.drop_duplicates(subset=["message"])
    logger.info(f"   Removed {initial_count - len(df):,} null/duplicate rows")
    logger.info(f"   Clean rows: {len(df):,}")

    # ── Step 4: Extract Email Parts ──
    logger.info("✉️  Extracting subject + body from raw emails...")
    parsed = df["message"].apply(extract_email_parts)
    df["subject"] = parsed.apply(lambda x: x["subject"])
    df["body"] = parsed.apply(lambda x: x["body"])

    # ── Step 5: Combine Subject + Body, Clean, Lemmatize ──
    logger.info("🔤 Cleaning and lemmatizing text...")
    df["text"] = df.apply(lambda r: clean_text(f"{r['subject']} {r['body']}"), axis=1)
    df["text"] = df["text"].apply(lambda t: lemmatize_text(t, lemmatizer))

    # Remove empty texts
    df = df[df["text"].str.len() > 10]
    logger.info(f"   Processable emails: {len(df):,}")

    # ── Step 6: Label Emails ──
    logger.info("🏷️  Labeling emails using heuristic classifier...")
    df["label"] = df.apply(lambda r: label_email(r["subject"], r["body"]), axis=1)
    spam_count = df["label"].sum()
    ham_count = len(df) - spam_count
    logger.info(f"   Spam: {spam_count:,} ({spam_count / len(df) * 100:.1f}%)")
    logger.info(f"   Ham:  {ham_count:,} ({ham_count / len(df) * 100:.1f}%)")

    # ── Step 7: Sample for Training ──
    if len(df) > Config.MAX_SAMPLES:
        logger.info(f"📊 Sampling {Config.MAX_SAMPLES:,} emails for training...")
        # Stratified sampling to maintain class balance
        df = df.groupby("label", group_keys=False).apply(
            lambda x: x.sample(
                n=min(len(x), Config.MAX_SAMPLES // 2),
                random_state=Config.SEED,
            )
        )
        logger.info(f"   Sampled: {len(df):,} emails")

    # ── Step 8: Train/Val Split ──
    texts = df["text"].tolist()
    labels = df["label"].tolist()

    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts, labels,
        test_size=1 - Config.TRAIN_SPLIT,
        random_state=Config.SEED,
        stratify=labels,
    )
    logger.info(f"   Train: {len(train_texts):,} │ Val: {len(val_texts):,}")

    # ── Step 9: Tokenizer ──
    logger.info(f"🔧 Loading tokenizer: {Config.MODEL_NAME}...")
    tokenizer = BertTokenizer.from_pretrained(Config.MODEL_NAME)

    train_dataset = EmailDataset(train_texts, train_labels, tokenizer, Config.MAX_LEN)
    val_dataset = EmailDataset(val_texts, val_labels, tokenizer, Config.MAX_LEN)

    train_loader = DataLoader(train_dataset, batch_size=Config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=Config.BATCH_SIZE)

    # ── Step 10: Model ──
    logger.info(f"🧠 Loading BERT model: {Config.MODEL_NAME}...")
    model = BertForSequenceClassification.from_pretrained(
        Config.MODEL_NAME,
        num_labels=2,
        output_attentions=False,
        output_hidden_states=False,
    )
    model.to(Config.DEVICE)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"   Total params:     {total_params:,}")
    logger.info(f"   Trainable params: {trainable_params:,}")

    # ── Step 11: Optimizer & Scheduler ──
    optimizer = AdamW(model.parameters(), lr=Config.LEARNING_RATE, eps=1e-8)
    total_steps = len(train_loader) * Config.EPOCHS
    warmup_steps = int(total_steps * Config.WARMUP_RATIO)

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    logger.info(f"   Total steps: {total_steps:,} │ Warmup: {warmup_steps:,}")

    # ── Step 12: Training Loop ──
    logger.info("")
    logger.info("🚀 Starting training...")
    logger.info("─" * 60)

    best_f1 = 0.0

    for epoch in range(Config.EPOCHS):
        logger.info(f"\n📌 Epoch {epoch + 1}/{Config.EPOCHS}")
        logger.info("─" * 40)

        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, optimizer, scheduler, Config.DEVICE
        )
        logger.info(f"  Train Loss: {train_loss:.4f} │ Train Acc: {train_acc:.4f}")

        # Validate
        val_loss, val_acc, val_f1, val_preds, val_labels_list = evaluate(
            model, val_loader, Config.DEVICE
        )
        logger.info(f"  Val Loss:   {val_loss:.4f} │ Val Acc: {val_acc:.4f} │ Val F1: {val_f1:.4f}")

        # Save best model
        if val_f1 > best_f1:
            best_f1 = val_f1
            os.makedirs(Config.MODEL_SAVE_DIR, exist_ok=True)
            model.save_pretrained(Config.MODEL_SAVE_DIR)
            tokenizer.save_pretrained(Config.MODEL_SAVE_DIR)
            logger.info(f"  💾 Best model saved to ./{Config.MODEL_SAVE_DIR}/ (F1: {best_f1:.4f})")

    # ── Step 13: Final Evaluation ──
    logger.info("")
    logger.info("=" * 60)
    logger.info("📊 Final Evaluation on Validation Set")
    logger.info("=" * 60)

    val_loss, val_acc, val_f1, val_preds, val_labels_list = evaluate(
        model, val_loader, Config.DEVICE
    )

    print("\n" + classification_report(
        val_labels_list, val_preds,
        target_names=["Ham (Legitimate)", "Spam"],
        digits=4,
    ))

    logger.info(f"  Final Accuracy: {val_acc:.4f}")
    logger.info(f"  Final F1 Score: {val_f1:.4f}")
    logger.info(f"  Model saved to: ./{Config.MODEL_SAVE_DIR}/")
    logger.info("")
    logger.info("✅ Training complete! Run `python app.py` to start the API server.")


if __name__ == "__main__":
    main()
