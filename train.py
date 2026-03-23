"""
Training pipeline for the Fake News LSTM classifier.

Tokenization: DistilBERT WordPiece tokenizer (HuggingFace)
Model:        Embedding + LSTM + FC + Sigmoid  (unchanged, CPU-friendly)

Changes from v1:
  - No vocab.pkl — tokenizer is loaded directly from HuggingFace at runtime
  - VOCAB_SIZE is fixed at 30,522 (DistilBERT vocab, not dataset-dependent)
  - encode() now wraps the HF tokenizer instead of a hand-built dict

Usage:
    cd project/
    python model/train.py
"""

import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

from utils.preprocess import get_tokenizer, encode, VOCAB_SIZE, MAX_SEQ_LEN
from model.lstm_model import FakeNewsLSTM

# ─── Hyper-parameters ──────────────────────────────────────────────────────────
BATCH_SIZE = 64
EPOCHS     = 5
LR         = 1e-3
EMBED_DIM  = 128
HIDDEN_DIM = 128
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_PATH = "model/model.pt"


# ─── Dataset ───────────────────────────────────────────────────────────────────
class NewsDataset(Dataset):
    def __init__(self, sequences, labels):
        self.X = torch.tensor(sequences, dtype=torch.long)
        self.y = torch.tensor(labels,    dtype=torch.float32)

    def __len__(self):           return len(self.y)
    def __getitem__(self, i):    return self.X[i], self.y[i]


# ─── Data loading ──────────────────────────────────────────────────────────────
def load_data():
    fake_path = "data/Fake.csv"
    true_path = "data/True.csv"

    if not os.path.exists(fake_path) or not os.path.exists(true_path):
        print("\n[ERROR] Dataset files not found.")
        print("  Download from: https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset")
        print("  Place Fake.csv and True.csv in the data/ folder.\n")
        sys.exit(1)

    print("[data] Loading CSVs …")
    fake = pd.read_csv(fake_path)
    true = pd.read_csv(true_path)
    fake["label"] = 1
    true["label"] = 0

    df = pd.concat([fake, true], ignore_index=True)
    text_col = "text" if "text" in df.columns else "title"
    df = df[[text_col, "label"]].rename(columns={text_col: "text"})
    df.dropna(subset=["text"], inplace=True)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    print(f"[data] {len(df):,} samples  (fake={df.label.sum():,}  real={(df.label==0).sum():,})")
    return df


# ─── Training ──────────────────────────────────────────────────────────────────
def train():
    print(f"[device] Using: {DEVICE}")
    df = load_data()

    # Load HF tokenizer once — shared across all encode() calls
    tokenizer = get_tokenizer()

    print("[encode] Tokenizing with DistilBERT WordPiece …")
    sequences = [encode(t, tokenizer, MAX_SEQ_LEN) for t in df["text"]]
    labels    = df["label"].tolist()

    X_tr, X_val, y_tr, y_val = train_test_split(
        sequences, labels, test_size=0.1, random_state=42, stratify=labels
    )

    tr_loader  = DataLoader(NewsDataset(X_tr,  y_tr),  batch_size=BATCH_SIZE, shuffle=True,  num_workers=2)
    val_loader = DataLoader(NewsDataset(X_val, y_val), batch_size=BATCH_SIZE, num_workers=2)

    # VOCAB_SIZE is now fixed (30,522) — no need to pass len(vocab)
    model     = FakeNewsLSTM(VOCAB_SIZE, EMBED_DIM, HIDDEN_DIM).to(DEVICE)
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    print(f"[model] Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"[train] {EPOCHS} epoch(s) …\n")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        t0 = time.time()

        for X_batch, y_batch in tr_loader:
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
            optimizer.zero_grad()
            preds = model(X_batch)
            loss  = criterion(preds, y_batch)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(y_batch)
            correct    += ((preds >= 0.5).float() == y_batch).sum().item()
            total      += len(y_batch)

        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                preds        = model(X_batch.to(DEVICE))
                val_correct += ((preds >= 0.5).float() == y_batch.to(DEVICE)).sum().item()
                val_total   += len(y_batch)

        print(
            f"  Epoch {epoch}/{EPOCHS} | "
            f"Loss: {total_loss/total:.4f} | "
            f"Train: {correct/total*100:.2f}% | "
            f"Val: {val_correct/val_total*100:.2f}% | "
            f"Time: {time.time()-t0:.1f}s"
        )

    torch.save(model.state_dict(), MODEL_PATH)
    print(f"\n[save] Model saved → {MODEL_PATH}")
    print("[done] vocab.pkl is no longer needed — tokenizer loads from HuggingFace\n")


if __name__ == "__main__":
    train()

