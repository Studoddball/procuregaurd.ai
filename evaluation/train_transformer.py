"""Fine-tune DistilBERT for 3-class delivery-commitment classification.

    python -m evaluation.train_transformer              # full run
    python -m evaluation.train_transformer --smoke      # 1 epoch on 32 messages (checks the setup)

Reads data/supplier_messages.csv (train/val splits) and data/challenge_set.csv.
Selects the best epoch on VALIDATION macro-F1, saves the model to models/saved/transformer/
and writes results/predictions_transformer.csv for every message (test and challenge
messages are only predicted, never trained on or used for selection).

Requires: pip install torch transformers   (GPU optional; CPU takes roughly 10-20 minutes)

NOTE: written without being able to run PyTorch in the authoring sandbox. Run --smoke first.
"""
from __future__ import annotations

import argparse
import random

import numpy as np
from sklearn.metrics import f1_score

from evaluation.common import LABELS, ROOT, load_all, write_predictions

OUT_DIR = ROOT / "models" / "saved" / "transformer"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="distilbert-base-uncased")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--max-length", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true", help="tiny run to verify the environment")
    args = ap.parse_args()

    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    df = load_all()
    l2i = {l: i for i, l in enumerate(LABELS)}
    train, val = df[df.split == "train"], df[df.split == "val"]
    if args.smoke:
        train, val, args.epochs = train.head(32), val.head(16), 1

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=l2i).to(device)

    def encode(texts):
        return tok(list(texts), truncation=True, max_length=args.max_length, padding=True, return_tensors="pt")

    def batches(frame, shuffle):
        idx = list(range(len(frame)))
        if shuffle:
            random.shuffle(idx)
        for i in range(0, len(idx), args.batch_size):
            sub = frame.iloc[idx[i:i + args.batch_size]]
            enc = encode(sub["message"])
            y = torch.tensor([l2i[l] for l in sub["commitment_status"]])
            yield {k: v.to(device) for k, v in enc.items()}, y.to(device)

    def predict_frame(frame):
        model.eval()
        preds, probs = [], []
        with torch.no_grad():
            for i in range(0, len(frame), 32):
                enc = encode(frame["message"].iloc[i:i + 32])
                p = torch.softmax(model(**{k: v.to(device) for k, v in enc.items()}).logits, -1).cpu().numpy()
                probs.extend(p.max(1).tolist()); preds.extend(p.argmax(1).tolist())
        return [LABELS[k] for k in preds], probs

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * ((len(train) + args.batch_size - 1) // args.batch_size)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1 - s / max(1, steps)))
    best_f1, best_state = -1.0, None
    for ep in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for enc, y in batches(train, shuffle=True):
            loss = model(**enc, labels=y).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            total += loss.item()
        vp, _ = predict_frame(val)
        f1 = f1_score(val["commitment_status"], vp, average="macro")
        print(f"epoch {ep}: train loss {total:.3f} | val macro-F1 {f1:.4f}")
        if f1 > best_f1:
            best_f1 = f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    print(f"best validation macro-F1: {best_f1:.4f}")

    if args.smoke:
        print("smoke test OK - nothing saved. Run without --smoke for the real training.")
        return
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUT_DIR)
    tok.save_pretrained(OUT_DIR)
    pred, conf = predict_frame(df)
    write_predictions("transformer", df, [dict(label=l, confidence=c) for l, c in zip(pred, conf)])
    print("saved model to", OUT_DIR, "and predictions to results/predictions_transformer.csv")


if __name__ == "__main__":
    main()
