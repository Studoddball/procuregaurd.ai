"""Train the from-scratch neural networks (BiLSTM or TextCNN) in PyTorch.

    python -m evaluation.train_neural --arch lstm --smoke   # 2 epochs on 64 messages: checks the setup
    python -m evaluation.train_neural --arch lstm
    python -m evaluation.train_neural --arch cnn

Trains on the TRAIN split, picks the best epoch on VALIDATION macro-F1, saves the model to
models/saved/<arch>/ and writes results/predictions_<arch>.csv for every message. The test split,
the challenge set and the Indian-English test set are only predicted - never trained on or used for
selection. Single seed (42), fixed hyper-parameters (no grid): embeddings are learned from scratch.

NOTE: written without being able to run PyTorch in the authoring sandbox. Run --smoke first.
"""
from __future__ import annotations

import argparse
import json
import random

import numpy as np
from sklearn.metrics import f1_score

from evaluation.common import LABELS, load_all, write_predictions
from models import neural_torch as nt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=nt.ARCHS, required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    import torch
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, "| arch:", args.arch)

    df = load_all()
    l2i = {l: i for i, l in enumerate(LABELS)}
    train, val = df[df.split == "train"], df[df.split == "val"]
    if args.smoke:
        train, val, args.epochs = train.head(64), val.head(32), 2
    vocab = nt.build_vocab(train["message"])          # vocabulary from TRAIN only
    hparams = dict(emb=100, hidden=64, dropout=0.3, n_filters=100)
    net = nt.build_net(args.arch, len(vocab), **hparams).to(device)

    tr_ids, tr_len = nt.encode(train["message"], vocab)
    tr_y = [l2i[l] for l in train["commitment_status"]]

    def predict_labels(frame):
        net.eval()
        ids, lens = nt.encode(frame["message"], vocab)
        out_l, out_p = [], []
        with torch.no_grad():
            for i in range(0, len(ids), 64):
                x, l = nt.to_batch(ids[i:i + 64], lens[i:i + 64], torch, device)
                p = torch.softmax(net(x, l), dim=-1).cpu().numpy()
                out_l.extend(p.argmax(1).tolist()); out_p.extend(p.max(1).tolist())
        return [LABELS[k] for k in out_l], out_p

    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    loss_fn = torch.nn.CrossEntropyLoss()
    best_f1, best_state = -1.0, None
    for ep in range(1, args.epochs + 1):
        net.train()
        order = list(range(len(tr_ids)))
        random.shuffle(order)
        total = 0.0
        for i in range(0, len(order), args.batch_size):
            b = order[i:i + args.batch_size]
            x, l = nt.to_batch([tr_ids[j] for j in b], [tr_len[j] for j in b], torch, device)
            y = torch.tensor([tr_y[j] for j in b], device=device)
            loss = loss_fn(net(x, l), y)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(b)
        vp, _ = predict_labels(val)
        f1 = f1_score(val["commitment_status"], vp, average="macro")
        print(f"epoch {ep:>2}: train loss {total / len(order):.3f} | val macro-F1 {f1:.4f}")
        if f1 > best_f1:
            best_f1 = f1
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    print(f"best validation macro-F1: {best_f1:.4f}")
    if args.smoke:
        print("smoke test OK - nothing saved. Run without --smoke for the real training.")
        return
    out = nt.model_dir(args.arch)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, out / "model.pt")
    (out / "vocab.json").write_text(json.dumps(vocab))
    (out / "meta.json").write_text(json.dumps(dict(arch=args.arch, hparams=hparams, best_val_macro_f1=best_f1,
                                                  epochs=args.epochs, lr=args.lr, seed=args.seed)))
    pred, conf = predict_labels(df)
    write_predictions(args.arch, df, [dict(label=l, confidence=c) for l, c in zip(pred, conf)])
    print("saved model to", out, "and predictions to", f"results/predictions_{args.arch}.csv")


if __name__ == "__main__":
    main()
