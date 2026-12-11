"""Fine-tune a small transformer (MiniLM-L6, 22 M parameters) end to end, per target.

An experiment to answer: does fine-tuning beat the frozen-embedding and TF-IDF models?
- same train / validation / test split as `ticketclf train`
- epochs chosen by validation macro F1 (early stopping); test evaluated once with the best epoch
- results written to reports/finetune_results.json and logged to MLflow

Usage:  python scripts/finetune_transformer.py [--epochs 6] [--max-length 192]
Runs on Apple-silicon GPU (MPS), CUDA or CPU.
"""

from __future__ import annotations

import argparse
import copy
import json
import time

import mlflow
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from ticketclf.config import SEED, TARGETS, Settings
from ticketclf.data import load_splits
from ticketclf.evaluate import classification_metrics

MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def encode(tok, texts, max_length):
    return tok(texts, truncation=True, max_length=max_length, padding=True, return_tensors="pt")


def predict(model, tok, texts, max_length, dev, batch=128) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            enc = {k: v.to(dev) for k, v in encode(tok, texts[i : i + batch], max_length).items()}
            out.append(torch.softmax(model(**enc).logits, dim=-1).cpu().numpy())
    return np.concatenate(out)


def run_target(target: str, data, args, dev) -> dict:
    torch.manual_seed(SEED)
    labels = sorted(data.train[target].unique())
    idx = {c: i for i, c in enumerate(labels)}
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=len(labels)).to(dev)
    x_tr, y_tr = data.train["text"].tolist(), np.array([idx[c] for c in data.train[target]])
    x_va, y_va = data.val["text"].tolist(), data.val[target].to_numpy()
    # class weights (inverse frequency) for the imbalanced queue target
    counts = np.bincount(y_tr, minlength=len(labels))
    weights = torch.tensor(len(y_tr) / (len(labels) * counts), dtype=torch.float32, device=dev)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * int(np.ceil(len(x_tr) / args.batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    order = np.arange(len(x_tr))
    rng = np.random.default_rng(SEED)
    best = {"f1_macro": -1.0}
    best_state = None
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        rng.shuffle(order)
        start = time.perf_counter()
        for i in range(0, len(order), args.batch_size):
            b = order[i : i + args.batch_size]
            enc = {k: v.to(dev) for k, v in encode(tok, [x_tr[j] for j in b], args.max_length).items()}
            loss = loss_fn(model(**enc).logits, torch.tensor(y_tr[b], device=dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        proba = predict(model, tok, x_va, args.max_length, dev)
        m = classification_metrics(y_va, np.array(labels)[proba.argmax(axis=1)])
        history.append({"epoch": epoch, "seconds": round(time.perf_counter() - start, 1), **{k: round(v, 4) for k, v in m.items()}})
        print(target, history[-1], flush=True)
        if m["f1_macro"] > best["f1_macro"]:
            best = {"epoch": epoch, **m}
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
    model.load_state_dict(best_state)
    proba = predict(model, tok, data.test["text"].tolist(), args.max_length, dev)
    test = classification_metrics(data.test[target].to_numpy(), np.array(labels)[proba.argmax(axis=1)])
    t0 = time.perf_counter()
    for text in data.test["text"].tolist()[:100]:
        predict(model, tok, [text], args.max_length, dev)
    single_ms = (time.perf_counter() - t0) * 10
    return {"best_epoch": best["epoch"], "validation": best, "test": test, "single_ms_mean": round(single_ms, 2), "history": history}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--max-length", type=int, default=192)
    args = ap.parse_args()
    settings = Settings.from_env()
    data = load_splits(settings.processed_dir)
    dev = device()
    mlflow.set_tracking_uri(settings.mlflow_uri)
    mlflow.set_experiment("ticket-classification")
    results = {"model": MODEL, "device": str(dev), "params": vars(args)}
    with mlflow.start_run(run_name="finetune-minilm"):
        mlflow.log_params({"model": MODEL, **vars(args)})
        for target in TARGETS:
            r = run_target(target, data, args, dev)
            results[target] = r
            mlflow.log_metrics({f"{target}_val_f1_macro": r["validation"]["f1_macro"], **{f"{target}_test_{k}": v for k, v in r["test"].items()}})
    out = settings.reports_dir / "finetune_results.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("written", out)


if __name__ == "__main__":
    main()
