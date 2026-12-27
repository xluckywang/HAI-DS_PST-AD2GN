#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Evaluate a trained model once on a labelled test set.

Loads ``F_sh.pt`` and ``C.pt`` from a checkpoint directory, predicts every test
image once, and reports accuracy, macro precision/recall/F1, macro ROC-AUC /
PR-AUC, per-class metrics and the confusion matrix.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, TensorDataset

from adafn.data import MyDataLoader
from adafn.models import _netC, _netF_sh
from adafn.utils import Parameters, load_state_dict_compatible


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test a trained classifier (F_sh + C) on a labelled test directory.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Checkpoint directory containing F_sh.pt, C.pt and optional meta.json.",
    )
    parser.add_argument("--test_dir", type=str, default="", help="Labelled test directory: <class_name>/*.jpg (required).")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--gpu", type=int, default=0, help="GPU index; -1 for CPU.")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--output_dir", type=str, default="results/test")
    return parser.parse_args()


def resolve_device(gpu: int) -> torch.device:
    if gpu >= 0 and torch.cuda.is_available():
        return torch.device(f"cuda:{gpu}")
    return torch.device("cpu")


def load_state_dict(path: Path, device: torch.device) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {path}")
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


def main() -> None:
    args = parse_args()
    if not args.test_dir:
        raise SystemExit("error: --test_dir is required")
    checkpoint_dir = Path(args.checkpoint)
    if not checkpoint_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint_dir}")
    if not os.path.isdir(args.test_dir):
        raise FileNotFoundError(f"Test directory not found: {args.test_dir}")

    meta_path = checkpoint_dir / "meta.json"
    class_names = None
    image_size = (224, 224)
    if meta_path.is_file():
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        class_names = meta.get("class_names")
        image_size = tuple(meta.get("image_size", image_size))
    else:
        print("[warning] meta.json not found; class names will be read from the test directory.")

    loader = MyDataLoader(img_size=image_size)
    x, y, class_names = loader.load_labeled_dir(args.test_dir, class_names=class_names)
    n_classes = len(class_names)
    print(f"Test samples: {len(x)}, classes: {n_classes}, class names: {class_names}")

    device = resolve_device(args.gpu)
    opt = Parameters(batchSize=args.batch_size, imageSize=image_size, ndf=48, nz=48, gpu=args.gpu)
    netF_sh = _netF_sh(opt)
    netC = _netC(opt, n_classes)
    load_state_dict_compatible(netF_sh, load_state_dict(checkpoint_dir / "F_sh.pt", device))
    load_state_dict_compatible(netC, load_state_dict(checkpoint_dir / "C.pt", device))
    netF_sh.to(device).eval()
    netC.to(device).eval()

    test_loader = DataLoader(
        TensorDataset(x, y),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    y_true, y_pred, y_prob = [], [], []
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            logits = netC(netF_sh(batch_x.to(device)))
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(logits, dim=1)
            y_true.extend(batch_y.numpy().tolist())
            y_pred.extend(preds.cpu().numpy().tolist())
            y_prob.extend(probs.cpu().numpy().tolist())

    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    labels = list(range(n_classes))

    accuracy = accuracy_score(y_true, y_pred)
    macro_precision = precision_score(y_true, y_pred, average="macro", zero_division=0)
    macro_recall = recall_score(y_true, y_pred, average="macro", zero_division=0)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    macro_roc_auc = roc_auc_score(
        y_true, y_prob, multi_class="ovr", average="macro", labels=labels
    )
    y_onehot = np.eye(n_classes, dtype=np.int64)[y_true]
    macro_pr_auc = average_precision_score(y_onehot, y_prob, average="macro")
    per_class_auc = {}
    for idx, name in enumerate(class_names):
        y_binary = (y_true == idx).astype(np.int64)
        per_class_auc[name] = {
            "roc_auc": float(roc_auc_score(y_binary, y_prob[:, idx])),
            "pr_auc": float(average_precision_score(y_binary, y_prob[:, idx])),
        }
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        digits=4,
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_pred, labels=labels)

    print("\n" + "=" * 60)
    print(f"Accuracy       : {accuracy:.4f}")
    print(f"Macro Precision: {macro_precision:.4f}")
    print(f"Macro Recall   : {macro_recall:.4f}")
    print(f"Macro F1       : {macro_f1:.4f}")
    print(f"Macro ROC-AUC  : {macro_roc_auc:.4f}")
    print(f"Macro PR-AUC   : {macro_pr_auc:.4f}")
    print("=" * 60)
    print("\nClassification report:")
    print(report_text)
    print("Confusion matrix (rows=true, cols=predicted):")
    print(matrix)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "checkpoint": str(checkpoint_dir),
        "test_dir": os.path.abspath(args.test_dir),
        "num_samples": int(len(y_true)),
        "class_names": class_names,
        "accuracy": float(accuracy),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "macro_roc_auc": float(macro_roc_auc),
        "macro_pr_auc": float(macro_pr_auc),
        "per_class": {name: report_dict[name] for name in class_names},
        "per_class_auc": per_class_auc,
        "confusion_matrix": matrix.tolist(),
    }
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    with open(output_dir / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(report_text)
        f.write("\nAUC summary (one-vs-rest)\n")
        f.write(f"Macro ROC-AUC: {macro_roc_auc:.4f}\n")
        f.write(f"Macro PR-AUC : {macro_pr_auc:.4f}\n")
        for name in class_names:
            f.write(
                f"{name:>10}: ROC-AUC={per_class_auc[name]['roc_auc']:.4f}, "
                f"PR-AUC={per_class_auc[name]['pr_auc']:.4f}\n"
            )

    fig, ax = plt.subplots(figsize=(max(5, n_classes), max(4, n_classes * 0.75)))
    im = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_xticks(np.arange(n_classes))
    ax.set_yticks(np.arange(n_classes))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Confusion Matrix")
    threshold = matrix.max() / 2.0 if matrix.size else 0.0
    for i in range(n_classes):
        for j in range(n_classes):
            ax.text(
                j,
                i,
                str(matrix[i, j]),
                ha="center",
                va="center",
                color="white" if matrix[i, j] > threshold else "black",
            )
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=200)
    plt.close(fig)

    print(f"\nSaved: {output_dir / 'metrics.json'}")
    print(f"Saved: {output_dir / 'confusion_matrix.png'}")


if __name__ == "__main__":
    main()
