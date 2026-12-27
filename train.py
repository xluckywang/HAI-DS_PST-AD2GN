#!/usr/bin/env python
# -*- coding: utf-8 -*-


from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from torch.utils.data import DataLoader, TensorDataset

from adafn.data import MyDataLoader
from adafn.trainer import Trainer
from adafn.utils import Parameters, set_seed

IMAGE_SIZE = (224, 224)
NDF = 48
NZ = 48
PRETRAINED_URL = (
    "https://github.com/SwinTransformer/storage/releases/download/v1.0.0/"
    "swin_tiny_patch4_window7_224.pth"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the Swin-Tiny shared/private domain-adaptation model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--source_dir", type=str, default="", help="Labelled source-domain image directory.")
    parser.add_argument("--target_dir", type=str, default="", help="Unlabelled target-domain image directory.")
    parser.add_argument("--val_dir", type=str, default="", help="Labelled validation image directory.")
    parser.add_argument(
        "--pretrained_path",
        type=str,
        default="pretrained/swin_tiny_patch4_window7_224.pth",
        help="ImageNet Swin-Tiny checkpoint; pass '' to train from scratch.",
    )
    parser.add_argument("--batch_size", type=int, required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--lr", type=float, required=True, help="Base learning rate.")
    parser.add_argument("--lrd", type=float, required=True, help="Learning-rate decay factor.")
    parser.add_argument("--beta1", type=float, required=True, help="Adam beta1.")
    parser.add_argument("--beta2", type=float, required=True, help="Adam beta2.")
    parser.add_argument("--g_lr_factor", type=float, required=True, help="Initial generator learning-rate multiplier relative to lr.")
    parser.add_argument("--earlystop_patience", type=int, required=True, help="Stop after this many epochs without validation improvement.")
    parser.add_argument("--gpu", type=int, default=0, help="GPU index; -1 for CPU.")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--gradient_checkpointing",
        dest="gradient_checkpointing",
        action="store_true",
        default=True,
        help="Trade compute for lower GPU memory (Swin gradient checkpointing).",
    )
    parser.add_argument(
        "--no_gradient_checkpointing",
        dest="gradient_checkpointing",
        action="store_false",
        help="Disable Swin gradient checkpointing.",
    )
    parser.add_argument("--gamma", "--adv_weight", dest="gamma", type=float, required=True, help="Adversarial loss weight.")
    parser.add_argument("--alpha", "--rec_weight", dest="alpha", type=float, required=True, help="Reconstruction loss weight.")
    parser.add_argument("--beta", "--ortho_weight", dest="beta", type=float, required=True, help="Orthogonality loss weight.")
    parser.add_argument("--delta", "--mmd_weight", dest="delta", type=float, required=True, help="Class-conditional MMD weight.")
    parser.add_argument("--output_dir", type=str, default="runs")
    parser.add_argument("--run_dir", type=str, default="", help="Explicit output directory.")
    parser.add_argument("--run_name", type=str, default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for name, value in (
        ("--source_dir", args.source_dir),
        ("--target_dir", args.target_dir),
        ("--val_dir", args.val_dir),
    ):
        if not value:
            raise SystemExit(f"error: {name} is required")

    set_seed(args.seed)

    pretrained_path = args.pretrained_path.strip()
    if pretrained_path and not os.path.isfile(pretrained_path):
        raise FileNotFoundError(
            f"Pretrained weights not found: {pretrained_path}\n"
            f"Download: {PRETRAINED_URL}\n"
            "or pass --pretrained_path '' to train from scratch."
        )

    source_dir = os.path.abspath(args.source_dir)
    target_dir = os.path.abspath(args.target_dir)
    val_dir = os.path.abspath(args.val_dir)
    for name, path in (("source", source_dir), ("target", target_dir), ("validation", val_dir)):
        if not os.path.isdir(path):
            raise FileNotFoundError(f"{name} directory not found: {path}")

    provider = MyDataLoader(img_size=IMAGE_SIZE)
    source_x, source_y, class_names = provider.load_labeled_dir(source_dir)
    target_x = provider.load_unlabeled_dir(target_dir)
    n_classes = len(class_names)
    val_x, val_y, _ = provider.load_labeled_dir(val_dir, class_names=class_names)
    print(f"Source: {tuple(source_x.shape)}, target: {tuple(target_x.shape)}, "
          f"validation: {tuple(val_x.shape)}, classes: {n_classes}, class names: {class_names}")

    opt = Parameters(
        batchSize=args.batch_size,
        imageSize=IMAGE_SIZE,
        ndf=NDF,
        nz=NZ,
        nepochs=args.epochs,
        lr=args.lr,
        lrd=args.lrd,
        beta1=args.beta1,
        beta2=args.beta2,
        gpu=args.gpu,
        earlystop_patience=args.earlystop_patience,
        adv_weight=args.gamma,
        rec_weight=args.alpha,
        ortho_weight=args.beta,
        mmd_weight=args.delta,
        g_lr_factor=args.g_lr_factor,
        pretrained_path=pretrained_path,
        seed=args.seed,
        use_checkpoint=args.gradient_checkpointing,
    )

    train_loader = DataLoader(
        TensorDataset(source_x, source_y),
        batch_size=opt.batchSize,
        shuffle=True,
        drop_last=True,
        num_workers=0,
    )
    target_train_loader = DataLoader(
        TensorDataset(target_x),
        batch_size=opt.batchSize,
        shuffle=True,
        drop_last=True,
        num_workers=0,
    )
    target_eval_loader = DataLoader(
        TensorDataset(val_x, val_y),
        batch_size=opt.batchSize,
        shuffle=False,
        num_workers=0,
    )

    if args.run_dir:
        run_dir = Path(args.run_dir)
    else:
        name = args.run_name or f"{Path(source_dir).name}_to_{Path(target_dir).name}"
        run_dir = Path(args.output_dir) / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}"
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "source_dir": source_dir,
        "target_dir": target_dir,
        "val_dir": val_dir,
        "pretrained_path": os.path.abspath(pretrained_path) if pretrained_path else "",
        "class_names": class_names,
        "num_classes": n_classes,
        "image_size": list(IMAGE_SIZE),
        "batch_size": opt.batchSize,
        "learning_rate": opt.lr,
        "lr_decay": opt.lrd,
        "adam_beta1": opt.beta1,
        "adam_beta2": opt.beta2,
        "g_lr_factor": opt.g_lr_factor,
        "optimizer": "Adam",
        "epochs": opt.nepochs,
        "earlystop_patience": opt.earlystop_patience,
        "seed": args.seed,
        "loss_weights": {
            "gamma": opt.gamma,
            "alpha": opt.alpha_rec,
            "beta": opt.beta_ortho,
            "delta": opt.delta_mmd,
        },
        "checkpoint_dir": os.path.abspath(checkpoint_dir),
    }
    with open(run_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
    with open(checkpoint_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "class_names": class_names,
                "num_classes": n_classes,
                "image_size": list(IMAGE_SIZE),
                "normalization": "imagenet",
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print("\n" + "=" * 70)
    print("Training configuration")
    print("=" * 70)
    print(f"Image size : {IMAGE_SIZE[0]}x{IMAGE_SIZE[1]}")
    print(f"Batch size : {opt.batchSize}")
    print(f"Learning rate: {opt.lr}")
    print(f"LR decay   : {opt.lrd}")
    print(f"G init lr  : {opt.lr * opt.g_lr_factor} ({opt.g_lr_factor}x main lr, first update only; then main decay schedule)")
    print(f"Optimizer  : Adam (beta1={opt.beta1}, beta2={opt.beta2})")
    print(f"Epochs     : {opt.nepochs}")
    print(f"Early stop : patience {opt.earlystop_patience} (best checkpoint on validation accuracy)")
    print(f"Grad ckpt  : {args.gradient_checkpointing}")
    print(f"Run dir    : {run_dir}")
    print("=" * 70)

    trainer = Trainer(
        train_loader,
        target_train_loader,
        target_eval_loader,
        opt=opt,
        nclasses=n_classes,
        model_saving_path=str(checkpoint_dir),
        if_init=True,
    )
    history = trainer.train(n_epochs=opt.nepochs)
    history_path = run_dir / "best_metrics.json"
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

    print("\nTraining finished.")
    print(f"Best checkpoint (val acc {history['best_val_acc']:.4f}, epoch {history['best_epoch']}): {checkpoint_dir}")
    print(f"Best metrics: {history_path}")
    print(f"Test with: python test.py --checkpoint {checkpoint_dir} --test_dir <TEST_DIR>")


if __name__ == "__main__":
    main()
