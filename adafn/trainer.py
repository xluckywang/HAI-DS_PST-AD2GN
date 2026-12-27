"""Training loop for shared/private Swin-Tiny domain adaptation.

Target training images are loaded without labels; no target labels are used in
the losses or gradient updates.  Each mini-batch performs three optimisation steps:

1. update the discriminator ``D`` on detached features;
2. update the generator ``G``;
3. update the main networks ``F_sh``, ``F_pr``, ``C`` and ``Dec`` with the
   classification, adversarial, reconstruction, orthogonality and MMD losses.

After every epoch the model is evaluated on a validation set; the best
validation checkpoint is kept and training stops early when validation
accuracy does not improve for ``earlystop_patience`` epochs.  Learning rates
decay as ``base_lr / (1 + iteration * lrd)``.  The generator optimizer starts
at ``lr * g_lr_factor`` for its first update and then follows the same decay
schedule as the main optimizer.
"""

from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, classification_report
from tqdm import tqdm

from . import utils
from .losses import categorical_mmd_loss
from .models import ReverseLayerF, build_models


class Trainer:
    """Optimise the six network components on paired source/target batches."""

    def __init__(
        self,
        train_loader,
        target_train_loader,
        target_eval_loader,
        opt,
        nclasses: int,
        model_saving_path: str,
        if_init: bool = True,
    ):
        self.opt = opt
        self.nclasses = nclasses
        self.device = torch.device(
            "cuda" if opt.gpu >= 0 and torch.cuda.is_available() else "cpu"
        )
        self.models = build_models(opt, nclasses)
        self.netF_sh = self.models["F_sh"]
        self.netF_pr = self.models["F_pr"]
        self.netC = self.models["C"]
        self.netDec = self.models["Dec"]
        self.netD = self.models["D"]
        self.netG = self.models["G"]

        if if_init:
            for name, model in self.models.items():
                if name in {"F_sh", "F_pr"}:
                    continue  # Swin-Tiny backbone: pretrained or default init
                model.apply(utils.weights_init)
        for model in self.models.values():
            model.to(self.device)

        self._print_model_info()

        self.criterion_c = nn.CrossEntropyLoss()
        self.criterion_s = nn.BCELoss()
        self.criterion_rec = nn.MSELoss()

        main_params = (
            list(self.netF_sh.parameters())
            + list(self.netF_pr.parameters())
            + list(self.netC.parameters())
            + list(self.netDec.parameters())
        )
        betas = (self.opt.beta1, self.opt.beta2)
        # 学习率设置：主网络与 D 使用 lr；G 首次更新使用 lr × g_lr_factor；
        # 之后 G 与主网络按同一公式衰减。
        self.optimizer_main = optim.Adam(main_params, lr=self.opt.lr, betas=betas, foreach=False)
        self.optimizerD = optim.Adam(
            self.netD.parameters(), lr=self.opt.lr, betas=betas, foreach=False
        )
        self.optimizerG = optim.Adam(
            self.netG.parameters(), lr=self.opt.lr * self.opt.g_lr_factor, betas=betas, foreach=False
        )

        self.train_loader = train_loader
        self.target_train_loader = target_train_loader
        self.target_eval_loader = target_eval_loader
        self.model_saving_path = model_saving_path

    @staticmethod
    def _set_requires_grad(module: nn.Module, requires_grad: bool) -> None:
        for param in module.parameters():
            param.requires_grad_(requires_grad)

    def _print_model_info(self) -> None:
        def count_parameters(model: nn.Module) -> int:
            return sum(p.numel() for p in model.parameters() if p.requires_grad)

        print("\n" + "=" * 50)
        print("Model parameters:")
        print("=" * 50)
        total = 0
        for name, model in self.models.items():
            params = count_parameters(model)
            total += params
            print(f"{name:6}: {params:,}")
        print(f"{'Total':6}: {total:,}")
        print("=" * 50)

    def train(self, n_epochs: int) -> dict:
        if len(self.train_loader) == 0 or len(self.target_train_loader) == 0:
            raise ValueError(
                "Empty training loader: batch size is larger than the dataset "
                "or a directory contains too few images."
            )
        if len(self.target_eval_loader) == 0:
            raise ValueError("Empty validation loader.")

        print(
            f"\nStart training: max {n_epochs} epochs, batch size {self.opt.batchSize}, "
            f"main lr {self.opt.lr}, initial G lr {self.opt.lr * self.opt.g_lr_factor}, "
            f"lr decay {self.opt.lrd}, early-stop patience {self.opt.earlystop_patience}, "
            f"device {self.device}"
        )

        best_val_acc = -1.0
        best_val_f1 = 0.0
        best_epoch = 0
        bad_epochs = 0
        curr_iter = 0
        last_epoch = 0
        early_stopped = False

        for epoch in range(1, n_epochs + 1):
            last_epoch = epoch
            curr_iter, stats = self.train_one_epoch(epoch, n_epochs, curr_iter)
            val_acc, val_f1 = self.evaluate(epoch)

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_val_f1 = val_f1
                best_epoch = epoch
                bad_epochs = 0
                self.save_models(self.model_saving_path)
                print(f"  -> New best checkpoint (val acc={val_acc:.4f}, epoch {epoch})")
            else:
                bad_epochs += 1
                print(
                    f"  -> No improvement ({bad_epochs}/{self.opt.earlystop_patience}); "
                    f"best val acc={best_val_acc:.4f} at epoch {best_epoch}"
                )
                if bad_epochs >= self.opt.earlystop_patience:
                    early_stopped = True
                    print(f"Early stopping at epoch {epoch}.")
                    break

        print(
            f"Training finished. Best validation accuracy: {best_val_acc:.4f} "
            f"(macro-F1 {best_val_f1:.4f}) at epoch {best_epoch}."
        )
        return {
            "best_val_acc": float(best_val_acc),
            "best_val_f1": float(best_val_f1),
            "best_epoch": int(best_epoch),
            "stopped_epoch": int(last_epoch),
            "early_stopped": bool(early_stopped),
            "iterations": int(curr_iter),
        }

    def train_one_epoch(self, epoch: int, n_epochs: int, curr_iter: int):
        for model in self.models.values():
            model.train()

        loop = tqdm(
            zip(self.train_loader, self.target_train_loader),
            total=min(len(self.train_loader), len(self.target_train_loader)),
            desc=f"Epoch [{epoch}/{n_epochs}]",
        )
        sums = {key: 0.0 for key in ("total", "cls", "adv", "rec", "ortho", "mmd", "D", "G")}
        count = 0

        for (x_s, y_s), (x_t,) in loop:
            x_s = x_s.to(self.device)
            y_s = y_s.to(self.device)
            x_t = x_t.to(self.device)
            y_s_onehot = torch.nn.functional.one_hot(y_s, self.nclasses).float()

            loss_d = self._train_discriminator(x_s, x_t, y_s_onehot)
            loss_g = self._train_generator(x_s, y_s, y_s_onehot)
            losses = self._train_main_networks(x_s, x_t, y_s, y_s_onehot, epoch, n_epochs)

            if self.opt.lrd and self.opt.lrd > 0:
                self.optimizer_main = utils.exp_lr_scheduler(
                    self.optimizer_main, self.opt.lr, self.opt.lrd, curr_iter
                )
                self.optimizerD = utils.exp_lr_scheduler(
                    self.optimizerD, self.opt.lr, self.opt.lrd, curr_iter
                )
                self.optimizerG = utils.exp_lr_scheduler(
                    # g_lr_factor applies only to G's first update; afterwards
                    # G follows the main learning-rate decay schedule.
                    self.optimizerG, self.opt.lr, self.opt.lrd, curr_iter
                )

            sums["D"] += loss_d.item()
            sums["G"] += loss_g.item()
            for key, value in losses.items():
                sums[key] += value.item()
            curr_iter += 1
            count += 1
            loop.set_postfix(
                loss=f"{losses['total'].item():.3f}",
                cls=f"{losses['cls'].item():.3f}",
                adv=f"{losses['adv'].item():.3f}",
            )

        stats = {key: value / max(count, 1) for key, value in sums.items()}
        print(
            f"Epoch [{epoch:03d}/{n_epochs}] "
            f"total={stats['total']:.4f} cls={stats['cls']:.4f} adv={stats['adv']:.4f} "
            f"rec={stats['rec']:.4f} ortho={stats['ortho']:.4f} mmd={stats['mmd']:.4f} "
            f"D={stats['D']:.4f} G={stats['G']:.4f} "
            f"lr={self.optimizer_main.param_groups[0]['lr']:.6g} "
            f"g_lr={self.optimizerG.param_groups[0]['lr']:.6g}"
        )
        return curr_iter, stats

    @torch.no_grad()
    def evaluate(self, epoch: int) -> tuple[float, float]:
        """Evaluate ``C(F_sh(x))`` on the validation set."""

        for model in self.models.values():
            model.eval()
        preds, labels = [], []
        for x, y in self.target_eval_loader:
            x = x.to(self.device)
            logits = self.netC(self.netF_sh(x))
            preds.extend(torch.argmax(logits, dim=1).cpu().numpy().tolist())
            labels.extend(y.numpy().tolist())

        acc = accuracy_score(labels, preds)
        report = classification_report(labels, preds, output_dict=True, zero_division=0)
        f1 = float(report["macro avg"]["f1-score"])
        print(f"Epoch [{epoch:03d}] validation: Acc={acc:.4f}, Macro-F1={f1:.4f}")
        return float(acc), f1

    def _train_discriminator(self, x_s, x_t, y_s_onehot):
        """Update D on source, target and generated domain predictions."""

        self.optimizerD.zero_grad()
        with torch.no_grad():
            f_sh_s = self.netF_sh(x_s)
            f_sh_t = self.netF_sh(x_t)
            x_fake = self.netG(f_sh_s, y_s_onehot)
            f_sh_fake = self.netF_sh(x_fake)

        pred_s, _ = self.netD(f_sh_s)
        pred_t, _ = self.netD(f_sh_t)
        loss = self.criterion_s(pred_s, torch.ones_like(pred_s))
        loss = loss + self.criterion_s(pred_t, torch.zeros_like(pred_t))

        pred_fake, _ = self.netD(f_sh_fake)
        loss = loss + self.criterion_s(pred_fake, torch.zeros_like(pred_fake))

        loss.backward()
        self.optimizerD.step()
        return loss

    def _train_generator(self, x_s, y_s, y_s_onehot):
        """Update G so generated images are treated as source and classified correctly."""

        self.optimizerG.zero_grad()
        with torch.no_grad():
            f_sh_s = self.netF_sh(x_s)
        self._set_requires_grad(self.netF_sh, False)
        self._set_requires_grad(self.netD, False)
        try:
            x_fake = self.netG(f_sh_s, y_s_onehot)
            f_sh_fake = self.netF_sh(x_fake)

            pred_adv, pred_cls = self.netD(f_sh_fake)
            loss_adv = self.criterion_s(pred_adv, torch.ones_like(pred_adv))
            loss_cls = self.criterion_c(pred_cls, y_s)

            loss = loss_adv + loss_cls
            loss.backward()
            self.optimizerG.step()
        finally:
            self._set_requires_grad(self.netF_sh, True)
            self._set_requires_grad(self.netD, True)
        return loss

    def _train_main_networks(self, x_s, x_t, y_s, y_s_onehot, epoch, n_epochs):
        """Update F_sh, F_pr, C and Dec with all five losses."""

        self.optimizer_main.zero_grad()
        self._set_requires_grad(self.netG, False)
        self._set_requires_grad(self.netD, False)
        try:
            return self._main_step(x_s, x_t, y_s, y_s_onehot, epoch, n_epochs)
        finally:
            self._set_requires_grad(self.netG, True)
            self._set_requires_grad(self.netD, True)

    def _main_step(self, x_s, x_t, y_s, y_s_onehot, epoch, n_epochs):

        alpha = 2.0 / (1.0 + np.exp(-10.0 * float(epoch) / n_epochs)) - 1.0
        f_sh_s = self.netF_sh(x_s)
        f_pr_s = self.netF_pr(x_s)
        f_sh_t = self.netF_sh(x_t)

        # 1. Source classification.
        loss_cls = self.criterion_c(self.netC(f_sh_s), y_s)
        total_loss = loss_cls

        # 2. Adversarial loss with gradient reversal on target features.
        f_sh_t_adv = ReverseLayerF.apply(f_sh_t, alpha)
        pred_t_adv, _ = self.netD(f_sh_t_adv)
        loss_adv = self.criterion_s(pred_t_adv, torch.ones_like(pred_t_adv))

        x_fake = self.netG(f_sh_s, y_s_onehot)
        f_sh_fake = self.netF_sh(x_fake)
        pred_fake_adv, pred_fake_cls = self.netD(f_sh_fake)
        loss_adv = loss_adv + self.criterion_s(
            pred_fake_adv, torch.ones_like(pred_fake_adv)
        )
        loss_adv = loss_adv + self.criterion_c(pred_fake_cls, y_s)
        total_loss = total_loss + self.opt.gamma * loss_adv

        # 3. Reconstruction.
        loss_rec = self.criterion_rec(self.netDec(f_sh_s, f_pr_s), x_s)
        total_loss = total_loss + self.opt.alpha_rec * loss_rec

        # 4. Orthogonality between shared and private features.
        loss_ortho = torch.mean(
            torch.bmm(f_sh_s.unsqueeze(1), f_pr_s.unsqueeze(2)).squeeze() ** 2
        )
        total_loss = total_loss + self.opt.beta_ortho * loss_ortho

        # 5. Class-conditional MMD with target pseudo-labels.
        with torch.no_grad():
            pseudo_labels = torch.argmax(self.netC(f_sh_t), dim=1)
        loss_mmd = categorical_mmd_loss(
            f_sh_s, f_sh_t, y_s, pseudo_labels, self.nclasses, self.device
        )
        total_loss = total_loss + self.opt.delta_mmd * loss_mmd

        total_loss.backward()
        self.optimizer_main.step()
        return {
            "total": total_loss,
            "cls": loss_cls,
            "adv": loss_adv,
            "rec": loss_rec,
            "ortho": loss_ortho,
            "mmd": loss_mmd,
        }

    def save_models(self, path: str) -> None:
        """Save the state dict of every component to ``path``."""

        os.makedirs(path, exist_ok=True)
        for name, model in self.models.items():
            torch.save(model.state_dict(), os.path.join(path, f"{name}.pt"))
        print(f"Models saved to {path}")
