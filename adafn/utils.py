"""Training configuration, seeding and weight initialisation."""

from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn as nn
from torch.nn import init


class Parameters:
    """Hyper-parameters shared by the model, trainer and inference code.

    Training hyper-parameters are supplied explicitly by the caller
    (``train.py`` requires them on the command line).  Only architectural and
    runtime options keep defaults here.
    """

    def __init__(
        self,
        batchSize: int,
        imageSize: tuple[int, int],
        ndf: int = 48,
        nz: int = 48,
        nepochs: int | None = None,
        lr: float | None = None,
        lrd: float | None = None,
        beta1: float | None = None,
        beta2: float | None = None,
        gpu: int = 0,
        earlystop_patience: int | None = None,
        adv_weight: float | None = None,
        rec_weight: float | None = None,
        ortho_weight: float | None = None,
        mmd_weight: float | None = None,
        g_lr_factor: float | None = None,
        pretrained_path: str = "",
        seed: int | None = None,
        use_checkpoint: bool = False,
    ) -> None:
        self.batchSize = batchSize
        self.imageSize = imageSize
        self.ndf = ndf
        self.nz = nz
        self.nepochs = nepochs
        self.lr = lr
        self.lrd = lrd
        self.beta1 = beta1
        self.beta2 = beta2
        self.gpu = gpu
        self.earlystop_patience = earlystop_patience
        self.gamma = adv_weight       # adversarial loss weight
        self.alpha_rec = rec_weight   # reconstruction loss weight
        self.beta_ortho = ortho_weight  # orthogonality loss weight
        self.delta_mmd = mmd_weight   # class-conditional MMD weight
        self.g_lr_factor = g_lr_factor
        self.pretrained_path = pretrained_path
        self.seed = seed
        self.use_checkpoint = use_checkpoint


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch random number generators."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def exp_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    init_lr: float,
    lrd: float,
    nevals: int,
) -> torch.optim.Optimizer:
    """Exponential learning-rate decay: ``lr = init_lr / (1 + nevals * lrd)``."""

    lr = init_lr / (1 + nevals * lrd)
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr
    return optimizer


def load_state_dict_compatible(model: nn.Module, state_dict: dict) -> None:
    """Load a state dict, ignoring unused ``feature.*`` and ``emb.*`` keys.

    Checkpoints may contain ``feature.*`` / ``emb.*`` tensors that are not part
    of the current model.  Those keys are skipped; all other missing or
    unexpected keys raise an error.
    """

    clean = {}
    ignored_unused = []
    unknown = []
    model_keys = set(model.state_dict().keys())
    for key, value in state_dict.items():
        key = key[len("module."):] if key.startswith("module.") else key
        if key in model_keys:
            clean[key] = value
        elif key.startswith(("feature.", "emb.")):
            ignored_unused.append(key)
        else:
            unknown.append(key)

    if unknown:
        raise RuntimeError(f"Unexpected checkpoint keys: {unknown[:5]}")
    missing, unexpected = model.load_state_dict(clean, strict=False)
    if missing:
        raise RuntimeError(f"Missing checkpoint keys: {missing[:5]}")
    if unexpected:
        raise RuntimeError(f"Unexpected checkpoint keys: {unexpected[:5]}")
    if ignored_unused:
        print(f"[checkpoint] ignored {len(ignored_unused)} unused tensors")


def weights_init(m: nn.Module) -> None:
    """DCGAN-style initialisation for the non-backbone modules."""

    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        init.normal_(m.weight.data, 0.0, 0.02)
        if m.bias is not None:
            init.constant_(m.bias.data, 0.0)
    elif isinstance(m, nn.BatchNorm2d):
        init.normal_(m.weight.data, 1.0, 0.02)
        if m.bias is not None:
            init.constant_(m.bias.data, 0.0)
    elif isinstance(m, nn.Linear):
        init.normal_(m.weight.data, 0.0, 0.1)
        if m.bias is not None:
            init.constant_(m.bias.data, 0.0)
