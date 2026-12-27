"""Network components: Swin-Tiny encoders, classifier, decoder, discriminator and generator."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from torch.autograd import Function

from .swin import swin_tiny_patch4_window7_224


def _load_pretrained_backbone(backbone: nn.Module, pretrained_path: str) -> None:
    """Load ImageNet Swin-Tiny weights into ``backbone``.

    The checkpoint may be a raw state dict or a dict containing ``"model"`` or
    ``"state_dict"``.  Non-matching keys (e.g. cached attention masks) are
    ignored; the classification head is replaced by the caller afterwards.
    """

    try:
        checkpoint = torch.load(pretrained_path, map_location="cpu", weights_only=True)
    except Exception:
        checkpoint = torch.load(pretrained_path, map_location="cpu")

    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    elif isinstance(checkpoint, dict) and "model" in checkpoint:
        state_dict = checkpoint["model"]
    else:
        state_dict = checkpoint
    if not isinstance(state_dict, dict):
        raise ValueError(f"Unsupported checkpoint format in {pretrained_path!r}")

    cleaned = {}
    for key, value in state_dict.items():
        if key.startswith("module."):
            key = key[len("module."):]
        if key.startswith("model."):
            key = key[len("model."):]
        cleaned[key] = value

    model_state = backbone.state_dict()
    compatible = {
        key: value
        for key, value in cleaned.items()
        if key in model_state and model_state[key].shape == value.shape
    }
    ignored = sorted(set(cleaned) - set(compatible))
    backbone.load_state_dict(compatible, strict=False)
    print(
        f"[backbone] loaded ImageNet weights from {pretrained_path} "
        f"(matched={len(compatible)}, ignored={len(ignored)})"
    )


def _create_backbone(
    out_dim: int,
    pretrained_path: Optional[str] = None,
    use_checkpoint: bool = False,
) -> nn.Module:
    """Create a Swin-Tiny backbone with an ``out_dim``-dimensional output."""

    backbone = swin_tiny_patch4_window7_224(
        num_classes=1000,
        use_checkpoint=use_checkpoint,
    )
    if pretrained_path:
        _load_pretrained_backbone(backbone, pretrained_path)
    backbone.head = nn.Linear(backbone.head.in_features, out_dim)
    return backbone


class ReverseLayerF(Function):
    """Gradient reversal layer for adversarial domain alignment."""

    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        output = grad_output.neg() * ctx.alpha
        return output, None


class _netF_base(nn.Module):
    """Swin-Tiny feature encoder producing a 48-D embedding."""

    def __init__(self, opt):
        super().__init__()
        self.ndf = opt.ndf
        self.net = _create_backbone(
            out_dim=self.ndf,
            pretrained_path=getattr(opt, "pretrained_path", None),
            use_checkpoint=getattr(opt, "use_checkpoint", False),
        )

    def forward(self, x):
        return self.net(x)


class _netF_sh(_netF_base):
    """Shared encoder; supports gradient reversal during adversarial training."""

    def __init__(self, opt):
        super().__init__(opt)

    def forward(self, x, reverse_grad: bool = False, alpha: float = 0.0):
        output = super().forward(x)
        if reverse_grad:
            output = ReverseLayerF.apply(output, alpha)
        return output


class _netF_pr(_netF_base):
    """Private encoder used for reconstruction and orthogonality constraints."""

    def __init__(self, opt):
        super().__init__(opt)

    def forward(self, x):
        return super().forward(x)


class UpsampleConvBlock(nn.Module):
    """Upsample + 3x3 convolution block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        upsample_mode: str = "bilinear",
        activation: nn.Module = nn.ReLU(True),
    ):
        super().__init__()
        self.block = nn.Sequential(
            nn.Upsample(scale_factor=2, mode=upsample_mode, align_corners=False),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            activation,
        )

    def forward(self, x):
        return self.block(x)


class _netDec(nn.Module):
    """Reconstruct an image from concatenated shared and private features."""

    def __init__(self, opt):
        super().__init__()
        self.opt = opt
        self.ndf = opt.ndf
        start_channels = 256
        start_size = 7  # 7 * 2^5 = 224
        self.fc = nn.Linear(2 * self.ndf, start_channels * start_size * start_size)
        self.deconv_layers = nn.Sequential(
            UpsampleConvBlock(start_channels, 128),
            UpsampleConvBlock(128, 64),
            UpsampleConvBlock(64, 32),
            UpsampleConvBlock(32, 32),
            UpsampleConvBlock(32, 3, activation=nn.Tanh()),
        )
        self.start_channels = start_channels
        self.start_size = start_size

    def forward(self, f_sh, f_pr):
        x = torch.cat((f_sh, f_pr), dim=1)
        x = self.fc(x)
        x = x.view(-1, self.start_channels, self.start_size, self.start_size)
        return self.deconv_layers(x)


class _netG(nn.Module):
    """Conditional generator: shared feature + class one-hot + noise -> image."""

    def __init__(self, opt, nclasses: int):
        super().__init__()
        self.opt = opt
        self.nclasses = nclasses
        input_dim = opt.ndf + nclasses + opt.nz
        start_channels = 256
        start_size = 7
        self.fc = nn.Linear(input_dim, start_channels * start_size * start_size)
        self.deconv_layers = nn.Sequential(
            UpsampleConvBlock(start_channels, 128),
            UpsampleConvBlock(128, 64),
            UpsampleConvBlock(64, 32),
            UpsampleConvBlock(32, 32),
            UpsampleConvBlock(32, 3, activation=nn.Tanh()),
        )
        self.start_channels = start_channels
        self.start_size = start_size

    def forward(self, f_sh, class_one_hot):
        batch_size = f_sh.size(0)
        noise = torch.randn(batch_size, self.opt.nz, device=f_sh.device)
        gen_input = torch.cat((f_sh, class_one_hot, noise), dim=1)
        output = self.fc(gen_input)
        output = output.view(batch_size, self.start_channels, self.start_size, self.start_size)
        return self.deconv_layers(output)


class _netD(nn.Module):
    """Domain discriminator with an auxiliary class head."""

    def __init__(self, opt, nclasses: int):
        super().__init__()
        self.ndf = opt.ndf
        self.domain_classifier = nn.Sequential(
            nn.Linear(self.ndf, 100), nn.ReLU(), nn.Linear(100, 1), nn.Sigmoid()
        )
        self.class_classifier = nn.Linear(self.ndf, nclasses)

    def forward(self, f_emb, reverse_grad: bool = False, alpha: float = 0.0):
        if reverse_grad:
            f_emb = ReverseLayerF.apply(f_emb, alpha)
        return self.domain_classifier(f_emb), self.class_classifier(f_emb)


class _netC(nn.Module):
    """Linear classifier on shared features."""

    def __init__(self, opt, nclasses: int):
        super().__init__()
        self.ndf = opt.ndf
        self.main = nn.Linear(self.ndf, nclasses)

    def forward(self, x):
        return self.main(x)


def build_models(opt, nclasses: int) -> dict[str, nn.Module]:
    """Instantiate the six trainable components."""

    return {
        "F_sh": _netF_sh(opt),
        "F_pr": _netF_pr(opt),
        "C": _netC(opt, nclasses),
        "Dec": _netDec(opt),
        "D": _netD(opt, nclasses),
        "G": _netG(opt, nclasses),
    }
