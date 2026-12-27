"""Multi-kernel Gaussian MMD and class-conditional MMD."""

from __future__ import annotations

import torch


def gaussian_kernel(
    source: torch.Tensor,
    target: torch.Tensor,
    device: torch.device,
    kernel_mul: float = 2.0,
    kernel_num: int = 5,
    fix_sigma: float | None = None,
) -> torch.Tensor:
    """Sum of ``kernel_num`` Gaussian kernels over the concatenated batch."""

    n_samples = int(source.size(0)) + int(target.size(0))
    total = torch.cat([source, target], dim=0)
    total0 = total.unsqueeze(0).expand(total.size(0), total.size(0), total.size(1))
    total1 = total.unsqueeze(1).expand(total.size(0), total.size(0), total.size(1))
    l2_distance_sq = ((total0 - total1) ** 2).sum(2)

    if fix_sigma:
        bandwidth = fix_sigma
    else:
        if n_samples > 1:
            bandwidth = torch.sum(l2_distance_sq.data) / (n_samples ** 2 - n_samples)
        else:
            bandwidth = torch.tensor(1.0, device=device)
    bandwidth = bandwidth / (kernel_mul ** (kernel_num // 2))
    bandwidth = bandwidth.to(device)
    bandwidth_list = [bandwidth * (kernel_mul ** i) for i in range(kernel_num)]
    kernel_val = [torch.exp(-l2_distance_sq / band) for band in bandwidth_list]
    return sum(kernel_val) / len(kernel_val)


def mmd_loss(
    source: torch.Tensor,
    target: torch.Tensor,
    device: torch.device,
    kernel_mul: float = 2.0,
    kernel_num: int = 5,
    fix_sigma: float | None = None,
) -> torch.Tensor:
    """Biased multi-kernel MMD estimate."""

    batch_size_source = int(source.size(0))
    kernels = gaussian_kernel(source, target, device, kernel_mul, kernel_num, fix_sigma)
    xx = kernels[:batch_size_source, :batch_size_source]
    yy = kernels[batch_size_source:, batch_size_source:]
    xy = kernels[:batch_size_source, batch_size_source:]
    return torch.mean(xx) + torch.mean(yy) - 2 * torch.mean(xy)


def categorical_mmd_loss(
    source_features: torch.Tensor,
    target_features: torch.Tensor,
    source_labels: torch.Tensor,
    target_pseudo_labels: torch.Tensor,
    num_classes: int,
    device: torch.device,
) -> torch.Tensor:
    """Sum of class-conditional MMDs over classes with enough samples in both domains."""

    total_loss = torch.tensor(0.0, device=device)
    for k in range(num_classes):
        source_k = source_features[source_labels == k]
        target_k = target_features[target_pseudo_labels == k]
        if source_k.size(0) > 1 and target_k.size(0) > 1:
            total_loss = total_loss + mmd_loss(source_k, target_k, device=device)
    return total_loss
