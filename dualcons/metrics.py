"""Evaluation metrics (PyTorch tensors in, NumPy out). Mirrors dualcons_np/metrics.py."""
import numpy as np
import torch

from . import losses as L
from .attacks import topk_mask

EPS = 1e-8


def _np(t):
    return t.detach().cpu().numpy()


def ssim(a, b, win=5, sigma=1.0):
    return _np(L.ssim(a, b, win, sigma))


def msssim(a, b, win=5, sigma=1.0, scales=2):
    return _np(L.msssim(a, b, win, sigma, scales))


def w1(a, b):
    pa = a / (a.sum(dim=(1, 2, 3), keepdim=True) + EPS)
    pb = b / (b.sum(dim=(1, 2, 3), keepdim=True) + EPS)
    return _np(L.w1_axes(pa, pb))


def l2(a, b):
    return _np((a - b).pow(2).sum(dim=(1, 2, 3)).sqrt())


def topk_intersection(a, b, k):
    return _np((topk_mask(a, k) & topk_mask(b, k)).flatten(1).sum(1).double() / k)


def _rank(a):
    return a.argsort(1).argsort(1).double()


def spearman(a, b):
    ra, rb = _rank(a.flatten(1)), _rank(b.flatten(1))
    ra, rb = ra - ra.mean(1, keepdim=True), rb - rb.mean(1, keepdim=True)
    return _np((ra * rb).sum(1) / ((ra ** 2).sum(1) * (rb ** 2).sum(1)).sqrt().clamp_min(EPS))


def center_of_mass(a):
    B, _, H, W = a.shape
    p = a / (a.sum(dim=(1, 2, 3), keepdim=True) + EPS)
    ii = torch.arange(H, device=a.device, dtype=a.dtype).view(1, H, 1)
    jj = torch.arange(W, device=a.device, dtype=a.dtype).view(1, 1, W)
    return torch.stack([(p[:, 0] * ii).sum((1, 2)), (p[:, 0] * jj).sum((1, 2))], dim=1)


def center_shift(a, b):
    return _np((center_of_mass(a) - center_of_mass(b)).norm(dim=1))


@torch.no_grad()
def del_ins_curves(model, x, y, phi, steps=14):
    """Deletion / insertion curves (black baseline): class probability while removing / adding
    pixels by decreasing importance. Returns two arrays (steps+1, B)."""
    B = x.shape[0]
    n = x[0].numel() // x.shape[1]  # pixels per channel (mask is shared across channels)
    order = phi.flatten(1).argsort(1, descending=True)
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(n, device=x.device).expand(B, n).contiguous())
    rank = rank.view(B, 1, *x.shape[2:])
    dele, ins = [], []
    ar = torch.arange(B, device=x.device)
    for t in range(steps + 1):
        cut = int(round(t * n / steps))
        pd = torch.softmax(model(x * (rank >= cut)), 1)[ar, y]
        pi = torch.softmax(model(x * (rank < cut)), 1)[ar, y]
        dele.append(_np(pd)); ins.append(_np(pi))
    return np.array(dele), np.array(ins)


def auc(curve):
    T = curve.shape[0] - 1
    return np.trapz(curve, dx=1.0 / T, axis=0) if not hasattr(np, "trapezoid") else np.trapezoid(curve, dx=1.0 / T, axis=0)
