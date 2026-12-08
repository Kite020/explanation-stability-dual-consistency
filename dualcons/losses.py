"""Losses (PyTorch). Mirrors dualcons_np/losses.py number-for-number (see tests/test_parity.py).

L_SAC(Phi, Phi') = (1 - MS-SSIM(Phi, Phi')) + gamma * W1(p, p')   (Structural Attribution Consistency)
L_Curv           = E || (g(x + h v) - g(x)) / h ||^2              (Hessian-spectral penalty, v = dominant direction)
"""
import torch
import torch.nn.functional as F

from .explainers import raw_grad

MS_WEIGHTS_5 = (0.0448, 0.2856, 0.3001, 0.2363, 0.1333)


def ce(logits, y):
    return F.cross_entropy(logits, y, reduction="none")


def kl_clean_adv(l_clean, l_adv):
    lc, la = F.log_softmax(l_clean, 1), F.log_softmax(l_adv, 1)
    return (lc.exp() * (lc - la)).sum(1)


def gaussian_kernel_1d(win, sigma, dtype=torch.float32, device="cpu"):
    r = torch.arange(win, dtype=torch.float64) - (win - 1) / 2.0
    k = torch.exp(-(r ** 2) / (2.0 * sigma ** 2))
    return (k / k.sum()).to(dtype=dtype, device=device)


def filt_valid(a, k):
    """separable 'valid' filtering of the last two axes of `a` with 1-D kernel k."""
    shp = a.shape
    x = a.reshape(-1, 1, shp[-2], shp[-1])
    x = F.conv2d(x, k.view(1, 1, 1, -1))
    x = F.conv2d(x, k.view(1, 1, -1, 1))
    return x.reshape(*shp[:-2], x.shape[-2], x.shape[-1])


def _ssim_cs(a, b, k, L=1.0):
    C1, C2 = (0.01 * L) ** 2, (0.03 * L) ** 2
    f = filt_valid(torch.stack([a, b, a * a, b * b, a * b]), k)
    mu_a, mu_b = f[0], f[1]
    va, vb, cov = f[2] - mu_a * mu_a, f[3] - mu_b * mu_b, f[4] - mu_a * mu_b
    cs = (2.0 * cov + C2) / (va + vb + C2)
    lum = (2.0 * mu_a * mu_b + C1) / (mu_a * mu_a + mu_b * mu_b + C1)
    return lum * cs, cs


def ssim(a, b, win=5, sigma=1.0, L=1.0):
    k = gaussian_kernel_1d(win, sigma, a.dtype, a.device)
    s, _ = _ssim_cs(a, b, k, L)
    return s.mean(dim=(1, 2, 3))


def ms_weights(scales):
    w = torch.tensor(MS_WEIGHTS_5[:scales], dtype=torch.float64)
    return [float(x) for x in (w / w.sum())]


def msssim(a, b, win=5, sigma=1.0, scales=2, L=1.0, eps=1e-3):
    k = gaussian_kernel_1d(win, sigma, a.dtype, a.device)
    ws = ms_weights(scales)
    out = 1.0
    for s in range(scales):
        smap, cs = _ssim_cs(a, b, k, L)
        v = (cs if s < scales - 1 else smap).mean(dim=(1, 2, 3))
        out = out * ((F.relu(v) + eps) / (1.0 + eps)) ** ws[s]
        if s < scales - 1:
            a, b = F.avg_pool2d(a, 2), F.avg_pool2d(b, 2)
    return out


def w1_axes(pa, pb):
    """sliced 1-Wasserstein (mean of the exact 1-D W1 along the two image axes), sum-normalised maps."""
    H, W = pa.shape[2], pa.shape[3]
    ra, rb = pa.sum(3), pb.sum(3)
    ca, cb = pa.sum(2), pb.sum(2)
    w_r = (ra.cumsum(2) - rb.cumsum(2)).abs().sum(2) / H
    w_c = (ca.cumsum(2) - cb.cumsum(2)).abs().sum(2) / W
    return (0.5 * (w_r + w_c))[:, 0]


def l2_sal(a, b):
    return ((a - b).pow(2).sum(dim=(1, 2, 3)) + 1e-8).sqrt()


def sac_dissim(phi_a, phi_b, p_a, p_b, gamma=2.0, win=5, sigma=1.0, scales=2):
    return (1.0 - msssim(phi_a, phi_b, win, sigma, scales)) + gamma * w1_axes(p_a, p_b)


def curvature_penalty(model, x, y, v, h=1.0, g0=None):
    """mean_i || (g(x_i + h v_i) - g(x_i)) / h ||^2, differentiable w.r.t. the model parameters."""
    if g0 is None:
        g0 = raw_grad(model, x, y, create_graph=True)
    g1 = raw_grad(model, (x + h * v).detach(), y, create_graph=True)
    d = (g1 - g0) / h
    return d.pow(2).sum(dim=(1, 2, 3)).mean()
