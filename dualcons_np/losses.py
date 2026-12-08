"""Loss functions of the Dual-Consistency defense (and of the baselines).

Structural Attribution Consistency (SAC)
    L_SAC(Phi, Phi') = (1 - MS-SSIM(Phi, Phi')) + gamma * W1(p, p')
    - MS-SSIM compares *local structure* (luminance / contrast / structure) of the two maps at
      several scales. Unlike a pixel-wise L2, it is not blind to *where* mass sits relative to
      its neighbours.
    - W1 is the 1-Wasserstein (earth mover's) distance between the maps viewed as pixel-mass
      distributions. L2 saturates as soon as two blobs stop overlapping; W1 keeps growing with
      the displacement (see docs/figures/fig02_metric_motivation.png). We use the *sliced*
      form (average of the exact 1-D W1 along the two image axes), which is closed-form,
      differentiable and O(HW).

Curvature consistency (second-order)
    L_Curv = E_x [ || H_x v ||^2 ],  v = dominant eigen-direction of H_x = Hessian_x S_y(x)
    estimated by power iteration with finite-difference Hessian-vector products (CURE-style).
    Ghorbani et al. (2019, Sec. 5) show the saliency change under a perturbation d is
    ~ H d, so the dominant Hessian direction is the most fragile direction of the explanation.
"""
import numpy as onp

from ._ag import np, logsumexp
from .explain import raw_grad

# ---------------------------------------------------------------------------------------
# Classification-side losses
# ---------------------------------------------------------------------------------------
def log_softmax(z):
    return z - logsumexp(z, axis=1, keepdims=True)


def ce(logits_, oh):
    """per-sample cross entropy"""
    return -np.sum(oh * log_softmax(logits_), axis=1)


def kl_clean_adv(l_clean, l_adv):
    """per-sample KL( softmax(l_clean) || softmax(l_adv) )  (TRADES / EGAT prediction term)"""
    lc, la = log_softmax(l_clean), log_softmax(l_adv)
    return np.sum(np.exp(lc) * (lc - la), axis=1)


# ---------------------------------------------------------------------------------------
# SSIM / MS-SSIM (differentiable, valid-window Gaussian)
# ---------------------------------------------------------------------------------------
MS_WEIGHTS_5 = (0.0448, 0.2856, 0.3001, 0.2363, 0.1333)


def gaussian_kernel_1d(win, sigma, dtype=onp.float32):
    r = onp.arange(win) - (win - 1) / 2.0
    k = onp.exp(-(r ** 2) / (2.0 * sigma ** 2))
    return (k / k.sum()).astype(dtype)


def filt_valid(a, k):
    """Separable 'valid' filtering of the last two axes of `a` with 1-D kernel k."""
    win = len(k)
    H, W = a.shape[-2], a.shape[-1]
    out = k[0] * a[..., :, 0:W - win + 1]
    for j in range(1, win):
        out = out + k[j] * a[..., :, j:W - win + 1 + j]
    out2 = k[0] * out[..., 0:H - win + 1, :]
    for i in range(1, win):
        out2 = out2 + k[i] * out[..., i:H - win + 1 + i, :]
    return out2


def _ssim_cs(a, b, k, L=1.0):
    C1, C2 = (0.01 * L) ** 2, (0.03 * L) ** 2
    f = filt_valid(np.stack([a, b, a * a, b * b, a * b]), k)
    mu_a, mu_b = f[0], f[1]
    va, vb, cov = f[2] - mu_a * mu_a, f[3] - mu_b * mu_b, f[4] - mu_a * mu_b
    cs = (2.0 * cov + C2) / (va + vb + C2)
    lum = (2.0 * mu_a * mu_b + C1) / (mu_a * mu_a + mu_b * mu_b + C1)
    return lum * cs, cs


def ssim(a, b, win=5, sigma=1.0, L=1.0):
    """per-sample mean SSIM of two (B,1,H,W) maps."""
    k = gaussian_kernel_1d(win, sigma, a.dtype)
    s, _ = _ssim_cs(a, b, k, L)
    return np.mean(s, axis=(1, 2, 3))


def avgpool2(a):
    B, C, H, W = a.shape
    H2, W2 = H // 2, W // 2
    return np.mean(a[:, :, :H2 * 2, :W2 * 2].reshape(B, C, H2, 2, W2, 2), axis=(3, 5))


def ms_weights(scales):
    w = onp.array(MS_WEIGHTS_5[:scales], dtype=onp.float64)
    return tuple(float(x) for x in (w / w.sum()))


def msssim(a, b, win=5, sigma=1.0, scales=2, L=1.0, eps=1e-3):
    """per-sample multi-scale SSIM (Wang et al. 2003). Contrast-structure terms at the first
    scales-1 scales, full SSIM at the coarsest scale, combined as a weighted geometric mean."""
    k = gaussian_kernel_1d(win, sigma, a.dtype)
    ws = ms_weights(scales)
    out = 1.0
    for s in range(scales):
        smap, cs = _ssim_cs(a, b, k, L)
        v = np.mean(cs if s < scales - 1 else smap, axis=(1, 2, 3))
        out = out * ((np.maximum(v, 0.0) + eps) / (1.0 + eps)) ** ws[s]  # identical maps -> exactly 1
        if s < scales - 1:
            a, b = avgpool2(a), avgpool2(b)
    return out


# ---------------------------------------------------------------------------------------
# Wasserstein / L2 between saliency maps
# ---------------------------------------------------------------------------------------
def w1_axes(pa, pb):
    """Sliced 1-Wasserstein between two sum-normalised maps (B,1,H,W): mean over the two image
    axes of the exact 1-D W1 of the marginals (L1 distance of CDFs), in units of image extent."""
    H, W = pa.shape[2], pa.shape[3]
    ra, rb = np.sum(pa, axis=3), np.sum(pb, axis=3)  # (B,1,H) marginals over rows
    ca, cb = np.sum(pa, axis=2), np.sum(pb, axis=2)  # (B,1,W) marginals over columns
    w_r = np.sum(np.abs(np.cumsum(ra, axis=2) - np.cumsum(rb, axis=2)), axis=2) / H
    w_c = np.sum(np.abs(np.cumsum(ca, axis=2) - np.cumsum(cb, axis=2)), axis=2) / W
    return 0.5 * (w_r + w_c)[:, 0]


def l2_sal(a, b):
    """per-sample ||a-b||_2 (the EGAT attribution-consistency term)."""
    return np.sqrt(np.sum((a - b) ** 2, axis=(1, 2, 3)) + 1e-8)


def sac_dissim(phi_a, phi_b, p_a, p_b, gamma=2.0, win=5, sigma=1.0, scales=2):
    """Structural dissimilarity used both as a training loss and inside the adversary
    (per-sample): (1 - MS-SSIM) + gamma * W1."""
    return (1.0 - msssim(phi_a, phi_b, win, sigma, scales)) + gamma * w1_axes(p_a, p_b)


# ---------------------------------------------------------------------------------------
# Curvature
# ---------------------------------------------------------------------------------------
def curvature_penalty(params, x, oh, v, h=1.0, g0=None):
    """mean_i || (g(x_i + h v_i) - g(x_i)) / h ||^2   (differentiable w.r.t. params).
    v: detached unit direction (see explain.top_eig)."""
    if g0 is None:
        g0 = raw_grad(params, x, oh)
    g1 = raw_grad(params, x + h * v, oh)
    d = (g1 - g0) / h
    return np.mean(np.sum(d * d, axis=(1, 2, 3)))
