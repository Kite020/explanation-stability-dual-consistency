"""Evaluation metrics (plain NumPy, no tracing)."""
import numpy as onp

from . import losses
from .model import logits
from ._ag import getval

EPS = 1e-8


def to_np(a):
    return onp.asarray(getval(a))


def ssim_np(a, b, win=5, sigma=1.0):
    return to_np(losses.ssim(onp.asarray(a), onp.asarray(b), win, sigma))


def msssim_np(a, b, win=5, sigma=1.0, scales=2):
    return to_np(losses.msssim(onp.asarray(a), onp.asarray(b), win, sigma, scales))


def w1_np(a, b):
    pa = a / (a.sum(axis=(1, 2, 3), keepdims=True) + EPS)
    pb = b / (b.sum(axis=(1, 2, 3), keepdims=True) + EPS)
    return to_np(losses.w1_axes(pa, pb))


def topk_mask(a, k):
    """boolean (B,1,H,W) mask of the k largest pixels of each map."""
    B = a.shape[0]
    flat = a.reshape(B, -1)
    idx = onp.argpartition(-flat, k - 1, axis=1)[:, :k]
    m = onp.zeros_like(flat, dtype=bool)
    onp.put_along_axis(m, idx, True, axis=1)
    return m.reshape(a.shape)


def topk_intersection(a, b, k):
    """|top-k(a) ∩ top-k(b)| / k per sample."""
    return (topk_mask(a, k) & topk_mask(b, k)).reshape(a.shape[0], -1).sum(1) / float(k)


def _rank(a):
    return onp.argsort(onp.argsort(a, axis=1), axis=1).astype(onp.float64)


def spearman(a, b):
    B = a.shape[0]
    ra, rb = _rank(a.reshape(B, -1)), _rank(b.reshape(B, -1))
    ra -= ra.mean(1, keepdims=True)
    rb -= rb.mean(1, keepdims=True)
    return (ra * rb).sum(1) / (onp.sqrt((ra ** 2).sum(1) * (rb ** 2).sum(1)) + EPS)


def center_of_mass(a):
    B, _, H, W = a.shape
    p = a / (a.sum(axis=(1, 2, 3), keepdims=True) + EPS)
    ii, jj = onp.meshgrid(onp.arange(H), onp.arange(W), indexing="ij")
    return onp.stack([(p[:, 0] * ii).sum((1, 2)), (p[:, 0] * jj).sum((1, 2))], axis=1)


def center_shift(a, b):
    """Euclidean displacement (pixels) of the saliency centre of mass."""
    return onp.linalg.norm(center_of_mass(a) - center_of_mass(b), axis=1)


def l2_np(a, b):
    return onp.sqrt(((a - b) ** 2).sum(axis=(1, 2, 3)))


# ---------------------------------------------------------------------------------------
# Faithfulness: deletion / insertion curves (Petsiuk et al. 2018), black baseline.
# ---------------------------------------------------------------------------------------
def _softmax(z):
    z = z - z.max(1, keepdims=True)
    e = onp.exp(z)
    return e / e.sum(1, keepdims=True)


def del_ins_curves(params, x, y, phi, steps=14):
    """x (B,1,H,W) is the image being explained, phi its explanation. Returns two arrays
    (steps+1, B): class probability while deleting / inserting pixels by decreasing importance."""
    B = x.shape[0]
    n = x[0].size
    order = onp.argsort(-phi.reshape(B, -1), axis=1)
    rank = onp.empty_like(order)
    onp.put_along_axis(rank, order, onp.arange(n)[None, :].repeat(B, 0), axis=1)
    rank = rank.reshape(x.shape)
    dele, ins = [], []
    for t in range(steps + 1):
        cut = int(round(t * n / steps))
        keep_del = rank >= cut  # delete the `cut` most important pixels
        keep_ins = rank < cut  # insert the `cut` most important pixels
        pd = _softmax(onp.asarray(logits(params, x * keep_del)))[onp.arange(B), y]
        pi = _softmax(onp.asarray(logits(params, x * keep_ins)))[onp.arange(B), y]
        dele.append(pd)
        ins.append(pi)
    return onp.array(dele), onp.array(ins)


def auc(curve):
    """normalised trapezoid area of (steps+1,B) curves -> (B,)"""
    T = curve.shape[0] - 1
    return onp.trapezoid(curve, dx=1.0 / T, axis=0)
