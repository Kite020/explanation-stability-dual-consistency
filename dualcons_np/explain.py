"""Attribution methods.

Every explainer returns a *saliency map* Phi in [0,1] with shape (B,1,H,W) (max-normalised per
sample, the scale on which SSIM / L2 / BCE-type losses are defined). `mass()` turns a map into a
probability distribution over pixels (sum-normalised), the scale on which Wasserstein distances,
top-k sets and centres of mass are defined.

Differentiability: `saliency()` and `gradcam()` are differentiable w.r.t. BOTH the input and
the model parameters (double back-propagation). That is what makes explanation-aware training
and explanation-aware adversaries possible.
"""
import numpy as onp

from ._ag import np, grad
from .model import features, head, logits

EPS = 1e-8


def onehot(y, n=10, dtype=onp.float32):
    return (onp.asarray(y)[:, None] == onp.arange(n)[None, :]).astype(dtype)


def _score_sum(params, x, oh):
    return np.sum(logits(params, x) * oh)


_grad_x = grad(_score_sum, 1)


def raw_grad(params, x, oh):
    """d/dx of sum_i S_{y_i}(x_i)  ->  per-sample input gradients (B,C,H,W)."""
    return _grad_x(params, x, oh)


def norm_map(a):
    """(B,1,H,W) non-negative -> divide by per-sample max."""
    m = np.max(a, axis=(1, 2, 3), keepdims=True)
    return a / (m + EPS)


def sal_from_raw(g):
    """|gradient| summed over channels, max-normalised."""
    return norm_map(np.sum(np.abs(g), axis=1, keepdims=True))


def saliency(params, x, oh):
    """Vanilla-gradient saliency Phi(x) = |grad_x S_y(x)| (the explainer used in training)."""
    return sal_from_raw(raw_grad(params, x, oh))


def mass(phi):
    """Saliency -> probability distribution over pixels (sum-normalised)."""
    return phi / (np.sum(phi, axis=(1, 2, 3), keepdims=True) + EPS)


def smoothgrad(params, x, oh, n=8, sigma=0.1, seed=0):
    rng = onp.random.default_rng(seed)
    acc = 0.0
    for _ in range(n):
        xn = x + sigma * rng.standard_normal(x.shape).astype(x.dtype)
        acc = acc + onp.abs(onp.asarray(raw_grad(params, xn, oh)))
    a = onp.sum(acc / n, axis=1, keepdims=True)
    return a / (a.max(axis=(1, 2, 3), keepdims=True) + EPS)


def integrated_gradients(params, x, oh, steps=16):
    """IG with a black baseline (Sundararajan et al. 2017), Riemann midpoint rule."""
    tot = 0.0
    for k in range(steps):
        a = (k + 0.5) / steps
        tot = tot + onp.asarray(raw_grad(params, a * x, oh))
    ig = onp.abs(tot / steps * x)
    a = onp.sum(ig, axis=1, keepdims=True)
    return a / (a.max(axis=(1, 2, 3), keepdims=True) + EPS)


def gradcam(params, x, oh):
    """Grad-CAM (Selvaraju et al. 2017) on the last conv block, upsampled to the input size."""
    A = features(params, x)
    gA = grad(lambda A_: np.sum(head(params, A_) * oh))(A)
    w = np.mean(gA, axis=(2, 3), keepdims=True)
    cam = np.maximum(np.sum(w * A, axis=1, keepdims=True), 0.0)
    f = x.shape[2] // cam.shape[2]
    if f > 1:
        cam = np.repeat(np.repeat(cam, f, axis=2), f, axis=3)
    return norm_map(cam)


EXPLAINERS = {
    "gradient": lambda p, x, oh: onp.asarray(saliency(p, x, oh)),
    "smoothgrad": smoothgrad,
    "integrated_gradients": integrated_gradients,
    "gradcam": lambda p, x, oh: onp.asarray(gradcam(p, x, oh)),
}


# ----------------------------------------------------------------------------------------
# Curvature (second-order) tools. Everything below is *detached* (plain arrays): used to pick
# directions for the Hessian penalty and for the Hessian-eigenvector attack.
# ----------------------------------------------------------------------------------------
def _unit(v):
    n = onp.sqrt(onp.sum(v * v, axis=(1, 2, 3), keepdims=True)) + 1e-12
    return v / n


def fd_hvp(params, x, oh, v, h=1.0, g0=None):
    """Finite-difference Hessian-vector product of S_y: (grad(x+hv) - grad(x)) / h."""
    if g0 is None:
        g0 = onp.asarray(raw_grad(params, x, oh))
    g1 = onp.asarray(raw_grad(params, x + h * v, oh))
    return (g1 - g0) / h, g0


def top_eig(params, x, oh, h=1.0, iters=3, v0=None, seed=0):
    """Power iteration on the (secant) Hessian of the class score, per sample.

    Returns (v, lam): unit-norm dominant direction and ||H v|| (~ spectral norm).
    """
    rng = onp.random.default_rng(seed)
    if v0 is None:
        v = _unit(rng.standard_normal(x.shape).astype(x.dtype))
    else:
        v = _unit(v0)
    hv, g0 = fd_hvp(params, x, oh, v, h)
    for _ in range(iters):
        v = _unit(hv)
        hv, _ = fd_hvp(params, x, oh, v, h, g0)
    lam = onp.sqrt(onp.sum(hv * hv, axis=(1, 2, 3)))
    return _unit(hv), lam
