"""Adversaries.

Training-time
  pgd_ce        Madry PGD on the cross-entropy (label attack).
  pgd_attr      ATTRIBUTION-AWARE generator (our 2nd component): ascends
                CE(f(x+d), y) + mu * D_SAC(Phi(x), Phi(x+d)), i.e. it attacks the label AND the
                structure of the explanation. It differentiates *through* the saliency map, so it
                uses second-order information (Jacobian of Phi = Hessian of the class score).

Evaluation-time explanation attacks (all L_inf-bounded and *prediction preserving*: among all
iterates only those with an unchanged predicted label are eligible, and we keep the best one)
  random        random sign noise (the no-optimisation baseline in Ghorbani et al.)
  topk          Ghorbani et al. top-k attack: remove saliency mass from the k originally most
                important pixels
  center        Ghorbani et al. centre-of-mass attack
  l2            maximise ||Phi - Phi'||_2  (the metric EGAT trains against)
  struct        AdvXAI-style structural attack: maximise (1-MS-SSIM) + gamma*W1 (the metric we
                train against; this is the *adaptive* attack for our defense)
  hesseig       second-order attack: walk along the dominant Hessian eigenvector of the class
                score (Ghorbani et al., Sec. 5: the most fragile direction of the explanation)
"""
import numpy as onp

from ._ag import np, grad
from .model import logits
from .explain import saliency, mass, top_eig, raw_grad
from . import losses


def project(x, x0, eps):
    return onp.clip(onp.clip(x, x0 - eps, x0 + eps), 0.0, 1.0)


def pgd_ce(params, x0, oh, eps, alpha, steps, rand_init=True, seed=0):
    g_fn = grad(lambda xx: np.sum(losses.ce(logits(params, xx), oh)))
    rng = onp.random.default_rng(seed)
    x = x0.copy()
    if rand_init:
        x = project(x + rng.uniform(-eps, eps, x.shape).astype(x0.dtype), x0, eps)
    for _ in range(steps):
        g = onp.asarray(g_fn(x))
        x = project(x + alpha * onp.sign(g), x0, eps)
    return x.astype(x0.dtype)


def pgd_margin(params, x0, oh, eps, alpha, steps, rand_init=True, seed=0):
    """PGD on the Carlini-Wagner margin  max_{j!=y} z_j - z_y  (a second loss, to rule out
    gradient masking by the cross-entropy loss)."""
    def obj(xx):
        z = logits(params, xx)
        true = np.sum(z * oh, axis=1)
        other = np.max(z - 1e4 * oh, axis=1)
        return np.sum(other - true)
    g_fn = grad(obj)
    rng = onp.random.default_rng(seed)
    x = x0.copy()
    if rand_init:
        x = project(x + rng.uniform(-eps, eps, x.shape).astype(x0.dtype), x0, eps)
    for _ in range(steps):
        x = project(x + alpha * onp.sign(onp.asarray(g_fn(x))), x0, eps)
    return x.astype(x0.dtype)


def robust_pred(params, x0, y, eps, steps=20, seed=0):
    """worst case over {CE-PGD, margin-PGD}: True where the model survives both."""
    from .explain import onehot
    oh = onehot(y)
    alpha = 2.5 * eps / steps
    ok = None
    for fn in (pgd_ce, pgd_margin):
        xa = fn(params, x0, oh, eps, alpha, steps, True, seed)
        o = onp.argmax(onp.asarray(logits(params, xa)), axis=1) == y
        ok = o if ok is None else (ok & o)
    return ok


def pgd_attr(params, x0, oh, eps, alpha, steps, mu=1.0, gamma=2.0, rand_init=True, seed=0,
             win=5, sigma=1.0, scales=2):
    """Attribution-aware adversary: ascend CE + mu * D_SAC (label error + explanation error)."""
    phi0 = onp.asarray(saliency(params, x0, oh))
    p0 = phi0 / (phi0.sum(axis=(1, 2, 3), keepdims=True) + 1e-8)

    def obj(xx):
        phi = saliency(params, xx, oh)
        d = losses.sac_dissim(phi0, phi, p0, mass(phi), gamma, win, sigma, scales)
        return np.sum(losses.ce(logits(params, xx), oh)) + mu * np.sum(d)

    g_fn = grad(obj)
    rng = onp.random.default_rng(seed)
    x = x0.copy()
    if rand_init:
        x = project(x + rng.uniform(-eps, eps, x.shape).astype(x0.dtype), x0, eps)
    for _ in range(steps):
        g = onp.asarray(g_fn(x))
        x = project(x + alpha * onp.sign(g), x0, eps)
    return x.astype(x0.dtype)


# ---------------------------------------------------------------------------------------
# Explanation attacks (evaluation)
# ---------------------------------------------------------------------------------------
def _coords(H, W):
    ii, jj = onp.meshgrid(onp.arange(H, dtype=onp.float32), onp.arange(W, dtype=onp.float32), indexing="ij")
    return ii, jj


def _center(p):
    H, W = p.shape[2], p.shape[3]
    ii, jj = _coords(H, W)
    return np.stack([np.sum(p[:, 0] * ii, axis=(1, 2)), np.sum(p[:, 0] * jj, axis=(1, 2))], axis=1)


def make_dissim(kind, phi0, k=20, gamma=2.0, win=5, sigma=1.0, scales=2):
    """returns D(phi) -> per-sample dissimilarity to MAXIMISE, given the clean map phi0."""
    p0 = phi0 / (phi0.sum(axis=(1, 2, 3), keepdims=True) + 1e-8)
    if kind == "topk":
        from .metrics import topk_mask
        M = topk_mask(phi0, k).astype(phi0.dtype)
        return lambda phi: -np.sum(M * mass(phi), axis=(1, 2, 3))
    if kind == "center":
        c0 = _center(p0)
        return lambda phi: np.sqrt(np.sum((_center(mass(phi)) - c0) ** 2, axis=1) + 1e-8)
    if kind == "l2":
        return lambda phi: losses.l2_sal(phi0, phi)
    if kind in ("struct", "hesseig"):
        return lambda phi: losses.sac_dissim(phi0, phi, p0, mass(phi), gamma, win, sigma, scales)
    raise ValueError(kind)


def _pred(params, x):
    return onp.argmax(onp.asarray(logits(params, x)), axis=1)


def explanation_attack(params, x0, oh, kind, eps, steps=30, alpha=None, k=20, gamma=2.0,
                       seed=0, h=1.0, eig_iters=2, win=5, sigma=1.0, scales=2):
    """Returns the best prediction-preserving adversarial image per sample (L_inf <= eps)."""
    B = x0.shape[0]
    y0 = onp.argmax(oh, axis=1)
    rng = onp.random.default_rng(seed)
    if kind == "random":
        x = project(x0 + eps * onp.sign(rng.standard_normal(x0.shape)).astype(x0.dtype), x0, eps)
        keep = _pred(params, x) == y0
        return onp.where(keep[:, None, None, None], x, x0).astype(x0.dtype)

    phi0 = onp.asarray(saliency(params, x0, oh))
    base_kind = "struct" if kind == "hesseig" else kind
    D = make_dissim(base_kind, phi0, k, gamma, win, sigma, scales)

    def dval(x):  # per-sample numpy values
        return onp.asarray(D(saliency(params, x, oh)))

    alpha = alpha if alpha is not None else eps / 6.0
    best_x, best_D = x0.copy(), dval(x0)

    def consider(x):
        nonlocal best_x, best_D
        d = dval(x)
        ok = (_pred(params, x) == y0) & (d > best_D)
        best_x = onp.where(ok[:, None, None, None], x, best_x)
        best_D = onp.where(ok, d, best_D)

    x = project(x0 + rng.uniform(-eps / 2, eps / 2, x0.shape).astype(x0.dtype), x0, eps)
    x = onp.where((_pred(params, x) == y0)[:, None, None, None], x, x0)
    consider(x)

    if kind == "hesseig":
        v = None
        for t in range(steps):
            v, _ = top_eig(params, x, oh, h=h, iters=eig_iters, v0=v, seed=seed * 1000 + t)
            s = onp.sign(v)
            xp = project(x + alpha * s, x0, eps)
            xm = project(x - alpha * s, x0, eps)
            dp, dm = dval(xp), dval(xm)
            x = onp.where((dp >= dm)[:, None, None, None], xp, xm)
            consider(x)
        return best_x.astype(x0.dtype)

    def obj(xx):
        return np.sum(D(saliency(params, xx, oh)))

    g_fn = grad(obj)
    for _ in range(steps):
        g = onp.asarray(g_fn(x))
        x = project(x + alpha * onp.sign(g), x0, eps)
        consider(x)
    return best_x.astype(x0.dtype)


ATTACK_KINDS = ("random", "topk", "center", "l2", "struct", "hesseig")
