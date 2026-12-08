"""Adversaries (PyTorch). Mirrors dualcons_np/attacks.py (see that file for the rationale).

Training : pgd_ce (Madry), pgd_attr (attribution-aware generator: ascends CE + mu * D_SAC)
Evaluation: explanation_attack(kind) with kind in random | topk | center | l2 | struct | hesseig.
All are L_inf bounded; explanation attacks only accept iterates whose predicted label is unchanged
and return the best accepted iterate per sample.
"""
import torch
import torch.nn.functional as F

from . import losses as L
from .explainers import EPS, mass, saliency, top_eig


def project(x, x0, eps):
    return torch.minimum(torch.maximum(x, x0 - eps), x0 + eps).clamp(0.0, 1.0)


def _rand_start(x0, eps, scale=1.0, generator=None):
    r = (torch.rand(x0.shape, device=x0.device, dtype=x0.dtype, generator=generator) * 2 - 1) * eps * scale
    return project(x0 + r, x0, eps)


def pgd_ce(model, x0, y, eps, alpha, steps, rand_init=True, generator=None):
    x = _rand_start(x0, eps, generator=generator) if rand_init else x0.clone()
    for _ in range(steps):
        x.requires_grad_(True)
        loss = F.cross_entropy(model(x), y, reduction="sum")
        g, = torch.autograd.grad(loss, x)
        x = project(x.detach() + alpha * g.sign(), x0, eps)
    return x.detach()


def pgd_margin(model, x0, y, eps, alpha, steps, rand_init=True, generator=None):
    """PGD on the Carlini-Wagner margin (second loss, guards against CE gradient masking)."""
    oh = F.one_hot(y, model(x0[:1]).shape[1]).to(x0.dtype)
    x = _rand_start(x0, eps, generator=generator) if rand_init else x0.clone()
    for _ in range(steps):
        x.requires_grad_(True)
        z = model(x)
        loss = ((z - 1e4 * oh).amax(1) - (z * oh).sum(1)).sum()
        g, = torch.autograd.grad(loss, x)
        x = project(x.detach() + alpha * g.sign(), x0, eps)
    return x.detach()


@torch.no_grad()
def _pred(model, x):
    return model(x).argmax(1)


def robust_mask(model, x0, y, eps, steps=20, generator=None):
    """True where the model survives BOTH CE-PGD and margin-PGD."""
    alpha = 2.5 * eps / steps
    ok = None
    for fn in (pgd_ce, pgd_margin):
        xa = fn(model, x0, y, eps, alpha, steps, True, generator)
        o = _pred(model, xa) == y
        ok = o if ok is None else (ok & o)
    return ok


def pgd_attr(model, x0, y, eps, alpha, steps, mu=1.0, gamma=2.0, rand_init=True, generator=None,
             win=5, sigma=1.0, scales=2):
    """Attribution-aware adversary: ascend  CE + mu * D_SAC(Phi(x0), Phi(x))  (label + explanation error)."""
    phi0 = saliency(model, x0, y).detach()
    p0 = mass(phi0)
    x = _rand_start(x0, eps, generator=generator) if rand_init else x0.clone()
    for _ in range(steps):
        x.requires_grad_(True)
        phi = saliency(model, x, y, create_graph=True)
        d = L.sac_dissim(phi0, phi, p0, mass(phi), gamma, win, sigma, scales)
        obj = F.cross_entropy(model(x), y, reduction="sum") + mu * d.sum()
        g, = torch.autograd.grad(obj, x)
        x = project(x.detach() + alpha * g.sign(), x0, eps)
    return x.detach()


# ---------------------------------------------------------------------------------------
def topk_mask(a, k):
    flat = a.flatten(1)
    idx = flat.topk(k, dim=1).indices
    m = torch.zeros_like(flat, dtype=torch.bool)
    m.scatter_(1, idx, True)
    return m.view_as(a)


def _center(p):
    H, W = p.shape[2], p.shape[3]
    ii = torch.arange(H, device=p.device, dtype=p.dtype).view(1, H, 1)
    jj = torch.arange(W, device=p.device, dtype=p.dtype).view(1, 1, W)
    return torch.stack([(p[:, 0] * ii).sum((1, 2)), (p[:, 0] * jj).sum((1, 2))], dim=1)


def make_dissim(kind, phi0, k=20, gamma=2.0, win=5, sigma=1.0, scales=2):
    p0 = mass(phi0)
    if kind == "topk":
        M = topk_mask(phi0, k).to(phi0.dtype)
        return lambda phi: -(M * mass(phi)).sum(dim=(1, 2, 3))
    if kind == "center":
        c0 = _center(p0)
        return lambda phi: ((_center(mass(phi)) - c0).pow(2).sum(1) + 1e-8).sqrt()
    if kind == "l2":
        return lambda phi: L.l2_sal(phi0, phi)
    if kind in ("struct", "hesseig"):
        return lambda phi: L.sac_dissim(phi0, phi, p0, mass(phi), gamma, win, sigma, scales)
    raise ValueError(kind)


def explanation_attack(model, x0, y, kind, eps, steps=30, alpha=None, k=20, gamma=2.0, generator=None,
                       h=1.0, eig_iters=2, win=5, sigma=1.0, scales=2):
    """Best prediction-preserving adversarial image per sample (L_inf <= eps)."""
    if kind == "random":
        s = torch.randn(x0.shape, device=x0.device, dtype=x0.dtype, generator=generator).sign()
        x = project(x0 + eps * s, x0, eps)
        keep = (_pred(model, x) == y).view(-1, 1, 1, 1)
        return torch.where(keep, x, x0)

    phi0 = saliency(model, x0, y).detach()
    D = make_dissim("struct" if kind == "hesseig" else kind, phi0, k, gamma, win, sigma, scales)

    def dval(x):
        return D(saliency(model, x.detach(), y).detach())

    alpha = alpha if alpha is not None else eps / 6.0
    best_x, best_D = x0.clone(), dval(x0)

    def consider(x):
        nonlocal best_x, best_D
        d = dval(x)
        ok = (_pred(model, x) == y) & (d > best_D)
        best_x = torch.where(ok.view(-1, 1, 1, 1), x, best_x)
        best_D = torch.where(ok, d, best_D)

    x = _rand_start(x0, eps, 0.5, generator)
    x = torch.where((_pred(model, x) == y).view(-1, 1, 1, 1), x, x0)
    consider(x)

    if kind == "hesseig":
        v = None
        for _ in range(steps):
            v, _ = top_eig(model, x, y, h=h, iters=eig_iters, v0=v, generator=generator)
            s = v.sign()
            xp, xm = project(x + alpha * s, x0, eps), project(x - alpha * s, x0, eps)
            x = torch.where((dval(xp) >= dval(xm)).view(-1, 1, 1, 1), xp, xm)
            consider(x)
        return best_x

    for _ in range(steps):
        x = x.detach().requires_grad_(True)
        d = D(saliency(model, x, y, create_graph=True)).sum()
        g, = torch.autograd.grad(d, x)
        x = project(x.detach() + alpha * g.sign(), x0, eps)
        consider(x)
    return best_x


ATTACK_KINDS = ("random", "topk", "center", "l2", "struct", "hesseig")
