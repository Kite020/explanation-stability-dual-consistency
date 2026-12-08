"""Attribution methods (PyTorch). Mirrors dualcons_np/explain.py.

Phi in [0,1] (max-normalised, shape (B,1,H,W)); mass(Phi) = sum-normalised distribution.
`saliency` and `gradcam` support create_graph=True => differentiable w.r.t. inputs AND parameters
(double back-propagation).
"""
import torch
import torch.nn.functional as F

EPS = 1e-8


def _score(logits, y):
    return logits.gather(1, y.view(-1, 1)).sum()


def raw_grad(model, x, y, create_graph=False):
    """d/dx of sum_i S_{y_i}(x_i)  -> per-sample input gradients (B,C,H,W)."""
    if not x.requires_grad:
        x = x.detach().requires_grad_(True)
    with torch.enable_grad():
        s = _score(model(x), y)
        g, = torch.autograd.grad(s, x, create_graph=create_graph)
    return g


def norm_map(a):
    return a / (a.amax(dim=(1, 2, 3), keepdim=True) + EPS)


def sal_from_raw(g):
    return norm_map(g.abs().sum(1, keepdim=True))


def saliency(model, x, y, create_graph=False):
    return sal_from_raw(raw_grad(model, x, y, create_graph))


def mass(phi):
    return phi / (phi.sum(dim=(1, 2, 3), keepdim=True) + EPS)


def smoothgrad(model, x, y, n=8, sigma=0.1, generator=None):
    acc = 0.0
    for _ in range(n):
        xn = x + sigma * torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)
        acc = acc + raw_grad(model, xn, y).abs().detach()
    return norm_map((acc / n).sum(1, keepdim=True))


def integrated_gradients(model, x, y, steps=16):
    tot = 0.0
    for k in range(steps):
        a = (k + 0.5) / steps
        tot = tot + raw_grad(model, (a * x).detach(), y).detach()
    ig = (tot / steps * x).abs().sum(1, keepdim=True)
    return norm_map(ig)


def gradcam(model, x, y, create_graph=False):
    with torch.enable_grad():
        A = model.features(x.detach())
        s = _score(model.head(A), y)
        gA, = torch.autograd.grad(s, A, create_graph=create_graph)
        w = gA.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * A).sum(1, keepdim=True))
    f = x.shape[2] // cam.shape[2]
    if f > 1:
        cam = F.interpolate(cam, scale_factor=f, mode="nearest")
    return norm_map(cam)


def _unit(v):
    return v / (v.pow(2).sum(dim=(1, 2, 3), keepdim=True).sqrt() + 1e-12)


def fd_hvp(model, x, y, v, h=1.0, g0=None):
    """Finite-difference Hessian-vector product of the class score (detached)."""
    if g0 is None:
        g0 = raw_grad(model, x, y).detach()
    g1 = raw_grad(model, (x + h * v).detach(), y).detach()
    return (g1 - g0) / h, g0


def top_eig(model, x, y, h=1.0, iters=3, v0=None, generator=None):
    """Power iteration on the secant Hessian of S_y. Returns (v, lam): unit dominant direction
    and ||H v|| (~ spectral norm). Detached."""
    x = x.detach()
    if v0 is None:
        v = _unit(torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator))
    else:
        v = _unit(v0)
    hv, g0 = fd_hvp(model, x, y, v, h)
    for _ in range(iters):
        v = _unit(hv)
        hv, _ = fd_hvp(model, x, y, v, h, g0)
    lam = hv.pow(2).sum(dim=(1, 2, 3)).sqrt()
    return _unit(hv), lam


EXPLAINERS = {
    "gradient": lambda m, x, y: saliency(m, x, y).detach(),
    "smoothgrad": lambda m, x, y: smoothgrad(m, x, y),
    "integrated_gradients": lambda m, x, y: integrated_gradients(m, x, y),
    "gradcam": lambda m, x, y: gradcam(m, x, y).detach(),
}
