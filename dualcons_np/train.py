"""Training for every method in the study (one loop, different loss assemblies).

method        adversary         loss
-----------   ---------------   ---------------------------------------------------------------
standard      none              CE(x)
madry         PGD (CE)          CE(x_adv)
egat_core     PGD (CE)          CE(x) + l_kl * KL(f(x)||f(x_adv)) + alpha * ||Phi(x)-Phi(x_adv)||_2
                                (EGAT Eq. 5/7 without the EGL-mask and mixup terms; see README)
sac_only      PGD (CE)          CE(x_adv) + alpha * L_SAC                (ablation)
sac_curv      PGD (CE)          CE(x_adv) + alpha * L_SAC + beta * L_Curv (ablation)
sac_gen       attribution-aware CE(x_adv) + alpha * L_SAC                (ablation)
ours          attribution-aware CE(x_adv) + alpha * L_SAC + beta * L_Curv  (Dual-Consistency)
"""
import json
import os
import time
from dataclasses import asdict, dataclass

import numpy as onp

from . import attacks as A
from . import explain as E
from . import losses as L
from . import metrics as Mt
from . import model as M
from ._ag import getval, np, value_and_grad


@dataclass
class TrainCfg:
    name: str = "madry"
    adv: str = "pgd"          # none | pgd | attr
    egat: bool = False        # EGAT-core skeleton: CE(clean) + l_kl*KL + alpha*L2
    attr: str = "none"        # none | l2 | ssim | sac
    alpha: float = 1.0        # weight of explanation-consistency term
    gamma: float = 2.0        # W1 weight inside SAC
    l_kl: float = 1.0         # KL weight (egat only)
    beta_curv: float = 0.0    # weight of the Hessian-spectral penalty
    curv_h: float = 1.0       # finite-difference step (L2 norm of the probe)
    curv_iters: int = 2       # power iterations
    mu: float = 1.0           # generator weight on explanation error (adv == 'attr')
    eps: float = 0.1
    pgd_steps: int = 5
    epochs: int = 12
    batch: int = 64
    lr: float = 2e-3
    seed: int = 0
    n_train: int = 5000
    win: int = 5
    sigma: float = 1.0
    scales: int = 2


def preset(name, **over):
    P = {
        "standard": dict(adv="none"),
        "madry": dict(adv="pgd"),
        "egat_core": dict(adv="pgd", egat=True, attr="l2", alpha=0.5, l_kl=1.0),
        "madry_l2": dict(adv="pgd", attr="l2", alpha=0.5),
        "sac_only": dict(adv="pgd", attr="sac", alpha=1.0),
        "sac_curv": dict(adv="pgd", attr="sac", alpha=1.0, beta_curv=0.05),
        "sac_gen": dict(adv="attr", attr="sac", alpha=1.0),
        "ours": dict(adv="attr", attr="sac", alpha=1.0, beta_curv=0.05),
    }
    kw = dict(P[name])
    kw.update(over)
    return TrainCfg(name=name, **kw)


class Adam:
    def __init__(self, params, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps, self.t = lr, b1, b2, eps, 0
        self.m = [onp.zeros_like(p) for p in params]
        self.v = [onp.zeros_like(p) for p in params]

    def step(self, params, grads, lr=None):
        self.t += 1
        lr = self.lr if lr is None else lr
        out = []
        for i, (p, g) in enumerate(zip(params, grads)):
            g = onp.asarray(g)
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * g * g
            mh = self.m[i] / (1 - self.b1 ** self.t)
            vh = self.v[i] / (1 - self.b2 ** self.t)
            out.append((p - lr * mh / (onp.sqrt(vh) + self.eps)).astype(p.dtype))
        return out


def clip_global(grads, max_norm=5.0):
    n = onp.sqrt(sum(float(onp.sum(onp.asarray(g) ** 2)) for g in grads))
    s = min(1.0, max_norm / (n + 1e-12))
    return [onp.asarray(g) * s for g in grads], n


def build_loss(cfg, x, xa, oh, v):
    """Returns f(params) -> scalar, filling `log` with the (float) value of each term."""
    B = x.shape[0]
    log = {}
    need_sal = cfg.attr != "none"
    need_curv = cfg.beta_curv > 0

    def f(p):
        lg_a = M.logits(p, xa)
        if cfg.egat:
            lg_c = M.logits(p, x)
            l_cls = np.mean(L.ce(lg_c, oh))
            l_kl = np.mean(L.kl_clean_adv(lg_c, lg_a))
            total = l_cls + cfg.l_kl * l_kl
            log["ce_clean"], log["kl"] = float(getval(l_cls)), float(getval(l_kl))
        else:
            l_ce = np.mean(L.ce(lg_a, oh))
            total = l_ce
            log["ce_adv"] = float(getval(l_ce))
        if need_sal or need_curv:
            xs, ohs = [x], [oh]
            if need_sal:
                xs.append(xa); ohs.append(oh)
            if need_curv:
                xs.append(x + cfg.curv_h * v); ohs.append(oh)
            G = E.raw_grad(p, np.concatenate(xs, axis=0), onp.concatenate(ohs, axis=0))
            g_x = G[:B]
            if need_sal:
                g_a = G[B:2 * B]
                phi, phia = E.sal_from_raw(g_x), E.sal_from_raw(g_a)
                if cfg.attr == "l2":
                    t = np.mean(L.l2_sal(phi, phia))
                    log["l2_sal"] = float(getval(t))
                else:
                    ms = 1.0 - np.mean(L.msssim(phi, phia, cfg.win, cfg.sigma, cfg.scales))
                    log["1-msssim"] = float(getval(ms))
                    t = ms
                    if cfg.attr == "sac":
                        w1 = np.mean(L.w1_axes(E.mass(phi), E.mass(phia)))
                        log["w1"] = float(getval(w1))
                        t = ms + cfg.gamma * w1
                total = total + cfg.alpha * t
            if need_curv:
                g_h = G[-B:]
                d = (g_h - g_x) / cfg.curv_h
                cv = np.mean(np.sum(d * d, axis=(1, 2, 3)))
                log["curv"] = float(getval(cv))
                total = total + cfg.beta_curv * cv
        log["total"] = float(getval(total))
        return total

    return f, log


def make_adv(cfg, params, x, oh, seed):
    if cfg.adv == "none":
        return x
    alpha = 2.5 * cfg.eps / cfg.pgd_steps
    if cfg.adv == "pgd":
        return A.pgd_ce(params, x, oh, cfg.eps, alpha, cfg.pgd_steps, True, seed)
    if cfg.adv == "attr":
        return A.pgd_attr(params, x, oh, cfg.eps, alpha, cfg.pgd_steps, cfg.mu, cfg.gamma, True, seed,
                          cfg.win, cfg.sigma, cfg.scales)
    raise ValueError(cfg.adv)


def quick_eval(params, X, Y, eps, n=300):
    X, Y = X[:n], Y[:n]
    clean = float((M.predict(params, X) == Y).mean())
    oh = E.onehot(Y)
    xa = A.pgd_ce(params, X, oh, eps, 2.5 * eps / 10, 10, True, 0)
    rob = float((M.predict(params, xa) == Y).mean())
    ph = onp.asarray(E.saliency(params, X, oh))
    pa = onp.asarray(E.saliency(params, xa, oh))
    return clean, rob, float(Mt.ssim_np(ph, pa).mean())


def train(cfg, Xtr, Ytr, Xte, Yte, out_dir, verbose=True, params=None):
    os.makedirs(out_dir, exist_ok=True)
    rng = onp.random.default_rng(cfg.seed)
    params = M.init_params(cfg.seed) if params is None else params
    opt = Adam(params, cfg.lr)
    Xtr, Ytr = Xtr[:cfg.n_train], Ytr[:cfg.n_train]
    nb = len(Xtr) // cfg.batch
    total_steps, step = cfg.epochs * nb, 0
    hist, t0 = [], time.time()
    for ep in range(cfg.epochs):
        perm = rng.permutation(len(Xtr))
        agg = {}
        for b in range(nb):
            idx = perm[b * cfg.batch:(b + 1) * cfg.batch]
            x, y = Xtr[idx], Ytr[idx]
            oh = E.onehot(y)
            xa = make_adv(cfg, params, x, oh, seed=int(rng.integers(1 << 30)))
            v = None
            if cfg.beta_curv > 0:
                v, _ = E.top_eig(params, x, oh, h=cfg.curv_h, iters=cfg.curv_iters, seed=step)
            f, log = build_loss(cfg, x, xa, oh, v)
            _, grads = value_and_grad(f)(params)
            grads, gn = clip_global(list(grads))
            lr = cfg.lr * (0.1 + 0.9 * 0.5 * (1 + onp.cos(onp.pi * step / total_steps)))
            params = opt.step(params, grads, lr)
            step += 1
            for k, val in log.items():
                agg.setdefault(k, []).append(val)
        row = {k: float(onp.mean(v)) for k, v in agg.items()}
        clean, rob, s = quick_eval(params, Xte, Yte, cfg.eps)
        row.update(epoch=ep + 1, clean_acc=clean, pgd_acc=rob, sal_ssim_pgd=s, minutes=(time.time() - t0) / 60)
        hist.append(row)
        if verbose:
            print(f"[{cfg.name}] ep {ep + 1}/{cfg.epochs} "
                  + " ".join(f"{k}={v:.4f}" for k, v in row.items() if k not in ("epoch",)), flush=True)
        onp.savez(os.path.join(out_dir, f"{cfg.name}.npz"), *params)
        with open(os.path.join(out_dir, f"{cfg.name}.json"), "w") as fh:
            json.dump(dict(cfg=asdict(cfg), history=hist), fh, indent=1)
    return params, hist


def load_params(path):
    z = onp.load(path)
    return [z[f"arr_{i}"] for i in range(len(z.files))]
