"""Training (PyTorch) — same loss assembly as dualcons_np/train.py.

method       adversary           loss
standard     none                CE(x)
madry        PGD (CE)            CE(x_adv)
egat_core    PGD (CE)            CE(x) + l_kl*KL(f(x)||f(x_adv)) + alpha*||Phi(x)-Phi(x_adv)||_2
sac_only     PGD (CE)            CE(x_adv) + alpha*L_SAC
sac_curv     PGD (CE)            CE(x_adv) + alpha*L_SAC + beta*L_Curv
sac_gen      attribution-aware   CE(x_adv) + alpha*L_SAC
ours         attribution-aware   CE(x_adv) + alpha*L_SAC + beta*L_Curv        (Dual-Consistency defense)

CLI:  python -m dualcons.train --dataset mnist14 --arch smallcnn --method ours --alpha 8 --beta 0.02
"""
import argparse
import json
import os
import time
from dataclasses import asdict, dataclass, fields

import torch

from . import attacks as A
from . import explainers as E
from . import losses as L
from .data import load
from .models import build_model


@dataclass
class TrainCfg:
    name: str = "madry"
    adv: str = "pgd"          # none | pgd | attr
    egat: bool = False
    attr: str = "none"        # none | l2 | ssim | sac
    alpha: float = 1.0
    gamma: float = 2.0
    l_kl: float = 1.0
    beta_curv: float = 0.0
    curv_h: float = 1.0
    curv_iters: int = 2
    mu: float = 1.0
    eps: float = 0.1
    pgd_steps: int = 5
    epochs: int = 12
    batch: int = 64
    lr: float = 2e-3
    seed: int = 0
    win: int = 5
    sigma: float = 1.0
    scales: int = 2
    clip: float = 5.0


PRESETS = {
    "standard": dict(adv="none"),
    "madry": dict(adv="pgd"),
    "egat_core": dict(adv="pgd", egat=True, attr="l2", alpha=0.5, l_kl=1.0),
    "madry_l2": dict(adv="pgd", attr="l2", alpha=0.5),
    "sac_only": dict(adv="pgd", attr="sac", alpha=1.0),
    "sac_curv": dict(adv="pgd", attr="sac", alpha=1.0, beta_curv=0.05),
    "sac_gen": dict(adv="attr", attr="sac", alpha=1.0),
    "ours": dict(adv="attr", attr="sac", alpha=1.0, beta_curv=0.05),
}


def preset(name, **over):
    kw = dict(PRESETS[name]); kw.update(over)
    return TrainCfg(name=name, **kw)


def make_adv(cfg, model, x, y, gen=None):
    if cfg.adv == "none":
        return x
    alpha = 2.5 * cfg.eps / cfg.pgd_steps
    if cfg.adv == "pgd":
        return A.pgd_ce(model, x, y, cfg.eps, alpha, cfg.pgd_steps, True, gen)
    return A.pgd_attr(model, x, y, cfg.eps, alpha, cfg.pgd_steps, cfg.mu, cfg.gamma, True, gen,
                      cfg.win, cfg.sigma, cfg.scales)


def compute_loss(model, cfg, x, xa, y, v):
    """returns (total, dict of float terms)."""
    B = x.shape[0]
    log = {}
    lg_a = model(xa)
    if cfg.egat:
        lg_c = model(x)
        l_cls, l_kl = L.ce(lg_c, y).mean(), L.kl_clean_adv(lg_c, lg_a).mean()
        total = l_cls + cfg.l_kl * l_kl
        log.update(ce_clean=l_cls.item(), kl=l_kl.item())
    else:
        l_ce = L.ce(lg_a, y).mean()
        total = l_ce
        log["ce_adv"] = l_ce.item()
    need_sal, need_curv = cfg.attr != "none", cfg.beta_curv > 0
    if need_sal or need_curv:
        xs = [x]
        if need_sal:
            xs.append(xa)
        if need_curv:
            xs.append(x + cfg.curv_h * v)
        X, Y = torch.cat(xs), torch.cat([y] * len(xs))
        G = E.raw_grad(model, X, Y, create_graph=True)
        g_x = G[:B]
        if need_sal:
            phi, phia = E.sal_from_raw(g_x), E.sal_from_raw(G[B:2 * B])
            if cfg.attr == "l2":
                t = L.l2_sal(phi, phia).mean()
                log["l2_sal"] = t.item()
            else:
                ms = 1.0 - L.msssim(phi, phia, cfg.win, cfg.sigma, cfg.scales).mean()
                log["1-msssim"] = ms.item()
                t = ms
                if cfg.attr == "sac":
                    w1 = L.w1_axes(E.mass(phi), E.mass(phia)).mean()
                    log["w1"] = w1.item()
                    t = ms + cfg.gamma * w1
            total = total + cfg.alpha * t
        if need_curv:
            d = (G[-B:] - g_x) / cfg.curv_h
            cv = d.pow(2).sum(dim=(1, 2, 3)).mean()
            log["curv"] = cv.item()
            total = total + cfg.beta_curv * cv
    log["total"] = total.item()
    return total, log


@torch.no_grad()
def predict(model, x, bs=500):
    return torch.cat([model(x[i:i + bs]).argmax(1) for i in range(0, len(x), bs)])


def quick_eval(model, X, Y, eps, n=300):
    X, Y = X[:n], Y[:n]
    clean = (predict(model, X) == Y).float().mean().item()
    xa = A.pgd_ce(model, X, Y, eps, 2.5 * eps / 10, 10)
    rob = (predict(model, xa) == Y).float().mean().item()
    ssim = L.ssim(E.saliency(model, X, Y).detach(), E.saliency(model, xa, Y).detach()).mean().item()
    return clean, rob, ssim


def train(model, cfg, split_train, split_test, out_dir, device, verbose=True):
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(cfg.seed)
    gen = torch.Generator(device=device).manual_seed(cfg.seed)
    model.to(device).train()
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    nb = len(split_train) // cfg.batch
    total_steps, step, hist, t0 = cfg.epochs * nb, 0, [], time.time()
    Xte, Yte = split_test.all(300)
    for ep in range(cfg.epochs):
        perm = torch.randperm(len(split_train), device=device)
        agg = {}
        for b in range(nb):
            x, y = split_train.batch(perm[b * cfg.batch:(b + 1) * cfg.batch])
            xa = make_adv(cfg, model, x, y, gen)
            v = None
            if cfg.beta_curv > 0:
                v, _ = E.top_eig(model, x, y, h=cfg.curv_h, iters=cfg.curv_iters, generator=gen)
            loss, log = compute_loss(model, cfg, x, xa, y, v)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
            for gp in opt.param_groups:
                gp["lr"] = cfg.lr * (0.1 + 0.9 * 0.5 * (1 + torch.cos(torch.tensor(torch.pi * step / total_steps)).item()))
            opt.step()
            step += 1
            for k, val in log.items():
                agg.setdefault(k, []).append(val)
        model.eval()
        clean, rob, s = quick_eval(model, Xte, Yte, cfg.eps)
        model.train()
        row = {k: sum(v) / len(v) for k, v in agg.items()}
        row.update(epoch=ep + 1, clean_acc=clean, pgd_acc=rob, sal_ssim_pgd=s, minutes=(time.time() - t0) / 60)
        hist.append(row)
        if verbose:
            print(f"[{cfg.name}] ep {ep + 1}/{cfg.epochs} " + " ".join(f"{k}={v:.4f}" for k, v in row.items() if k != "epoch"), flush=True)
        torch.save(model.state_dict(), os.path.join(out_dir, f"{cfg.name}.pt"))
        with open(os.path.join(out_dir, f"{cfg.name}.json"), "w") as f:
            json.dump(dict(cfg=asdict(cfg), history=hist), f, indent=1)
    return hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mnist14", choices=["mnist14", "cifar10"])
    ap.add_argument("--arch", default="smallcnn", choices=["smallcnn", "resnet18gn"])
    ap.add_argument("--method", default="ours", choices=list(PRESETS))
    ap.add_argument("--out", default="runs")
    ap.add_argument("--root", default="./data")
    ap.add_argument("--n_train", type=int, default=None)
    ap.add_argument("--channels", type=int, nargs=3, default=None)
    ap.add_argument("--strides", type=int, nargs=3, default=None)
    for f in fields(TrainCfg):
        if f.name in ("name", "adv", "egat", "attr"):
            continue
        ap.add_argument(f"--{f.name}", type=type(f.default), default=None)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    over = {f.name: getattr(a, f.name) for f in fields(TrainCfg)
            if f.name not in ("name", "adv", "egat", "attr") and getattr(a, f.name) is not None}
    cfg = preset(a.method, **over)
    data = load(a.dataset, a.root, dev, a.n_train, 1000, seed=cfg.seed)
    m = data["meta"]
    kw = {}
    if a.arch == "smallcnn":
        if a.channels: kw["channels"] = tuple(a.channels)
        if a.strides: kw["strides"] = tuple(a.strides)
    model = build_model(a.arch, m["in_ch"], m["size"], mean=m["mean"], std=m["std"], **kw)
    train(model, cfg, data["train"], data["test"], a.out, dev)


if __name__ == "__main__":
    main()
