"""Evaluation protocol (PyTorch). Same protocol and OUTPUT FORMAT as dualcons_np/evaluate.py
(eval_<name>.json + eval_<name>.npz), so scripts/make_figures.py works for both backends.

See dualcons_np/evaluate.py for the description of each block (prediction robustness, explanation
robustness under prediction-preserving attacks on a COMMON correctly-classified set, explainer
transfer, faithfulness, curvature, eps sweep).
"""
import argparse
import json
import os

import numpy as np
import torch

from . import attacks as A
from . import explainers as E
from . import metrics as Mt
from .data import load
from .models import build_model
from .train import predict

ATTACKS_MAIN = ("random", "topk", "center", "l2", "struct", "hesseig")


def sim_stats(phi0, phia, k):
    return dict(ssim=Mt.ssim(phi0, phia), msssim=Mt.msssim(phi0, phia), topk=Mt.topk_intersection(phi0, phia, k),
                spearman=Mt.spearman(phi0, phia), center=Mt.center_shift(phi0, phia), w1=Mt.w1(phi0, phia),
                l2=Mt.l2(phi0, phia))


def _batched(fn, X, Y, bs):
    return torch.cat([fn(X[i:i + bs], Y[i:i + bs]) for i in range(0, len(X), bs)])


def attack_batches(model, X, Y, kind, eps, steps, k, bs=100, seed=0):
    g = torch.Generator(device=X.device).manual_seed(seed)
    return _batched(lambda x, y: A.explanation_attack(model, x, y, kind, eps, steps=steps, k=k, generator=g), X, Y, bs)


def saliency_batches(model, X, Y, bs=200, fn=None):
    fn = fn or E.EXPLAINERS["gradient"]
    return _batched(lambda x, y: fn(model, x, y).detach(), X, Y, bs)


def pgd_accuracy(model, X, Y, eps, steps=20, bs=250):
    ok = torch.cat([A.robust_mask(model, X[i:i + bs], Y[i:i + bs], eps, steps) for i in range(0, len(X), bs)])
    return ok.float().mean().item()


def common_correct_indices(models, X, Y):
    ok = torch.ones(len(X), dtype=torch.bool, device=X.device)
    for m in models:
        ok &= predict(m, X) == Y
    return ok.nonzero().flatten().cpu().numpy()


def evaluate_model(model, X, Y, idx, eps_pred=(0.05, 0.1, 0.15), eps_expl=0.1, attacks=ATTACKS_MAIN, steps=30,
                   steps_hess=15, k=20, eps_sweep=(0.03, 0.06, 0.1, 0.15), sweep_kinds=("topk", "struct"),
                   n_faith=100, n_pgd=500, verbose=True, name=""):
    model.eval()
    res = dict(name=name, n_eval=int(len(idx)))
    res["clean_acc"] = (predict(model, X) == Y).float().mean().item()
    res["pgd_acc"] = {str(e): pgd_accuracy(model, X[:n_pgd], Y[:n_pgd], e) for e in eps_pred}
    if verbose:
        print(f"[{name}] clean={res['clean_acc']:.3f} pgd={res['pgd_acc']}", flush=True)
    ti = torch.as_tensor(idx, device=X.device)
    x, y = X[ti], Y[ti]
    phi0 = saliency_batches(model, x, y)
    per, adv = {}, {}
    for kind in attacks:
        xa = attack_batches(model, x, y, kind, eps_expl, steps_hess if kind == "hesseig" else steps, k)
        adv[kind] = xa
        s = sim_stats(phi0, saliency_batches(model, xa, y), k)
        s["linf"] = (xa - x).abs().flatten(1).amax(1).cpu().numpy()
        s["label_kept"] = (predict(model, xa) == y).float().cpu().numpy()
        per[kind] = s
        if verbose:
            print(f"[{name}]  {kind:8s} ssim={s['ssim'].mean():.3f} topk={s['topk'].mean():.3f} "
                  f"spear={s['spearman'].mean():.3f} shift={s['center'].mean():.2f}px", flush=True)
    opt = [a for a in attacks if a != "random"]
    which = np.stack([per[a]["ssim"] for a in opt]).argmin(0)
    ar = np.arange(len(x))
    per["worst"] = {m: np.stack([per[a][m] for a in opt])[which, ar] for m in
                    ("ssim", "msssim", "topk", "spearman", "center", "w1", "l2")}
    worst_x = torch.stack([adv[a] for a in opt])[torch.as_tensor(which, device=x.device), torch.arange(len(x), device=x.device)]
    adv["worst"] = worst_x
    res["worst_attack_counts"] = {a: int((which == i).sum()) for i, a in enumerate(opt)}
    res["attacks"] = {kd: {m: float(v.mean()) for m, v in s.items()} for kd, s in per.items()}

    nt, tr = min(len(x), 100), {}
    for en in ("integrated_gradients", "smoothgrad", "gradcam"):
        fn = E.EXPLAINERS[en]
        p0 = saliency_batches(model, x[:nt], y[:nt], 50, fn)
        pa = saliency_batches(model, worst_x[:nt], y[:nt], 50, fn)
        tr[en] = dict(ssim=float(Mt.ssim(p0, pa).mean()), topk=float(Mt.topk_intersection(p0, pa, k).mean()))
    res["transfer"] = tr

    nf = min(n_faith, len(x))
    d0, i0 = Mt.del_ins_curves(model, x[:nf], y[:nf], phi0[:nf])
    d1, i1 = Mt.del_ins_curves(model, worst_x[:nf], y[:nf], saliency_batches(model, worst_x[:nf], y[:nf]))
    res["faith"] = dict(del_clean=float(Mt.auc(d0).mean()), ins_clean=float(Mt.auc(i0).mean()),
                        del_adv=float(Mt.auc(d1).mean()), ins_adv=float(Mt.auc(i1).mean()))
    lam = torch.cat([E.top_eig(model, x[i:i + 100], y[i:i + 100], h=1.0, iters=5)[1] for i in range(0, len(x), 100)]).cpu().numpy()
    res["curv"] = dict(mean=float(lam.mean()), median=float(np.median(lam)), p90=float(np.percentile(lam, 90)))

    sweep = {}
    for kind in sweep_kinds:
        sweep[kind] = {}
        for e in eps_sweep:
            xa = attack_batches(model, x[:100], y[:100], kind, e, steps, k)
            pa = saliency_batches(model, xa, y[:100])
            sweep[kind][str(e)] = dict(ssim=float(Mt.ssim(phi0[:100], pa).mean()), topk=float(Mt.topk_intersection(phi0[:100], pa, k).mean()))
    res["eps_sweep"] = sweep

    arrays = dict(idx=idx, curv_lambda=lam, x=x[:16].cpu().numpy(), phi0=phi0[:16].cpu().numpy(),
                  curve_del_clean=d0.mean(1), curve_ins_clean=i0.mean(1), curve_del_adv=d1.mean(1), curve_ins_adv=i1.mean(1))
    for kind, xa in adv.items():
        arrays[f"xadv_{kind}"] = xa[:16].cpu().numpy()
        arrays[f"phiadv_{kind}"] = saliency_batches(model, xa[:16], y[:16]).cpu().numpy()
    for kind, s in per.items():
        for m, v in s.items():
            arrays[f"per_{kind}_{m}"] = np.asarray(v)
    return res, arrays


def save_eval(res, arrays, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"eval_{name}.json"), "w") as f:
        json.dump(res, f, indent=1)
    np.savez_compressed(os.path.join(out_dir, f"eval_{name}.npz"), **arrays)


def main():
    ap = argparse.ArgumentParser(description="Evaluate trained checkpoints (runs/<name>.pt) on a common correct subset.")
    ap.add_argument("--dataset", default="mnist14")
    ap.add_argument("--arch", default="smallcnn")
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    ap.add_argument("--root", default="./data")
    ap.add_argument("--n_eval", type=int, default=200)
    ap.add_argument("--eps_expl", type=float, default=0.1)
    ap.add_argument("--channels", type=int, nargs=3, default=None)
    ap.add_argument("--strides", type=int, nargs=3, default=None)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data = load(a.dataset, a.root, dev, n_train=1, n_test=1000)
    m = data["meta"]
    kw = {}
    if a.arch == "smallcnn":
        if a.channels: kw["channels"] = tuple(a.channels)
        if a.strides: kw["strides"] = tuple(a.strides)
    models = {}
    for name in a.methods:
        net = build_model(a.arch, m["in_ch"], m["size"], mean=m["mean"], std=m["std"], **kw).to(dev)
        net.load_state_dict(torch.load(os.path.join(a.runs, f"{name}.pt"), map_location=dev))
        models[name] = net.eval()
    X, Y = data["test"].all()
    idx = common_correct_indices(list(models.values()), X, Y)[:a.n_eval]
    print(f"common correctly-classified set: {len(idx)} images")
    for name, net in models.items():
        res, arrays = evaluate_model(net, X, Y, idx, eps_expl=a.eps_expl, name=name)
        save_eval(res, arrays, a.out, name)


if __name__ == "__main__":
    main()
