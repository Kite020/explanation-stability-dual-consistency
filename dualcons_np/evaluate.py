"""Evaluation protocol.

Prediction robustness : clean accuracy, worst-case-of-{CE-PGD-20, margin-PGD-20} accuracy at several eps.
Explanation robustness: on a COMMON set of test images that every model classifies correctly
    (so no model is advantaged by an easier/harder sample set), run each prediction-preserving
    explanation attack (random, topk, center, l2, struct, hesseig) and measure
        SSIM, MS-SSIM, top-k intersection, Spearman rank-correlation, centre-of-mass shift (px),
        W1 (sliced), L2 between Phi(x) and Phi(x_adv).
    `worst` = for every image the attack that produced the lowest SSIM.
Explainer transfer    : attacks are crafted against the gradient saliency; we then measure how
    much Integrated Gradients / SmoothGrad / Grad-CAM change on the same attacked images.
Faithfulness          : deletion / insertion AUC of Phi(x) on x and of Phi(x_adv) on x_adv.
Curvature             : dominant Hessian eigenvalue of the class score (power iteration), per image.
"""
import json
import os

import numpy as onp

from . import attacks as A
from . import explain as E
from . import metrics as Mt
from . import model as M

ATTACKS_MAIN = ("random", "topk", "center", "l2", "struct", "hesseig")


def sim_stats(phi0, phia, k):
    return dict(
        ssim=Mt.ssim_np(phi0, phia),
        msssim=Mt.msssim_np(phi0, phia),
        topk=Mt.topk_intersection(phi0, phia, k),
        spearman=Mt.spearman(phi0, phia),
        center=Mt.center_shift(phi0, phia),
        w1=Mt.w1_np(phi0, phia),
        l2=Mt.l2_np(phi0, phia),
    )


def attack_batches(params, X, Y, kind, eps, steps, k, bs=100, seed=0):
    out = []
    for i in range(0, len(X), bs):
        x, y = X[i:i + bs], Y[i:i + bs]
        out.append(A.explanation_attack(params, x, E.onehot(y), kind, eps, steps=steps, k=k, seed=seed + i))
    return onp.concatenate(out)


def saliency_batches(params, X, Y, bs=200, fn=None):
    fn = fn or E.EXPLAINERS["gradient"]
    return onp.concatenate([fn(params, X[i:i + bs], E.onehot(Y[i:i + bs])) for i in range(0, len(X), bs)])


def pgd_accuracy(params, X, Y, eps, steps=20, bs=250):
    ok = onp.concatenate([A.robust_pred(params, X[i:i + bs], Y[i:i + bs], eps, steps) for i in range(0, len(X), bs)])
    return float(ok.mean())


def common_correct_indices(models, X, Y):
    ok = onp.ones(len(X), dtype=bool)
    for p in models:
        ok &= M.predict(p, X) == Y
    return onp.nonzero(ok)[0]


def evaluate_model(params, X, Y, idx, eps_pred=(0.05, 0.1, 0.15), eps_expl=0.1, attacks=ATTACKS_MAIN,
                   steps=30, steps_hess=15, k=20, eps_sweep=(0.03, 0.06, 0.1, 0.15), sweep_kinds=("topk", "struct"),
                   n_faith=100, n_pgd=500, verbose=True, name=""):
    res = dict(name=name, n_eval=int(len(idx)))
    res["clean_acc"] = float((M.predict(params, X) == Y).mean())
    res["pgd_acc"] = {str(e): pgd_accuracy(params, X[:n_pgd], Y[:n_pgd], e) for e in eps_pred}
    if verbose:
        print(f"[{name}] clean={res['clean_acc']:.3f} pgd={res['pgd_acc']}", flush=True)

    x, y = X[idx], Y[idx]
    oh = E.onehot(y)
    phi0 = saliency_batches(params, x, y)
    per, adv = {}, {}
    for kind in attacks:
        st = steps_hess if kind == "hesseig" else steps
        xa = attack_batches(params, x, y, kind, eps_expl, st, k)
        adv[kind] = xa
        phia = saliency_batches(params, xa, y)
        s = sim_stats(phi0, phia, k)
        s["linf"] = onp.abs(xa - x).reshape(len(x), -1).max(1)
        s["label_kept"] = (M.predict(params, xa) == y).astype(float)
        per[kind] = s
        if verbose:
            print(f"[{name}]  {kind:8s} ssim={s['ssim'].mean():.3f} topk={s['topk'].mean():.3f} "
                  f"spear={s['spearman'].mean():.3f} shift={s['center'].mean():.2f}px", flush=True)
    # worst case per image over the optimised attacks
    opt = [a for a in attacks if a != "random"]
    S = onp.stack([per[a]["ssim"] for a in opt])           # (A,N)
    which = S.argmin(0)
    worst = {m: onp.stack([per[a][m] for a in opt])[which, onp.arange(len(x))] for m in
             ("ssim", "msssim", "topk", "spearman", "center", "w1", "l2")}
    worst_x = onp.stack([adv[a] for a in opt])[which, onp.arange(len(x))]
    per["worst"] = worst
    adv["worst"] = worst_x
    res["worst_attack_counts"] = {a: int((which == i).sum()) for i, a in enumerate(opt)}

    res["attacks"] = {kd: {m: float(v.mean()) for m, v in s.items()} for kd, s in per.items()}

    # explainer transfer (attacked images from the gradient-saliency adversaries; worst case)
    tr = {}
    nt = min(len(x), 100)
    for ename in ("integrated_gradients", "smoothgrad", "gradcam"):
        fn = E.EXPLAINERS[ename]
        p0 = saliency_batches(params, x[:nt], y[:nt], bs=50, fn=fn)
        pa = saliency_batches(params, worst_x[:nt], y[:nt], bs=50, fn=fn)
        tr[ename] = dict(ssim=float(Mt.ssim_np(p0, pa).mean()), topk=float(Mt.topk_intersection(p0, pa, k).mean()))
    res["transfer"] = tr

    # faithfulness
    nf = min(n_faith, len(x))
    d0, i0 = Mt.del_ins_curves(params, x[:nf], y[:nf], phi0[:nf])
    phia_w = saliency_batches(params, worst_x[:nf], y[:nf])
    d1, i1 = Mt.del_ins_curves(params, worst_x[:nf], y[:nf], phia_w)
    res["faith"] = dict(del_clean=float(Mt.auc(d0).mean()), ins_clean=float(Mt.auc(i0).mean()),
                        del_adv=float(Mt.auc(d1).mean()), ins_adv=float(Mt.auc(i1).mean()))
    curves = dict(del_clean=d0.mean(1), ins_clean=i0.mean(1), del_adv=d1.mean(1), ins_adv=i1.mean(1))

    # curvature of the class score
    lam = onp.concatenate([E.top_eig(params, x[i:i + 100], oh[i:i + 100], h=1.0, iters=5)[1] for i in range(0, len(x), 100)])
    res["curv"] = dict(mean=float(lam.mean()), median=float(onp.median(lam)), p90=float(onp.percentile(lam, 90)))

    # eps sweep of the explanation attacks
    sweep = {}
    for kind in sweep_kinds:
        sweep[kind] = {}
        for e in eps_sweep:
            xa = attack_batches(params, x[:100], y[:100], kind, e, steps, k)
            pa = saliency_batches(params, xa, y[:100])
            sweep[kind][str(e)] = dict(ssim=float(Mt.ssim_np(phi0[:100], pa).mean()),
                                       topk=float(Mt.topk_intersection(phi0[:100], pa, k).mean()))
    res["eps_sweep"] = sweep

    arrays = dict(idx=idx, curv_lambda=lam, x=x[:16], phi0=phi0[:16], **{f"curve_{k_}": v for k_, v in curves.items()})
    for kind, xa in adv.items():
        arrays[f"xadv_{kind}"] = xa[:16]
        arrays[f"phiadv_{kind}"] = saliency_batches(params, xa[:16], y[:16])
    for kind, s in per.items():
        for m, v in s.items():
            arrays[f"per_{kind}_{m}"] = v
    return res, arrays


def save_eval(res, arrays, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"eval_{name}.json"), "w") as f:
        json.dump(res, f, indent=1)
    onp.savez_compressed(os.path.join(out_dir, f"eval_{name}.npz"), **arrays)
