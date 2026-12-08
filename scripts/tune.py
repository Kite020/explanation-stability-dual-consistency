"""Equal-budget hyper-parameter tuning on a held-out VALIDATION split (never the test set).

Each family gets a small grid of its consistency weights and is trained with a reduced budget
(n_train / epochs below). Selection rule (identical for every family, applied by select_tuned.py):
    among the configs whose validation PGD accuracy is within 3 points of the family's best,
    pick the one with the highest worst-case explanation SSIM under {topk, l2, struct} attacks.

usage:  python scripts/tune.py --family ours --alphas 2 8 32 --betas 0.02 0.2
        python scripts/tune.py --family egat_core --alphas 0.5 2 8
"""
import argparse
import json
import os
import sys
import time

import numpy as onp

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dualcons_np import attacks as A  # noqa: E402
from dualcons_np import evaluate as EV  # noqa: E402
from dualcons_np import explain as E  # noqa: E402
from dualcons_np import metrics as Mt  # noqa: E402
from dualcons_np import model as M  # noqa: E402
from dualcons_np import train as TR  # noqa: E402
from dualcons_np.data import default_mnist_path, get_mnist14  # noqa: E402


def val_eval(params, Xv, Yv, eps=0.1, steps=15, k=20, n_expl=120):
    r = dict(clean=float((M.predict(params, Xv) == Yv).mean()))
    r["pgd"] = EV.pgd_accuracy(params, Xv, Yv, eps, steps=10)
    ok = onp.nonzero(M.predict(params, Xv) == Yv)[0][:n_expl]
    x, y = Xv[ok], Yv[ok]
    phi0 = EV.saliency_batches(params, x, y)
    S = []
    for kind in ("topk", "l2", "struct"):
        xa = EV.attack_batches(params, x, y, kind, eps, steps, k)
        s = Mt.ssim_np(phi0, EV.saliency_batches(params, xa, y))
        r[f"ssim_{kind}"] = float(s.mean())
        S.append(s)
    r["ssim_worst"] = float(onp.min(onp.stack(S), axis=0).mean())
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True, choices=["egat_core", "ours"])
    ap.add_argument("--alphas", type=float, nargs="+", required=True)
    ap.add_argument("--betas", type=float, nargs="+", default=[0.0])
    ap.add_argument("--n_train", type=int, default=3000)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--out", default="results/tune")
    a = ap.parse_args()

    (Xtr, Ytr), _, (Xv, Yv) = get_mnist14(default_mnist_path(), 6000, 100, n_val=300)
    os.makedirs(a.out, exist_ok=True)
    for al in a.alphas:
        for be in a.betas:
            tag = f"{a.family}_a{al:g}" + (f"_b{be:g}" if a.family == "ours" else "")
            path = os.path.join(a.out, tag + ".json")
            if os.path.exists(path):
                print("skip", tag); continue
            over = dict(alpha=al, epochs=a.epochs, n_train=a.n_train)
            if a.family == "ours":
                over["beta_curv"] = be
            cfg = TR.preset(a.family, **over)
            t0 = time.time()
            params, hist = TR.train(cfg, Xtr, Ytr, Xv, Yv, os.path.join(a.out, "ckpt"), verbose=False)
            r = val_eval(params, Xv, Yv, eps=cfg.eps)
            r.update(tag=tag, family=a.family, alpha=al, beta=be, minutes=(time.time() - t0) / 60)
            print(json.dumps(r), flush=True)
            with open(path, "w") as f:
                json.dump(r, f, indent=1)


if __name__ == "__main__":
    main()
