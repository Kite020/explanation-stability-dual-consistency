"""Train the 8 methods with the tuned weights (results/tuned.json).
usage: python scripts/run_final.py --methods standard madry egat_core madry_l2   (process A)
       python scripts/run_final.py --methods sac_only sac_curv sac_gen ours      (process B)
Ablations reuse Ours' tuned alpha (and beta where the method has a curvature term); madry_l2 reuses EGAT's alpha."""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dualcons_np import train as TR
from dualcons_np.data import default_mnist_path, get_mnist14

ap = argparse.ArgumentParser()
ap.add_argument("--methods", nargs="+", required=True)
ap.add_argument("--n_train", type=int, default=4000)
ap.add_argument("--epochs", type=int, default=10)
ap.add_argument("--out", default="runs")
a = ap.parse_args()
T = json.load(open("results/tuned.json"))
(Xtr, Ytr), (Xte, Yte) = get_mnist14(default_mnist_path(), a.n_train, 1000, n_val=0)[:2]
for m in a.methods:
    over = dict(n_train=a.n_train, epochs=a.epochs)
    if m == "egat_core":
        over["alpha"] = T["egat_core"]["alpha"]
    elif m == "madry_l2":
        over["alpha"] = T["egat_core"]["alpha"]
    elif m in ("sac_only", "sac_gen", "sac_curv", "ours"):
        over["alpha"] = T["ours"]["alpha"]
        if m in ("sac_curv", "ours"):
            over["beta_curv"] = T["ours"]["beta"]
    jf = os.path.join(a.out, m + ".json")
    if os.path.exists(jf) and len(json.load(open(jf))["history"]) >= a.epochs:
        print("skip (complete)", m); continue
    TR.train(TR.preset(m, **over), Xtr, Ytr, Xte, Yte, a.out)
