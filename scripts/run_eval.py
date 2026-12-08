"""Evaluate all trained methods on a COMMON correctly-classified test subset (test split used once)."""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dualcons_np import evaluate as EV
from dualcons_np import train as TR
from dualcons_np.data import default_mnist_path, get_mnist14

ap = argparse.ArgumentParser()
ap.add_argument("--methods", nargs="+", required=True)
ap.add_argument("--all", nargs="+", default=None, help="full method list defining the common set")
ap.add_argument("--n_eval", type=int, default=200)
ap.add_argument("--runs", default="runs")
ap.add_argument("--out", default="results")
a = ap.parse_args()
_, (Xte, Yte) = get_mnist14(default_mnist_path(), 4000, 1000)[:2]
allm = a.all or a.methods
P = {m: TR.load_params(os.path.join(a.runs, m + ".npz")) for m in allm}
idx = EV.common_correct_indices(list(P.values()), Xte, Yte)[:a.n_eval]
print("common set:", len(idx), flush=True)
for m in a.methods:
    res, arr = EV.evaluate_model(P[m], Xte, Yte, idx, name=m)
    EV.save_eval(res, arr, a.out, m)
