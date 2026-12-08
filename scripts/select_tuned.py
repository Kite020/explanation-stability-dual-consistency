"""Equal-budget hyper-parameter selection on the VALIDATION split (never the test set).

Rule (identical for both families; the one declared in scripts/tune.py BEFORE results were seen):
among configs whose validation PGD accuracy is within --pgd_tol (3 points) of the family's best,
pick the one with the highest worst-case explanation SSIM under attack. Writes results/tuned.json.
"""
import argparse, glob, json, os

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="results/tune")
ap.add_argument("--pgd_tol", type=float, default=0.03)
a = ap.parse_args()
rows = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(a.dir, "*.json")))]
best = {}
for fam in ("egat_core", "ours"):
    R = [r for r in rows if r["family"] == fam]
    top = max(r["pgd"] for r in R)
    ok = [r for r in R if r["pgd"] >= top - a.pgd_tol]
    best[fam] = max(ok, key=lambda r: r["ssim_worst"])
    print(f"{fam}: {len(R)} configs ->", best[fam]["tag"], {k: round(best[fam][k], 3) for k in ("clean", "pgd", "ssim_worst")})
out = dict(egat_core=dict(alpha=best["egat_core"]["alpha"]),
           ours=dict(alpha=best["ours"]["alpha"], beta=best["ours"]["beta"]),
           rule=f"max worst-case SSIM among configs within {a.pgd_tol} PGD-acc of family best", table=rows)
json.dump(out, open("results/tuned.json", "w"), indent=1)
