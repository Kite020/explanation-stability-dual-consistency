"""Figures from results/eval_*.json|npz and runs/*.json (backend-agnostic)."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R, F = "results", "docs/figures"
os.makedirs(F, exist_ok=True)
M = ["standard", "madry", "egat_core", "madry_l2", "sac_only", "sac_curv", "sac_gen", "ours"]
LAB = dict(standard="Standard", madry="Madry AT", egat_core="EGAT-core", madry_l2="Madry+L2 sal.", sac_only="SAC only",
           sac_curv="SAC+Curv", sac_gen="SAC+AttrGen", ours="Ours (Dual-Consistency)")
COL = dict(standard="#9aa0a6", madry="#6b7280", egat_core="#e07a1f", madry_l2="#d9a441", sac_only="#6fa8dc",
           sac_curv="#3d85c6", sac_gen="#2e9e8f", ours="#c0392b")
J = {m: json.load(open(f"{R}/eval_{m}.json")) for m in M}
Z = {m: np.load(f"{R}/eval_{m}.npz") for m in M}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 130})
rng = np.random.default_rng(0)


def boot(x, n=2000):
    b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def save(name):
    plt.tight_layout(); plt.savefig(f"{F}/{name}.png", bbox_inches="tight"); plt.close()


# 1 accuracy
fig, ax = plt.subplots(figsize=(9, 3.6)); w = 0.2; xs = np.arange(len(M))
for i, (lab, get) in enumerate([("clean", lambda r: r["clean_acc"]), ("PGD ε=.05", lambda r: r["pgd_acc"]["0.05"]),
                                ("PGD ε=.10", lambda r: r["pgd_acc"]["0.1"]), ("PGD ε=.15", lambda r: r["pgd_acc"]["0.15"])]):
    ax.bar(xs + (i - 1.5) * w, [get(J[m]) for m in M], w, label=lab)
ax.set_xticks(xs); ax.set_xticklabels([LAB[m].split(" (")[0] for m in M], rotation=25, ha="right"); ax.set_ylabel("accuracy"); ax.legend(ncol=4, frameon=False)
ax.set_title("Prediction accuracy (clean / PGD-20)"); save("fig_accuracy")

# 2 explanation robustness with bootstrap CI
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
for ax, met, ttl in zip(axs, ["ssim", "topk"], ["Explanation SSIM under worst attack", "Top-20 pixel overlap under worst attack"]):
    st = [boot(Z[m][f"per_worst_{met}"]) for m in M]
    ax.barh(range(len(M)), [s[0] for s in st], xerr=[[s[0] - s[1] for s in st], [s[2] - s[0] for s in st]], color=[COL[m] for m in M], capsize=2)
    ax.set_yticks(range(len(M))); ax.set_yticklabels([LAB[m] for m in M]); ax.invert_yaxis(); ax.set_xlim(0.3, 1); ax.set_title(ttl)
save("fig_expl_robustness")

# 3 per-attack heatmap
atk = ["random", "topk", "center", "l2", "struct", "hesseig", "worst"]
H = np.array([[J[m]["attacks"][a]["ssim"] for a in atk] for m in M])
fig, ax = plt.subplots(figsize=(8, 4)); im = ax.imshow(H, cmap="viridis", vmin=0.4, vmax=1)
ax.set_xticks(range(len(atk))); ax.set_xticklabels(atk); ax.set_yticks(range(len(M))); ax.set_yticklabels([LAB[m] for m in M])
for i in range(len(M)):
    for j in range(len(atk)): ax.text(j, i, f"{H[i, j]:.2f}", ha="center", va="center", color="w" if H[i, j] < 0.75 else "k", fontsize=8)
ax.set_title("Explanation SSIM per attack (higher = more stable)"); plt.colorbar(im); save("fig_attack_heatmap")

# 4 eps sweep
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for ax, kind in zip(axs, ["topk", "struct"]):
    for m in ["madry", "egat_core", "sac_gen", "ours"]:
        e = J[m]["eps_sweep"][kind]; ks = sorted(e, key=float)
        ax.plot([float(k) for k in ks], [e[k]["ssim"] for k in ks], "o-", color=COL[m], label=LAB[m])
    ax.set_title(f"{kind} attack"); ax.set_xlabel("ε (L∞)")
axs[0].set_ylabel("explanation SSIM"); axs[0].legend(frameon=False, fontsize=8); save("fig_eps_sweep")

# 5 curvature
fig, ax = plt.subplots(figsize=(8, 3.6))
d = [Z[m]["curv_lambda"] for m in M]; bp = ax.boxplot(d, vert=False, patch_artist=True, showfliers=False)
for p, m in zip(bp["boxes"], M): p.set_facecolor(COL[m])
ax.set_yticks(range(1, 9)); ax.set_yticklabels([LAB[m] for m in M]); ax.invert_yaxis(); ax.set_xlabel("top Hessian eigenvalue of saliency landscape (power iteration)")
ax.set_title("Curvature of the explanation (lower = smoother)"); save("fig_curvature")

# 6 ablation + Pareto
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
ab = ["madry", "madry_l2", "egat_core", "sac_only", "sac_curv", "sac_gen", "ours"]
axs[0].bar(range(len(ab)), [J[m]["attacks"]["worst"]["ssim"] for m in ab], color=[COL[m] for m in ab])
axs[0].set_xticks(range(len(ab))); axs[0].set_xticklabels([LAB[m].split(" (")[0] for m in ab], rotation=30, ha="right"); axs[0].set_ylim(0.4, 1); axs[0].set_title("Ablation: worst-case explanation SSIM")
for m in M: axs[1].scatter(J[m]["pgd_acc"]["0.1"], J[m]["attacks"]["worst"]["ssim"], s=70, color=COL[m]); axs[1].annotate(LAB[m].split(" (")[0], (J[m]["pgd_acc"]["0.1"], J[m]["attacks"]["worst"]["ssim"]), fontsize=7, xytext=(4, 3), textcoords="offset points")
axs[1].set_xlabel("PGD accuracy (ε=0.1)"); axs[1].set_ylabel("worst-case explanation SSIM"); axs[1].set_title("Accuracy vs explanation stability")
save("fig_ablation_pareto")

# 7 deletion / insertion
fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
for m in ["madry", "egat_core", "ours"]:
    for ax, k in zip(axs, ["del", "ins"]):
        ax.plot(np.linspace(0, 1, len(Z[m][f"curve_{k}_adv"])), Z[m][f"curve_{k}_adv"], color=COL[m], label=LAB[m].split(" (")[0])
axs[0].set_title("Deletion (adversarial inputs, lower better)"); axs[1].set_title("Insertion (adversarial inputs, higher better)"); axs[0].legend(frameon=False)
save("fig_faithfulness")

# 8 saliency grid
cols = ["madry", "egat_core", "ours"]; ex = [0, 1, 2, 3]; kinds = ["topk", "struct"]
fig, axs = plt.subplots(len(ex), 1 + len(cols) * 2, figsize=(14, 7))
for r, i in enumerate(ex):
    axs[r, 0].imshow(Z["ours"]["x"][i, 0], cmap="gray")
    c = 1
    for m in cols:
        axs[r, c].imshow(Z[m]["phi0"][i, 0], cmap="inferno"); axs[r, c + 1].imshow(Z[m]["phiadv_worst"][i, 0], cmap="inferno")
        if r == 0: axs[r, c].set_title(f"{LAB[m].split(' (')[0]}\nclean", fontsize=8); axs[r, c + 1].set_title("attacked", fontsize=8)
        c += 2
    for a in axs[r]: a.axis("off")
axs[0, 0].set_title("input", fontsize=8); plt.suptitle("Saliency before / after worst-case explanation attack (label unchanged)"); save("fig_saliency_grid")

# 9 training curves
fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
for m in ["madry", "egat_core", "sac_gen", "ours"]:
    h = json.load(open(f"runs/{m}.json"))["history"]
    axs[0].plot([r["pgd_acc"] for r in h], color=COL[m], label=LAB[m].split(" (")[0]); axs[1].plot([r["sal_ssim_pgd"] for r in h], color=COL[m])
axs[0].set_title("held-out PGD accuracy per epoch"); axs[1].set_title("saliency SSIM under PGD per epoch"); axs[0].legend(frameon=False, fontsize=8); save("fig_training")
print("figures:", sorted(os.listdir(F)))
