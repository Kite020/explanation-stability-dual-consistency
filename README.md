# Dual-Consistency Defense: explanation stability under adversarial attack

Implementation of the solution proposed in the project PDF to the two gaps of EGAT (Explanation-Guided Adversarial Training):
**Gap 1** pixel-wise L2 saliency loss ignores spatial structure -> **Structural Attribution Consistency (SAC)**: MS-SSIM + sliced Wasserstein-1.
**Gap 2** vulnerability to second-order (Hessian) attribution attacks -> **attribution-aware adversarial generator** + **Hessian spectral-norm (curvature) penalty**.
`L = CE(f(x_adv),y) + alpha*L_SAC + beta*L_Curv`, trained by double back-propagation through the saliency map.

## Layout
- `dualcons_np/` NumPy + HIPS-autograd reference. **This is what produced every number below.**
- `dualcons/` PyTorch port (SmallCNN, ResNet18-GN, MNIST/CIFAR-10 loaders, CLI). **Not executed in the authoring environment (torch was not installable);** validate it with `tests/test_parity.py` (compares to float64 reference vectors, including parameter gradients through saliency maps).
- `tests/test_reference.py` (11 passing tests: SSIM vs scikit-image, W1 vs SciPy/exact OT, double-backprop gradcheck, Hessian power iteration vs exact, attack constraints).
- `scripts/` tune -> select_tuned -> run_final -> run_eval -> make_figures. `results/`, `docs/figures/`, `logs/`.

## Run
```
export AUTOGRAD_SRC=<path to cloned HIPS/autograd>
python scripts/tune.py --family ours --alphas 2 8 32 --betas 0.02 0.2 ; python scripts/tune.py --family egat_core --alphas 0.5 2 8
python scripts/select_tuned.py
python scripts/run_final.py --methods standard madry egat_core madry_l2 sac_only sac_curv sac_gen ours
python scripts/run_eval.py --all standard madry egat_core madry_l2 sac_only sac_curv sac_gen ours --methods standard madry egat_core madry_l2 sac_only sac_curv sac_gen ours
python scripts/make_figures.py
# PyTorch: python tests/make_parity_vectors.py (needs reference) ; pytest tests/test_parity.py ; python -m dualcons.train --method ours --alpha 2 --beta_curv 0.2
```

## Results (MNIST 14x14, softplus CNN, single seed, 200 common correctly-classified test images, eps_expl=0.1 Linf, label-preserving attacks)
| method | clean | PGD acc (eps=.1) | worst-case expl. SSIM | worst-case top-20 | struct-attack SSIM | Hessian-attack SSIM | mean top Hessian eig. |
|---|---|---|---|---|---|---|---|
| standard | 0.958 | 0.286 | 0.553 | 0.551 | 0.601 | 0.675 | 5.06 |
| madry | 0.963 | 0.850 | 0.503 | 0.624 | 0.564 | 0.665 | 2.93 |
| egat_core | 0.949 | 0.770 | 0.880 | 0.816 | 0.906 | 0.933 | 1.51 |
| madry_l2 | 0.956 | 0.790 | 0.832 | 0.791 | 0.860 | 0.904 | 1.89 |
| sac_only | 0.961 | 0.808 | 0.818 | 0.810 | 0.845 | 0.898 | 1.96 |
| sac_curv | 0.953 | 0.782 | 0.897 | 0.865 | 0.915 | 0.946 | 0.78 |
| sac_gen | 0.961 | 0.800 | 0.882 | 0.847 | 0.902 | 0.935 | 1.58 |
| ours | 0.952 | 0.772 | 0.914 | 0.871 | 0.930 | 0.954 | 0.75 |

Paired bootstrap (200 images): Ours - EGAT-core worst-case SSIM = +0.034 (95% CI 0.028..0.039); SAC+Curv - SAC-only = +0.079 (0.073..0.085).

## Honest notes
- Numbers are **measured**, small-scale, single seed, one dataset. The PDF's results table (e.g. 56.8% robust acc., 0.89 SSIM) are projected targets, not comparable; do not cite them as results. CIs reflect image sampling only, not seed variance.
- Madry AT has the best PGD accuracy (0.85); the dual-consistency models trade ~8 points of PGD accuracy for far more stable explanations. At matched PGD accuracy, Ours (0.772) ~ EGAT-core (0.770) but with higher explanation stability.
- Ablation: SAC alone did **not** beat EGAT-core (0.818 vs 0.880); gains come from the curvature penalty (+0.079) and the attribution-aware generator (+0.064). Gap 2 (Hessian vulnerability) is supported: curvature penalty halves the saliency Hessian eigenvalue, improving robustness to every attack.
- EGAT-core is a re-implementation of the core (CE + KL + saliency-L2); it omits EGL masks and mixup and uses gradient saliency instead of Grad-CAM. Hyper-parameters tuned on a validation split with an equal grid budget, rule fixed before results.
- The "+37% OOD robustness" in the PDF mislabels the EGAT abstract ("+37% clean and adversarial accuracy on OOD benchmarks"). Tian 2023 and Zhao 2024 citations were not verified.
- Training budget: 4000 train images, 10 epochs, PGD-5 in training, evaluation PGD-20/30 steps.
