# Does the Explanation Stay Stable? A Dual-Consistency Defense
 
> Explanation stability under adversarial attack: a structure-aware saliency loss, an explanation-aware attacker and a curvature penalty, built on the gaps of EGAT (Explanation-Guided Adversarial Training).
 
---
 
## Contents
- [The idea](#the-idea)
- [Method](#method)
- [Attacks used](#attacks-used)
- [Results](#results)
- [Repository layout](#repository-layout)
- [Quick start](#quick-start)
- [Reproducing everything](#reproducing-everything)
- [Limitations](#limitations)
- [Base paper and references](#base-paper-and-references)
- [License](#license)
 
---
 
## The idea
 
Adversarial training makes a model keep its **prediction** under attack. It does not make its **explanation** (the saliency map) keep its shape. In our experiments, Madry adversarial training raised accuracy under PGD from 0.29 to 0.85, while the worst-case explanation similarity stayed at about 0.50.
 
The base paper, **EGAT** ([arXiv 2603.01938](https://arxiv.org/abs/2603.01938)), trains the model so that Grad-CAM maps stay close under attack. Reading its framework we found two gaps:
 
| | Gap in EGAT | Why it matters |
|---|---|---|
| **Gap 1** | Clean and attacked maps are compared with a **pixel-wise L2** loss. | L2 sees pixels, not shapes, and saturates once two blobs stop overlapping. |
| **Gap 2** | The training attack (PGD) only maximises **classification loss**. | The model never sees attacks that move the explanation while the label stays the same, for example along the top Hessian direction of the class score. |
 
We respond with a **Dual-Consistency Defense**, one fix for each gap.
 
## Method
 
```
L = CE( f(x_adv), y )  +  α · L_SAC  +  β · L_Curv
```
 
| Component | Fixes | What it does |
|---|---|---|
| **SAC**, structural attribution consistency | Gap 1 | `L_SAC = (1 − MS-SSIM) + γ · W₁`. MS-SSIM (2 scales, 5×5 Gaussian window) compares local structure of the clean and attacked maps. The sliced Wasserstein-1 term measures how far the attention mass moved, and keeps growing where L2 saturates. |
| **Attribution-aware attacker** | Gap 2 | Training attack that ascends `CE + μ · D_SAC` through the saliency map (second-order), so training sees explanation attacks. |
| **Curvature penalty** | Gap 2 | `L_Curv = E‖H v‖²`, where `v` is the top Hessian direction of the class score, found by 2 power-iteration steps with finite-difference Hessian-vector products. It flattens the score where explanations are most fragile. |
 
Implementation notes:
- The network is a **softplus CNN** (β = 10). A ReLU network has a zero Hessian almost everywhere, so the second-order parts would be empty. Every method uses the same softplus network.
- Saliency is the gradient saliency `|∂S_y/∂x|`, max-normalised, and training back-propagates **through** it (double back-propagation).
- Training setting: MNIST downscaled to 14×14, 4,000 training images, 10 epochs, batch 64, Adam (lr 2e-3, cosine decay), PGD-5 in training, ε = 0.1 (L∞). Tuned values: α = 2, β = 0.2 for ours.
 
## Attacks used
 
Ten attacks in three families, all with ε = 0.1 (L∞) unless noted.
 
| Family | Attacks |
|---|---|
| **Label attacks** (accuracy under attack) | FGSM, MI-FGSM (10 steps, momentum 1.0), PGD-20 on cross-entropy, PGD-20 on the margin loss (guards against gradient masking) |
| **Explanation attacks** (label-preserving, best iterate kept) | random noise, top-k (k = 20), centre-of-mass, L2 map distance |
| **Adaptive / second-order** | structural attack on our own metric, Hessian-eigenvector walk |
 
Fairness rules: explanation attacks only count iterates whose predicted label is unchanged. The **worst case** is, per image, the lowest SSIM over the five optimised explanation attacks, measured on the same 200 test images that every model classifies correctly. Label-attack accuracy uses the first 500 test images.
 
## Results
 
Eight methods were compared: `standard` (no defense), `madry` (PGD adversarial training), `egat_core` (our simplified re-implementation of EGAT's core loss), `madry_l2`, three ablations (`sac_only`, `sac_curv`, `sac_gen`) and `ours` (full method).
 
### Main table
 
| method | clean | PGD acc (ε=.1) | worst-case expl. SSIM ↑ | worst-case top-20 ↑ | structural-attack SSIM ↑ | Hessian-attack SSIM ↑ | mean top Hessian eig. ↓ |
|---|---|---|---|---|---|---|---|
| standard | 0.958 | 0.286 | 0.553 | 0.551 | 0.601 | 0.675 | 5.06 |
| madry | 0.963 | **0.850** | 0.503 | 0.624 | 0.564 | 0.665 | 2.93 |
| egat_core | 0.949 | 0.770 | 0.880 | 0.816 | 0.906 | 0.933 | 1.51 |
| madry_l2 | 0.956 | 0.790 | 0.832 | 0.791 | 0.860 | 0.904 | 1.89 |
| sac_only | 0.961 | 0.808 | 0.818 | 0.810 | 0.845 | 0.898 | 1.96 |
| sac_curv | 0.953 | 0.782 | 0.897 | 0.865 | 0.915 | 0.946 | 0.78 |
| sac_gen | 0.961 | 0.800 | 0.882 | 0.847 | 0.902 | 0.935 | 1.58 |
| **ours** | 0.952 | 0.772 | **0.914** | **0.871** | **0.930** | **0.954** | **0.75** |
 
Paired bootstrap (200 images, 5,000 resamples), worst-case SSIM:
- ours − egat_core: **+0.034** (95% CI 0.029 to 0.038)
- sac_curv − sac_only: **+0.079** (0.073 to 0.085)
- sac_gen − sac_only: **+0.064** (0.059 to 0.070)
- ours − madry: **+0.411** (0.397 to 0.424)
 
These intervals reflect sampling of the 200 images only, not variation between training seeds.
 
### Accuracy under label attacks (first 500 test images)
 
| method | FGSM .10 | MI-FGSM .10 | PGD .10 | FGSM .15 | MI-FGSM .15 | PGD .15 |
|---|---|---|---|---|---|---|
| standard | 0.332 | 0.312 | 0.286 | 0.102 | 0.062 | 0.038 |
| madry | **0.880** | **0.868** | **0.850** | **0.808** | **0.740** | **0.626** |
| egat_core | 0.810 | 0.804 | 0.770 | 0.630 | 0.618 | 0.542 |
| ours | 0.800 | 0.798 | 0.772 | 0.656 | 0.642 | 0.552 |
 
(All eight methods are in `docs/figures/fig_label_attacks.png` and in `results/*.json`.) `PGD` means the model survives both PGD-CE and PGD-margin.
 
### Explanation similarity per attack (SSIM, ours)
 
| random | top-k | centre-of-mass | L2 | structural | Hessian walk |
|---|---|---|---|---|---|
| 0.978 | 0.946 | 0.957 | 0.916 | 0.930 | 0.954 |
 
Ours is the best of the eight methods under all six explanation attacks. The plain **L2 attack is the strongest** against every model, including ours.
 
### Figures
 
| | |
|---|---|
| ![saliency grid](slides/figures/saliency_grid.png) | ![eps sweep](slides/figures/eps_sweep.png) |
| *Saliency maps, clean vs. attacked, three methods* | *Explanation similarity as the attack budget grows* |
| ![curvature](slides/figures/curvature_bars.png) | ![trade-off](slides/figures/scatter_tradeoff.png) |
| *Mean top Hessian eigenvalue per method* | *Accuracy under attack vs. explanation stability* |
 
More figures (faithfulness, ablation Pareto, attack heatmap, training curves) are in [`docs/figures/`](docs/figures/).
 
### Other checks
- **Faithfulness** (deletion AUC, lower is better): madry 0.193, egat_core 0.202, ours **0.152**. Insertion AUC (higher is better): 0.903, 0.846, 0.847. So the result is mixed, not a clean win.
- **Transfer to other explainers:** SSIM of attacked vs. clean maps for ours is 0.917 (Integrated Gradients), 0.931 (SmoothGrad), 0.92 (Grad-CAM).
 
## Repository layout
 
```
.
├── dualcons_np/        NumPy + autograd reference implementation. Produced every number above.
│   ├── model.py            softplus CNN
│   ├── explain.py          gradient saliency (differentiable), IG, SmoothGrad, Grad-CAM
│   ├── losses.py           SAC (MS-SSIM + sliced W1), curvature penalty, EGAT-core loss
│   ├── attacks.py          FGSM, MI-FGSM, PGD, explanation attacks, attribution-aware attacker
│   ├── metrics.py          SSIM, top-k overlap, Spearman, W1, deletion/insertion AUC
│   ├── train.py / evaluate.py / data.py
├── dualcons/           PyTorch port (SmallCNN, ResNet18-GN, MNIST / CIFAR-10 loaders, CLI). NOT executed yet.
├── tests/              13 reference tests (SSIM vs scikit-image, W1 vs SciPy, gradient checks, attack constraints)
├── scripts/            tune -> select_tuned -> run_final -> run_eval -> make_figures -> make_slide_assets
├── results/            evaluation JSON / npz for all 8 methods, tuned hyper-parameters
├── runs/               trained model weights
├── docs/figures/       result figures
├── slides/             LaTeX Beamer presentation (main.tex, main.pdf)
├── data/               MNIST (mnist.pkl.gz)
└── third_party/        bundled copy of autograd (MIT licence)
```
 
## Quick start
 
Python 3.9+ is recommended. MNIST and `autograd` are bundled, so nothing needs downloading.
 
```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
pip install numpy scipy matplotlib scikit-image pytest
 
python -m pytest -q tests/test_reference.py      # 13 tests, about 3 seconds
```
 
Trained models are in `runs/` and results are in `results/`, so you can look at the results and regenerate the figures without any training:
 
```bash
python scripts/make_figures.py
python scripts/bootstrap_ci.py                   # paired bootstrap confidence intervals
```
 
## Reproducing everything
 
```bash
# 1. (optional) hyper-parameter search on a validation split
python scripts/tune.py --family ours --alphas 2 8 32 --betas 0.02 0.2
python scripts/tune.py --family egat_core --alphas 0.5 2 8
python scripts/select_tuned.py                   # writes results/tuned.json
 
# 2. train all eight models (about 15 minutes on 2 CPU cores, run as two processes)
python scripts/run_final.py --methods standard madry egat_core madry_l2 sac_only sac_curv sac_gen ours
 
# 3. evaluate against all attacks
python scripts/run_eval.py --all standard madry egat_core madry_l2 sac_only sac_curv sac_gen ours \
       --methods standard madry egat_core madry_l2 sac_only sac_curv sac_gen ours
 
# 4. figures, confidence intervals, slides
python scripts/make_figures.py
python scripts/bootstrap_ci.py
python scripts/make_slide_assets.py && (cd slides && pdflatex main.tex && pdflatex main.tex)
```
 
Training and evaluation are deterministic given the seeds: retraining all eight models gave bit-identical weights and identical results. The tuning grid was not re-run; its outcome is fixed in `results/tuned.json`.
 
**PyTorch port (untested).** `dualcons/` is a PyTorch version intended for CIFAR-10 and ResNet. It was syntax-checked but never executed, because PyTorch could not be installed in the authoring environment. Validate it first with `python tests/make_parity_vectors.py && pytest tests/test_parity.py`, then try `python -m dualcons.train --method ours --alpha 2 --beta_curv 0.2`.
 
## Limitations
 
Please read these before citing any number.
 
- **Small scale.** MNIST at 14×14, 4,000 training images, a small CNN, **one seed**, one dataset. Confidence intervals cover image sampling only.
- **Madry adversarial training has the best accuracy under label attacks** (0.850 vs 0.772 for ours at ε = 0.1). Our method trades about 6 to 8 points of that accuracy for far more stable explanations. At matched accuracy to EGAT-core (0.772 vs 0.770), ours has the more stable explanation.
- **EGAT was not reproduced.** `egat_core` is our simplified re-implementation of its core (CE + KL + saliency-L2). It omits the guide mask and mixup, and uses gradient saliency instead of Grad-CAM. Claims here are about our baseline, not the published model. Absolute numbers are not comparable to the paper's (ResNet-50 on VLCS / Terra Incognita).
- **SAC alone did not beat EGAT-core** (0.818 vs 0.880). The gains come from the curvature penalty (+0.079) and the attribution-aware attacker (+0.064). Gap 2 mattered more than Gap 1 in these experiments.
- **Gap 2 is supported, not proven.** The curvature penalty halves the saliency Hessian eigenvalue and helps against every explanation attack, but we did not test the authors' released model.
- **The strongest explanation attack was the plain L2 attack** against every model, not our structural attack. We did not investigate why.
- **Metric circularity.** SSIM is part of our training loss. We also report top-20 overlap, Spearman correlation and centre shift, attack with metrics we did not train on (L2, Hessian walk), and check transfer to other explainers. A human study would be the real test, and has not been done.
- **SCA** (the diffusion-based attack in the EGAT paper) was not reproduced.
- The explanation attacks are first-order sign-gradient attacks inside an L∞ ball. Stronger adaptive attacks (for example AutoAttack-style ensembles) were not run, so we do not claim general robustness.
- **gamma was fixed at 2 and not tuned;** α and β were tuned on a validation split with a selection rule fixed before the final runs.
 
## Base paper and references
 
- Chen et al., *Explanation-Guided Adversarial Training (EGAT)*, arXiv:2603.01938, 2026. The base paper of this project.
- Ghorbani, Abid, Zou, *Interpretation of Neural Networks Is Fragile*, AAAI 2019.
- Moosavi-Dezfooli et al., *Robustness via Curvature Regularization, and Vice Versa (CURE)*, CVPR 2019.
- Madry et al., *Towards Deep Learning Models Resistant to Adversarial Attacks*, ICLR 2018.
- Wang, Simoncelli, Bovik, *Multiscale Structural Similarity for Image Quality Assessment*, 2003.
 
## License
 
Code is released under the MIT License (see `LICENSE`).
 
## Author
 
Ankita Dash
 
