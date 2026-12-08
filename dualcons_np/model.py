"""Small softplus CNN (pure NumPy / autograd).

Design choices that matter for this project
-------------------------------------------
* Softplus(beta) instead of ReLU. A ReLU network is piecewise linear, so its Hessian w.r.t. the
  input is zero almost everywhere: the second-order attacks and the Hessian penalty would be
  vacuous. Ghorbani et al. (2019) use a softplus surrogate for the same reason, and
  Dombrowski et al. (2019) show that smoothing the activation lowers the curvature of the
  decision surface. We use the *same* softplus architecture for every method so comparisons
  isolate the training objective.
* No batch-norm. Every sample is independent, so the gradient of sum_i S_y(x_i) w.r.t. the
  batch is exactly the per-sample input-gradients (one backward pass for the whole batch).
* Convolution = one batched matmul over stacked 3x3 patches (fast, differentiable to any order).
"""
import numpy as onp

from ._ag import np

BETA = 10.0  # softplus sharpness (beta->inf recovers ReLU)


def init_params(seed=0, in_ch=1, channels=(8, 16, 32), n_classes=10, size=14, dtype=onp.float32):
    rng = onp.random.default_rng(seed)
    c1, c2, c3 = channels
    strides = (1, 2, 1)
    s = size
    for st in strides:
        s = (s + st - 1) // st
    def conv_w(o, c):
        return (rng.standard_normal((o, c * 9)) * onp.sqrt(2.0 / (c * 9))).astype(dtype)
    p = [
        conv_w(c1, in_ch), onp.zeros(c1, dtype),
        conv_w(c2, c1), onp.zeros(c2, dtype),
        conv_w(c3, c2), onp.zeros(c3, dtype),
        (rng.standard_normal((c3 * s * s, n_classes)) * onp.sqrt(1.0 / (c3 * s * s))).astype(dtype),
        onp.zeros(n_classes, dtype),
    ]
    return p


def act(z, beta=BETA):
    return np.logaddexp(0.0, beta * z) / beta


def conv3x3(x, wm, b, stride=1):
    """x (B,C,H,W), wm (O, C*9) with index c*9 + i*3 + j, 'same' padding, cross-correlation."""
    B, C, H, W = x.shape
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="constant")
    Ho, Wo = (H + stride - 1) // stride, (W + stride - 1) // stride
    sls = [
        xp[:, :, i:i + (Ho - 1) * stride + 1:stride, j:j + (Wo - 1) * stride + 1:stride]
        for i in range(3) for j in range(3)
    ]
    P = np.stack(sls, axis=2).reshape(B, C * 9, Ho * Wo)
    out = np.matmul(wm, P) + b.reshape(1, -1, 1)
    return out.reshape(B, wm.shape[0], Ho, Wo)


STRIDES = (1, 2, 1)


def features(params, x, beta=BETA):
    """Last conv feature map A (B,C,h,w) (post-activation), used by Grad-CAM."""
    h = x
    for k, st in enumerate(STRIDES):
        h = act(conv3x3(h, params[2 * k], params[2 * k + 1], st), beta)
    return h


def head(params, A):
    return np.dot(A.reshape(A.shape[0], -1), params[6]) + params[7]


def logits(params, x, beta=BETA):
    return head(params, features(params, x, beta))


def predict(params, x, batch=500):
    out = []
    for i in range(0, len(x), batch):
        out.append(onp.argmax(onp.asarray(logits(params, x[i:i + batch])), axis=1))
    return onp.concatenate(out)


def n_params(params):
    return int(sum(p.size for p in params))
