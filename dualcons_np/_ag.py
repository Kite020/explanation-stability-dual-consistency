"""Autograd bootstrap.

The NumPy reference implementation relies on HIPS `autograd` because it supports
arbitrary-order differentiation of plain NumPy code (we need gradients *of* input-gradients,
i.e. double back-propagation, for explanation-aware training and attacks).

Install it with `pip install autograd`, or point AUTOGRAD_SRC at a git clone:
    git clone https://github.com/HIPS/autograd && export AUTOGRAD_SRC=$PWD/autograd
"""
import os
import sys

_src = os.environ.get("AUTOGRAD_SRC")
if _src and _src not in sys.path:
    sys.path.insert(0, _src)

import autograd.numpy as np  # noqa: E402  (differentiable numpy)
import numpy as onp  # noqa: E402  (plain numpy, for non-traced work)
from autograd import grad, value_and_grad  # noqa: E402
from autograd.tracer import getval  # noqa: E402
from autograd.scipy.special import logsumexp  # noqa: E402

__all__ = ["np", "onp", "grad", "value_and_grad", "getval", "logsumexp"]
