"""MNIST loader for the NumPy reference implementation.

Why MNIST 14x14? The reference implementation runs on 2 CPU cores with a pure-Python autograd,
and every training step needs *double* back-propagation. 14x14 MNIST keeps that tractable while
still giving saliency maps with visible spatial structure. The PyTorch pipeline (dualcons/)
targets CIFAR-10 on a GPU.
"""
import gzip
import os
import pickle

import numpy as onp


def load_mnist_raw(path):
    """`mnist.pkl.gz` from mnielsen/neural-networks-and-deep-learning (train/val/test)."""
    with gzip.open(path, "rb") as f:
        tr, va, te = pickle.load(f, encoding="latin1")
    return tr, va, te


def pool2(x784):
    """(N,784) 28x28 images -> (N,1,14,14) by 2x2 mean pooling."""
    n = x784.shape[0]
    x = x784.reshape(n, 14, 2, 14, 2).mean(axis=(2, 4))
    return x[:, None, :, :]


def get_mnist14(path, n_train=5000, n_test=1000, seed=0, dtype=onp.float32, n_val=0):
    """Returns (train), (test) and, if n_val>0, a third (val) split drawn from the MNIST
    *validation* images. Hyper-parameters are tuned on val only; test is touched once."""
    (xtr, ytr), (xva, yva), (xte, yte) = load_mnist_raw(path)
    rng = onp.random.default_rng(seed)
    itr = rng.permutation(len(xtr))[:n_train]
    ite = rng.permutation(len(xte))[:n_test]
    Xtr, Ytr = pool2(xtr[itr]).astype(dtype), ytr[itr].astype(onp.int64)
    Xte, Yte = pool2(xte[ite]).astype(dtype), yte[ite].astype(onp.int64)
    if n_val:
        iva = rng.permutation(len(xva))[:n_val]
        return (Xtr, Ytr), (Xte, Yte), (pool2(xva[iva]).astype(dtype), yva[iva].astype(onp.int64))
    return (Xtr, Ytr), (Xte, Yte)


def default_mnist_path():
    here = os.path.dirname(os.path.abspath(__file__))
    cand = [
        os.environ.get("MNIST_PKL", ""),
        os.path.join(here, "..", "data", "mnist.pkl.gz"),
    ]
    for c in cand:
        if c and os.path.exists(c):
            return c
    raise FileNotFoundError(
        "mnist.pkl.gz not found. Set MNIST_PKL or place it in dualcons_xai/data/ "
        "(from github.com/mnielsen/neural-networks-and-deep-learning, data/mnist.pkl.gz)."
    )
