"""Datasets (in-memory tensors, pixel range [0,1]).

mnist14 : MNIST average-pooled to 14x14 (identical to the NumPy reference data).
cifar10 : CIFAR-10 32x32x3 (uint8 kept on device, converted per batch; random-crop + flip augmentation).
Hold-out: a validation split is carved from the TRAIN set (never from test) for hyper-parameter tuning.
"""
import torch
import torch.nn.functional as F


def _to_float(x):
    return x.float() / 255.0 if x.dtype == torch.uint8 else x


class Split:
    def __init__(self, x, y, device, augment=False):
        self.x, self.y, self.device, self.augment = x.to(device), y.to(device), device, augment

    def __len__(self):
        return len(self.x)

    def batch(self, idx):
        x = _to_float(self.x[idx])
        if self.augment:
            x = _augment(x)
        return x, self.y[idx]

    def all(self, n=None):
        n = n or len(self)
        return _to_float(self.x[:n]), self.y[:n]


def _augment(x, pad=4):
    B, C, H, W = x.shape
    flip = torch.rand(B, device=x.device) < 0.5
    x = torch.where(flip.view(-1, 1, 1, 1), x.flip(3), x)
    xp = F.pad(x, (pad,) * 4, mode="reflect")
    i = torch.randint(0, 2 * pad + 1, (1,)).item()
    j = torch.randint(0, 2 * pad + 1, (1,)).item()
    return xp[:, :, i:i + H, j:j + W]


def load(name, root="./data", device="cpu", n_train=None, n_test=None, n_val=0, seed=0):
    import torchvision
    g = torch.Generator().manual_seed(seed)
    if name == "mnist14":
        tr = torchvision.datasets.MNIST(root, train=True, download=True)
        te = torchvision.datasets.MNIST(root, train=False, download=True)
        pool = lambda d: F.avg_pool2d(d.data.float().div(255).unsqueeze(1), 2)
        xtr, ytr, xte, yte = pool(tr), tr.targets, pool(te), te.targets
        meta = dict(in_ch=1, size=14, mean=None, std=None, augment=False)
    elif name == "cifar10":
        tr = torchvision.datasets.CIFAR10(root, train=True, download=True)
        te = torchvision.datasets.CIFAR10(root, train=False, download=True)
        to = lambda d: torch.as_tensor(d.data).permute(0, 3, 1, 2).contiguous()
        xtr, ytr, xte, yte = to(tr), torch.as_tensor(tr.targets), to(te), torch.as_tensor(te.targets)
        meta = dict(in_ch=3, size=32, mean=(0.4914, 0.4822, 0.4465), std=(0.2470, 0.2435, 0.2616), augment=True)
    else:
        raise ValueError(name)
    perm = torch.randperm(len(xtr), generator=g)
    xtr, ytr = xtr[perm], ytr[perm]
    xva = yva = None
    if n_val:
        xva, yva, xtr, ytr = xtr[:n_val], ytr[:n_val], xtr[n_val:], ytr[n_val:]
    if n_train:
        xtr, ytr = xtr[:n_train], ytr[:n_train]
    pt = torch.randperm(len(xte), generator=g)[: (n_test or len(xte))]
    out = dict(train=Split(xtr, ytr, device, meta["augment"]), test=Split(xte[pt], yte[pt], device), meta=meta)
    if n_val:
        out["val"] = Split(xva, yva, device)
    return out
