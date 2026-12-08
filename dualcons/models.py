"""Models. Every model exposes  features(x) -> A,  head(A) -> logits,  forward = head(features(x)).

* SmallCNN   : the exact architecture of the NumPy reference (parity-tested), configurable
               width / strides so it also runs on CIFAR-10.
* ResNet18GN : CIFAR ResNet-18 with GroupNorm + Softplus (full-scale option).

Both use Softplus(beta) instead of ReLU (a ReLU net has zero input-Hessian a.e., which makes the
curvature penalty and second-order attacks vacuous) and no BatchNorm (per-sample independence:
the gradient of sum_i S_y(x_i) w.r.t. the batch is exactly the per-sample input-gradients).
Input normalisation (mean/std) lives INSIDE the model so that attacks operate in pixel space [0,1].
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class _Normalize(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).view(1, -1, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, -1, 1, 1))

    def forward(self, x):
        return (x - self.mean) / self.std


class SmallCNN(nn.Module):
    def __init__(self, in_ch=1, size=14, channels=(8, 16, 32), strides=(1, 2, 1), n_classes=10,
                 beta=10.0, mean=None, std=None):
        super().__init__()
        c1, c2, c3 = channels
        self.convs = nn.ModuleList([
            nn.Conv2d(in_ch, c1, 3, strides[0], 1),
            nn.Conv2d(c1, c2, 3, strides[1], 1),
            nn.Conv2d(c2, c3, 3, strides[2], 1),
        ])
        s = size
        for st in strides:
            s = (s + st - 1) // st
        self.fc = nn.Linear(c3 * s * s, n_classes)
        self.act = nn.Softplus(beta=beta)
        self.norm = _Normalize(mean, std) if mean is not None else nn.Identity()

    def features(self, x):
        x = self.norm(x)
        for c in self.convs:
            x = self.act(c(x))
        return x

    def head(self, A):
        return self.fc(A.flatten(1))

    def forward(self, x):
        return self.head(self.features(x))

    @torch.no_grad()
    def load_numpy_reference(self, params):
        """Load the parameter list of dualcons_np.model.init_params (float arrays)."""
        ws = [params[0], params[2], params[4]]
        bs = [params[1], params[3], params[5]]
        for conv, w, b in zip(self.convs, ws, bs):
            o, cin = conv.weight.shape[0], conv.weight.shape[1]
            conv.weight.copy_(torch.as_tensor(w).reshape(o, cin, 3, 3))
            conv.bias.copy_(torch.as_tensor(b))
        self.fc.weight.copy_(torch.as_tensor(params[6]).T)
        self.fc.bias.copy_(torch.as_tensor(params[7]))


class _Block(nn.Module):
    def __init__(self, cin, cout, stride, beta, groups=8):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.n1 = nn.GroupNorm(groups, cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.n2 = nn.GroupNorm(groups, cout)
        self.act = nn.Softplus(beta=beta)
        self.sc = None
        if stride != 1 or cin != cout:
            self.sc = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.GroupNorm(groups, cout))

    def forward(self, x):
        o = self.act(self.n1(self.c1(x)))
        o = self.n2(self.c2(o))
        return self.act(o + (x if self.sc is None else self.sc(x)))


class ResNet18GN(nn.Module):
    def __init__(self, in_ch=3, n_classes=10, beta=10.0, mean=None, std=None, width=64):
        super().__init__()
        self.norm = _Normalize(mean, std) if mean is not None else nn.Identity()
        self.stem = nn.Sequential(nn.Conv2d(in_ch, width, 3, 1, 1, bias=False), nn.GroupNorm(8, width), nn.Softplus(beta=beta))
        cfg = [(width, 1), (2 * width, 2), (4 * width, 2), (8 * width, 2)]
        layers, cin = [], width
        for cout, st in cfg:
            layers += [_Block(cin, cout, st, beta), _Block(cout, cout, 1, beta)]
            cin = cout
        self.layers = nn.Sequential(*layers)
        self.fc = nn.Linear(cin, n_classes)

    def features(self, x):
        return self.layers(self.stem(self.norm(x)))

    def head(self, A):
        return self.fc(F.adaptive_avg_pool2d(A, 1).flatten(1))

    def forward(self, x):
        return self.head(self.features(x))


def build_model(arch, in_ch, size, n_classes=10, mean=None, std=None, beta=10.0, **kw):
    if arch == "smallcnn":
        return SmallCNN(in_ch, size, n_classes=n_classes, beta=beta, mean=mean, std=std, **kw)
    if arch == "resnet18gn":
        return ResNet18GN(in_ch, n_classes, beta, mean, std, **kw)
    raise ValueError(arch)
