"""LKNet: a physics-informed network for sub-pixel DIC.

Instead of regressing displacement from raw grey values, the network receives the
*Gauss-Newton normal equations* of the correlation problem (structure tensor and
gradient-weighted residual, pooled to the 4 px node grid) together with their
closed-form solutions at three window sizes (sigma = 4, 10, 24 px). It predicts
  * per-node blending weights over the three window sizes  (adaptive subset size:
    small windows at cracks / shear bands, large windows in noisy or flat regions),
  * a small residual correction,
  * a per-component Laplace scale = calibrated displacement uncertainty.
With uniform weights and zero correction it *is* classical dense Lucas-Kanade, so
training starts from the classical solution and can only improve on it."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from . import core
from .core import STEP

WINDOWS = (1.0, 2.5, 6.0)   # Gaussian window sigmas in nodes (x4 px)
N_FEAT = 2 * len(WINDOWS) + 6


def lk_features(ref, cur_coef, flow_q, gref=None):
    """Normal-equation features on the node grid. Returns feats [B,N_FEAT,h,w], cands [B,K,2,h,w]."""
    H, W = ref.shape[-2:]
    gxr, gyr = core.grad(ref) if gref is None else gref
    w = core.warp(cur_coef, core.up_flow(flow_q, H, W))
    gxw, gyw = core.grad(w)
    gx, gy = 0.5 * (gxr + gxw), 0.5 * (gyr + gyw)
    e = ref - w
    P = F.avg_pool2d(torch.cat([gx * gx, gx * gy, gy * gy, gx * e, gy * e, e * e], 1), STEP)
    cands = []
    for i, s in enumerate(WINDOWS):
        S = core.gblur(P, s)
        Axx, Axy, Ayy, bx, by = S[:, 0:1], S[:, 1:2], S[:, 2:3], S[:, 3:4], S[:, 4:5]
        reg = 1e-3 * (Axx + Ayy).mean((1, 2, 3), keepdim=True) + 1e-6
        det = (Axx + reg) * (Ayy + reg) - Axy * Axy
        d = torch.cat([((Ayy + reg) * bx - Axy * by) / det, ((Axx + reg) * by - Axy * bx) / det], 1).clamp(-3, 3)
        cands.append(d)
        if i == 0:
            S0 = S
    cands = torch.stack(cands, 1)
    feats = torch.cat([cands.flatten(1, 2), S0[:, :3], S0[:, 5:6].sqrt(), P[:, 3:5]], 1)
    return feats, cands


class LKNet(nn.Module):
    def __init__(self, c=(64, 96, 128)):
        super().__init__()
        act = lambda: nn.LeakyReLU(0.1, True)
        blk = lambda ci, co, s=1: nn.Sequential(nn.Conv2d(ci, co, 3, s, 1), act(), nn.Conv2d(co, co, 3, 1, 1), act())
        self.e1, self.e2, self.e3 = blk(N_FEAT, c[0]), blk(c[0], c[1], 2), blk(c[1], c[2], 2)
        self.d2, self.d1 = blk(c[2] + c[1], c[1]), blk(c[1] + c[0], c[0])
        self.head = nn.Conv2d(c[0], len(WINDOWS) + 4, 3, 1, 1)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
        self.head.bias.data[-2:] = -2.0

    def forward(self, feats, cands):
        f1 = self.e1(feats)
        f2 = self.e2(f1)
        f3 = self.e3(f2)
        up = lambda a, b: F.interpolate(a, size=b.shape[-2:], mode="bilinear", align_corners=False)
        d = self.d2(torch.cat([up(f3, f2), f2], 1))
        d = self.d1(torch.cat([up(d, f1), f1], 1))
        o = self.head(d).float()
        K = cands.shape[1]
        wgt = torch.softmax(o[:, :K], 1)
        flow = (wgt[:, :, None] * cands.float()).sum(1) + 0.1 * torch.tanh(o[:, K:K + 2])
        return flow, o[:, K + 2:].clamp(-7, 3), wgt


def load_model(path, device):
    ck = torch.load(path, map_location=device, weights_only=True)
    m = LKNet().to(device)
    m.load_state_dict(ck["model"])
    return m.eval()
