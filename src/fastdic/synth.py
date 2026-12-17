"""Synthetic image pairs with exactly known displacement fields.

A band-limited texture T is defined on a 3x oversampled grid. With a random sub-pixel offset c:
    ref(X) = T(X + c + u(X)),   cur(x) = T(x + c)
so a material point seen at X in the reference sits at x = X + u(X) in the
current image: u is the exact reference-frame displacement (no field inversion).
Both images are rendered at 3x and area-averaged to 1x, which mimics pixel
integration and keeps interpolation error far below the DIC noise floor."""
import math
import numpy as np
import torch
import torch.nn.functional as F
from .core import gblur, base_grid, sample, bspline_prefilter

OS = 3  # oversampling


# ------------------------------------------------------------ textures
def procedural_texture(n, device, gen, kind=None):
    """One [1,1,n,n] texture in [0,1] on the oversampled grid."""
    kind = kind or ["speckle", "noise", "cells", "cells"][int(torch.randint(0, 4, (1,), generator=gen))]
    r = lambda a, b: float(a + (b - a) * torch.rand(1, generator=gen))
    z = torch.randn(1, 1, n, n, generator=gen).to(device)
    s = math.exp(r(math.log(3.0), math.log(21.0)))  # feature scale, oversampled px
    f = gblur(z, s)
    f = (f - f.mean()) / (f.std() + 1e-6)
    if kind == "speckle":
        t = torch.sigmoid((f - r(-0.3, 0.8)) * r(3, 10))
        if r(0, 1) < 0.5:
            t = 1 - t
    elif kind == "noise":
        t = torch.sigmoid(f * r(1, 3))
    else:  # bright channel network around dark cells (gamma/gamma'-like)
        f2 = gblur(torch.randn(1, 1, n, n, generator=gen).to(device), s)
        f2 = (f2 - f2.mean()) / (f2.std() + 1e-6)
        t = torch.exp(-(f / r(0.15, 0.4)) ** 2) + torch.exp(-(f2 / r(0.15, 0.4)) ** 2)
        t = t.clamp(0, 1)
    bg = F.interpolate(torch.randn(1, 1, 6, 6, generator=gen).to(device), size=(n, n), mode="bicubic", align_corners=True)
    bg = bg / (bg.abs().max() + 1e-6)
    t = r(0.15, 0.4) + r(0.3, 0.55) * t + 0.12 * bg
    t = t + r(0.0, 0.03) * gblur(torch.randn(1, 1, n, n, generator=gen).to(device), 1.0)
    return gblur(t, r(1.2, 2.4)).clamp(0, 1)


def real_texture(bank, n, device, gen):
    """Random crop from a bank of real micrographs, resized to the oversampled grid.
    The crop is always up-sampled (>=1.2x) onto the oversampled grid, so it is band-limited there;
    after area down-sampling the micrograph appears at 0.4x..1.2x of its native scale."""
    img = bank[int(torch.randint(0, len(bank), (1,), generator=gen))]
    H, W = img.shape[-2:]
    z = 0.4 + 0.8 * float(torch.rand(1, generator=gen))   # final zoom of the micrograph (1x grid)
    s = min(int(n / OS / z), H, W)
    y = int(torch.randint(0, H - s + 1, (1,), generator=gen))
    x = int(torch.randint(0, W - s + 1, (1,), generator=gen))
    c = img[..., y:y + s, x:x + s].to(device)
    if float(torch.rand(1, generator=gen)) < 0.5:
        c = c.flip(-1)
    if float(torch.rand(1, generator=gen)) < 0.5:
        c = c.transpose(-1, -2)
    return gblur(F.interpolate(c, size=(n, n), mode="bicubic", align_corners=False), 1.0).clamp(0, 1)


# ------------------------------------------------------------ displacement fields
def random_field(n, device, gen, kind=None, amp=None):
    """Random displacement field [1,2,n,n] in px (1x grid). Returns (field, kind)."""
    r = lambda a, b: float(a + (b - a) * torch.rand(1, generator=gen))
    kinds = ["smooth", "affine", "band", "crack", "mixed", "rigid"]
    kind = kind or kinds[int(torch.multinomial(torch.tensor([3.0, 2.0, 1.5, 1.0, 2.0, 0.5]), 1, generator=gen))]
    g = base_grid(n, n, device)
    X, Y = g[:, 0:1] - n / 2, g[:, 1:2] - n / 2
    u = torch.zeros(1, 2, n, n, device=device)

    def smooth():
        k = [2, 3, 4, 6, 8, 12, 16][int(torch.randint(0, 7, (1,), generator=gen))]
        z = torch.randn(1, 2, k + 3, k + 3, generator=gen).to(device)
        f = F.interpolate(z, size=(n, n), mode="bicubic", align_corners=True)
        return f / (f.abs().max() + 1e-6)

    def affine():
        G = (torch.rand(2, 2, generator=gen) * 2 - 1).to(device)
        f = torch.cat([G[0, 0] * X + G[0, 1] * Y, G[1, 0] * X + G[1, 1] * Y], 1)
        return f / (f.abs().max() + 1e-6)

    def line():
        th = r(0, math.pi)
        d = (math.cos(th) * X + math.sin(th) * Y) - r(-0.3, 0.3) * n
        t = (-math.sin(th) * X + math.cos(th) * Y)
        return d, t

    def band():
        d, _ = line()
        j = (torch.rand(2, 1, 1, generator=gen) * 2 - 1).to(device)[None]
        return 0.5 * torch.tanh(d / r(1.5, 20.0)) * j

    def crack():
        d, t = line()
        j = (torch.rand(2, 1, 1, generator=gen) * 2 - 1).to(device)[None]
        tip = torch.sigmoid((t - r(-0.3, 0.3) * n) / r(5.0, 30.0))
        return 0.5 * torch.tanh(d / 0.3) * tip * j

    if kind == "smooth":
        u = smooth()
    elif kind == "affine":
        u = affine()
    elif kind == "band":
        u = band() + 0.3 * smooth()
    elif kind == "crack":
        u = crack() + 0.3 * smooth()
    elif kind == "mixed":
        u = r(0, 1) * smooth() + r(0, 1) * affine() + r(0, 0.6) * band()
    u = u / (u.abs().max() + 1e-6)
    if amp is None:
        amp = math.exp(r(math.log(0.02), math.log(4.0)))
    u = u * amp
    t = (torch.rand(2, generator=gen) * 2 - 1).to(device) * (amp if kind == "rigid" else min(amp, 0.7) * r(0, 1))
    u = u + t.view(1, 2, 1, 1)
    return u, kind


# ------------------------------------------------------------ rendering
def render_pair(tex, u):
    """tex: [B,1,OS*n,OS*n] oversampled texture; u: [B,2,n,n] px.  -> ref, cur [B,1,n,n]."""
    B, _, NH, NW = tex.shape
    dev = tex.device
    c = torch.rand(B, 2, 1, 1, device=dev) * OS
    uh = F.interpolate(u, size=(NH, NW), mode="bicubic", align_corners=False) * OS
    # jumps (cracks) must stay sharp: bicubic overshoot is clipped to the local range
    un = F.interpolate(u, size=(NH, NW), mode="nearest") * OS
    uh = torch.where((uh - un).abs() > 0.5 * OS, un, uh)
    tex = bspline_prefilter(tex)
    g = base_grid(NH, NW, dev)
    pr = g + c + uh
    pc = g + c
    ref = sample(tex, pr[:, 0], pr[:, 1], padding="reflection")
    cur = sample(tex, pc[:, 0], pc[:, 1], padding="reflection")
    u_true = F.avg_pool2d(uh, OS) / OS  # exact field actually rendered, on the 1x grid
    return F.avg_pool2d(ref, OS), F.avg_pool2d(cur, OS), u_true


def degrade(img, gen, strength=1.0):
    """Independent imaging disturbances: gain/offset/gamma, defocus blur, shot+read noise."""
    B = img.shape[0]
    dev = img.device
    r = lambda a, b: (a + (b - a) * torch.rand(B, 1, 1, 1, generator=gen)).to(dev)
    x = img.clamp(1e-4, 1) ** (1 + strength * r(-0.25, 0.25))
    x = x * (1 + strength * r(-0.2, 0.2)) + strength * r(-0.08, 0.08)
    if float(torch.rand(1, generator=gen)) < 0.4 * strength:
        x = gblur(x, 0.3 + 0.9 * float(torch.rand(1, generator=gen)))
    s = strength * r(0.0, 0.05) * (torch.rand(B, 1, 1, 1, generator=gen).to(dev) < 0.85)
    x = x + s * torch.randn(x.shape, generator=gen).to(dev) * torch.sqrt(x.clamp(0.05, 1))
    return x.clamp(0, 1)


def occlude(cur, gen, p=0.25):
    """Pattern loss / contamination: paint smooth dark or bright blobs into `cur`."""
    B, _, n, _ = cur.shape
    m = torch.zeros_like(cur)
    for b in range(B):
        if float(torch.rand(1, generator=gen)) < p:
            z = F.interpolate(torch.randn(1, 1, 8, 8, generator=gen).to(cur.device), size=(n, n), mode="bicubic", align_corners=True)
            thr = torch.quantile(z.flatten(), 0.88 + 0.1 * float(torch.rand(1, generator=gen)))
            mb = torch.sigmoid((z - thr) / (0.05 * z.std()))
            val = 0.0 if float(torch.rand(1, generator=gen)) < 0.7 else 0.9
            cur[b:b + 1] = cur[b:b + 1] * (1 - mb) + val * mb
            m[b:b + 1] = mb
    return cur, m


def make_batch(B, n, device, gen, bank=None, p_real=0.5, strength=1.0, kind=None, amp=None, tex_kind=None, p_occ=None):
    """Full training / benchmark batch. Returns ref, cur (raw, [0,1]), u [B,2,n,n], occl mask."""
    N = OS * n
    tex, us = [], []
    for _ in range(B):
        if bank is not None and float(torch.rand(1, generator=gen)) < p_real and tex_kind is None:
            tex.append(real_texture(bank, N, device, gen))
        else:
            tex.append(procedural_texture(N, device, gen, kind=tex_kind))
        us.append(random_field(n, device, gen, kind=kind, amp=amp)[0])
    ref, cur, u = render_pair(torch.cat(tex), torch.cat(us))
    cur, occ = occlude(cur, gen, p=0.25 * strength if p_occ is None else p_occ)
    return degrade(ref, gen, strength), degrade(cur, gen, strength), u, occ
