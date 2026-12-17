"""Core GPU building blocks: image prep, warping, dense Lucas-Kanade (LK) DIC,
global shift, strain and confidence. All flows are [B,2,h,w] in *pixels*,
channel 0 = u (x, columns), channel 1 = v (y, rows).

Convention everywhere:  cur(x + u(x)) = ref(x)   (u lives in the reference frame).
Displacement grids live at 1/4 resolution: node (i,j) sits at pixel (4j+1.5, 4i+1.5).
"""
import math
import numpy as np
import torch
import torch.nn.functional as F

STEP = 4  # displacement grid pitch in pixels


# ----------------------------------------------------------------- filters
def _gk(sigma, device, dtype):
    r = max(1, int(math.ceil(3 * sigma)))
    x = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return (k / k.sum()).to(dtype)


def gblur(x, sigma):
    """Separable Gaussian blur, replicate borders."""
    if sigma <= 0:
        return x
    k = _gk(sigma, x.device, x.dtype)
    r = k.numel() // 2
    C = x.shape[1]
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1).repeat(C, 1, 1, 1), groups=C)
    x = F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1).repeat(C, 1, 1, 1), groups=C)
    return x


def grad(x):
    """5-tap central derivative (4th order)."""
    k = torch.tensor([1.0, -8.0, 0.0, 8.0, -1.0], device=x.device, dtype=x.dtype) / 12.0
    C = x.shape[1]
    gx = F.conv2d(F.pad(x, (2, 2, 0, 0), mode="replicate"), k.view(1, 1, 1, 5).repeat(C, 1, 1, 1), groups=C)
    gy = F.conv2d(F.pad(x, (0, 0, 2, 2), mode="replicate"), k.view(1, 1, 5, 1).repeat(C, 1, 1, 1), groups=C)
    return gx, gy


def prep(img, pre_sigma=0.8, norm_sigma=16.0):
    """Light anti-interpolation-bias blur + local zero-mean / unit-variance
    normalisation (makes everything insensitive to brightness/contrast drift)."""
    x = gblur(img, pre_sigma)
    H, W = x.shape[-2:]
    lo = F.avg_pool2d(x, 4)
    mu = gblur(lo, norm_sigma / 4)
    var = gblur(F.avg_pool2d(x * x, 4), norm_sigma / 4) - mu * mu
    mu = F.interpolate(mu, size=(H, W), mode="bilinear", align_corners=False)
    var = F.interpolate(var, size=(H, W), mode="bilinear", align_corners=False)
    return (x - mu) / torch.sqrt(var.clamp_min(0) + 1e-4)


# ----------------------------------------------------------------- warping
_grid_cache = {}


def base_grid(H, W, device, dtype=torch.float32):
    key = (H, W, str(device), dtype)
    if key not in _grid_cache:
        ys, xs = torch.meshgrid(torch.arange(H, device=device, dtype=dtype),
                                torch.arange(W, device=device, dtype=dtype), indexing="ij")
        _grid_cache[key] = torch.stack([xs, ys], 0)[None]
        if len(_grid_cache) > 24:
            _grid_cache.pop(next(iter(_grid_cache)))
    return _grid_cache[key]


def bspline_prefilter(x):
    """Image -> cubic B-spline coefficients (separable inverse filter, truncated IIR)."""
    z = math.sqrt(3.0) - 2.0
    r = 14
    k = (math.sqrt(3.0) * z ** torch.arange(-r, r + 1, device=x.device).abs().float()).to(x.dtype)
    C = x.shape[1]
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1).repeat(C, 1, 1, 1), groups=C)
    x = F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1).repeat(C, 1, 1, 1), groups=C)
    return x


def _bil(img, x, y, padding):
    H, W = img.shape[-2:]
    g = torch.stack([2 * x / (W - 1) - 1, 2 * y / (H - 1) - 1], -1)
    return F.grid_sample(img, g.to(img.dtype), mode="bilinear", padding_mode=padding, align_corners=True)


def _bs_w(t):
    w0 = (1 - t) ** 3 / 6
    w1 = (3 * t ** 3 - 6 * t ** 2 + 4) / 6
    w3 = t ** 3 / 6
    w2 = 1 - w0 - w1 - w3
    g0, g1 = w0 + w1, w2 + w3
    return g0, g1, w1 / g0 - 1, w3 / g1 + 1


def sample(coef, x, y, mode="bspline", padding="border"):
    """Sample at pixel coords x,y [B,h,w].
    mode='bspline': `coef` must be B-spline coefficients (bspline_prefilter); exact cubic
    B-spline interpolation done with 4 bilinear look-ups. (torch's built-in 'bicubic'
    uses a=-0.75, which does not even reproduce a linear ramp and gives up to 0.05 px of
    systematic sub-pixel bias -- unusable for DIC.)"""
    if mode == "bilinear":
        return _bil(coef, x, y, padding)
    x, y = x[:, None].float(), y[:, None].float()
    x0, y0 = torch.floor(x), torch.floor(y)
    gx0, gx1, ox0, ox1 = _bs_w(x - x0)
    gy0, gy1, oy0, oy1 = _bs_w(y - y0)
    xa, xb, ya, yb = (x0 + ox0)[:, 0], (x0 + ox1)[:, 0], (y0 + oy0)[:, 0], (y0 + oy1)[:, 0]
    c = coef.float()
    return (gy0 * (gx0 * _bil(c, xa, ya, padding) + gx1 * _bil(c, xb, ya, padding))
            + gy1 * (gx0 * _bil(c, xa, yb, padding) + gx1 * _bil(c, xb, yb, padding)))


def warp(coef, flow):
    """Return img(x + flow(x)); `coef` = bspline_prefilter(img)."""
    H, W = coef.shape[-2:]
    g = base_grid(H, W, coef.device) + flow.float()
    return sample(coef, g[:, 0], g[:, 1])


def up_flow(flow_q, H, W):
    """1/4-res node grid -> dense per-pixel flow."""
    return F.interpolate(flow_q, size=(H, W), mode="bilinear", align_corners=False)


def node_coords(h, w, device):
    """Pixel coordinates (x,y) of the 1/4-res nodes."""
    g = base_grid(h, w, device)
    return g * STEP + (STEP - 1) / 2


# ----------------------------------------------------------------- global shift
def global_shift(ref, cur, ds=4):
    """Integer-ish rigid shift by phase correlation on a down-sampled, windowed pair."""
    a = F.avg_pool2d(ref, ds)[0, 0].float()
    b = F.avg_pool2d(cur, ds)[0, 0].float()
    a = a - a.mean()
    b = b - b.mean()
    h, w = a.shape
    win = torch.hann_window(h, device=a.device)[:, None] * torch.hann_window(w, device=a.device)[None]
    Fa, Fb = torch.fft.rfft2(a * win), torch.fft.rfft2(b * win)
    R = torch.conj(Fa) * Fb
    R = R / (R.abs() + 1e-3 * R.abs().mean())
    c = torch.fft.irfft2(R, s=(h, w))
    idx = int(torch.argmax(c))
    dy, dx = idx // w, idx % w
    if dy > h // 2:
        dy -= h
    if dx > w // 2:
        dx -= w
    return float(dx * ds), float(dy * ds)


# ----------------------------------------------------------------- dense LK
def lk_refine(ref, cur, flow_q, win_sigma=2.0, iters=3, lam=1e-3, max_step=1.5, cur_coef=None):
    """Gauss-Newton dense Lucas-Kanade on the 1/4 grid.

    ref, cur : prepped images [B,1,H,W];  flow_q : [B,2,H/4,W/4]
    win_sigma: Gaussian window sigma in grid nodes (x4 for pixels).
    Uses the symmetric gradient 0.5*(grad ref + grad warped cur)."""
    H, W = ref.shape[-2:]
    gxr, gyr = grad(ref)
    cc = bspline_prefilter(cur) if cur_coef is None else cur_coef
    for _ in range(iters):
        w = warp(cc, up_flow(flow_q, H, W))
        gxw, gyw = grad(w)
        gx, gy = 0.5 * (gxr + gxw), 0.5 * (gyr + gyw)
        e = ref - w
        S = gblur(F.avg_pool2d(torch.cat([gx * gx, gx * gy, gy * gy, gx * e, gy * e], 1), STEP), win_sigma)
        Axx, Axy, Ayy, bx, by = S[:, 0:1], S[:, 1:2], S[:, 2:3], S[:, 3:4], S[:, 4:5]
        reg = lam * (Axx + Ayy).mean()
        Axx, Ayy = Axx + reg, Ayy + reg
        det = Axx * Ayy - Axy * Axy
        du = (Ayy * bx - Axy * by) / det
        dv = (Axx * by - Axy * bx) / det
        flow_q = flow_q + torch.cat([du, dv], 1).clamp(-max_step, max_step)
    return flow_q


def build_pyramid(img, n_levels):
    pyr = [img]
    for _ in range(n_levels - 1):
        pyr.append(F.avg_pool2d(gblur(pyr[-1], 0.8), 2))
    return pyr


def pyramid_lk(ref_pyr, cur_pyr, init=(0.0, 0.0), stop_level=0, iters=(2, 3, 4, 5, 6), win_sigma=2.0):
    """Coarse-to-fine LK. ref_pyr/cur_pyr: lists of *prepped* images, level 0 = full res.
    Returns the flow on the 1/4 grid of level `stop_level`, in that level's pixels."""
    L = len(ref_pyr) - 1
    H, W = ref_pyr[L].shape[-2:]
    B = ref_pyr[L].shape[0]
    flow = torch.zeros(B, 2, H // STEP, W // STEP, device=ref_pyr[L].device)
    flow[:, 0] += init[0] / 2 ** L
    flow[:, 1] += init[1] / 2 ** L
    for lvl in range(L, stop_level - 1, -1):
        it = iters[min(lvl, len(iters) - 1)]
        flow = lk_refine(ref_pyr[lvl], cur_pyr[lvl], flow, win_sigma=win_sigma, iters=it)
        if lvl > stop_level:
            flow = 2 * F.interpolate(flow, scale_factor=2, mode="bilinear", align_corners=False)
    return flow


# ----------------------------------------------------------------- strain
def strain_fields(flow_q, sigma=3.0, large=False):
    """Strains from the node displacement grid.
    sigma: Gaussian smoothing in nodes (virtual strain gauge ~ 4*sigma*STEP px).
    large=True -> Green-Lagrange, else small-strain tensor."""
    f = gblur(flow_q.float(), sigma)
    gx, gy = grad(f)
    ux, vx = gx[:, 0] / STEP, gx[:, 1] / STEP
    uy, vy = gy[:, 0] / STEP, gy[:, 1] / STEP
    if large:
        exx = ux + 0.5 * (ux ** 2 + vx ** 2)
        eyy = vy + 0.5 * (uy ** 2 + vy ** 2)
        exy = 0.5 * (uy + vx + ux * uy + vx * vy)
    else:
        exx, eyy, exy = ux, vy, 0.5 * (uy + vx)
    m = 0.5 * (exx + eyy)
    r = torch.sqrt((0.5 * (exx - eyy)) ** 2 + exy ** 2)
    e1, e2 = m + r, m - r
    e3 = -(e1 + e2)  # incompressible out-of-plane assumption
    evm = torch.sqrt(2.0 / 3.0 * (e1 ** 2 + e2 ** 2 + e3 ** 2))
    return dict(exx=exx, eyy=eyy, exy=exy, e1=e1, e2=e2, evm=evm)


# ----------------------------------------------------------------- confidence
def zncc_map(ref, cur_coef, flow_q, win_sigma=2.0):
    """Local zero-normalised cross-correlation of ref vs. back-warped cur on the node grid."""
    H, W = ref.shape[-2:]
    w = warp(cur_coef, up_flow(flow_q, H, W))
    S = gblur(F.avg_pool2d(torch.cat([ref, w, ref * ref, w * w, ref * w], 1), STEP), win_sigma)
    mr, mw = S[:, 0:1], S[:, 1:2]
    vr = (S[:, 2:3] - mr * mr).clamp_min(1e-6)
    vw = (S[:, 3:4] - mw * mw).clamp_min(1e-6)
    return ((S[:, 4:5] - mr * mw) / torch.sqrt(vr * vw)).clamp(-1, 1)


def confidence(zncc, sigma_pred=None, z0=0.6, z1=0.9, s0=0.6):
    """0..1 reliability: photometric agreement after warping x (optional) CNN-predicted
    uncertainty. Low values flag cracks, pattern loss, blur or out-of-view regions."""
    c = ((zncc - z0) / (z1 - z0)).clamp(0, 1)
    if sigma_pred is not None:
        c = c * (1 - sigma_pred / s0).clamp(0, 1)
    return c


def texture_scale(img):
    """Rough speckle/feature size in px: FWHM of the autocorrelation peak (centre crop)."""
    H, W = img.shape[-2:]
    n = min(512, H, W)
    a = img[0, 0, (H - n) // 2:(H + n) // 2, (W - n) // 2:(W + n) // 2].float()
    a = a - a.mean()
    ac = torch.fft.irfft2(torch.fft.rfft2(a).abs() ** 2, s=a.shape)
    ac = ac / ac[0, 0]
    row = ac[0, : n // 2]
    below = torch.nonzero(row < 0.5)
    return 2.0 * float(below[0, 0]) if len(below) else float(n // 4)


def to_tensor(img, device):
    a = np.asarray(img)
    if a.ndim == 3:
        a = a[..., 0]
    scale = 65535.0 if a.dtype == np.uint16 else 255.0
    return torch.from_numpy(a.astype(np.float32) / scale)[None, None].to(device)
