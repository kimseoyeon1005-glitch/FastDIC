"""FastDIC: reference + current image -> displacement, strain, confidence, runtime.

Modes
  'lk'     : global shift -> 5-level pyramid of dense Gauss-Newton LK (no learning)
  'net'    : global shift -> coarse LK (1/16..1/4 scale) -> LKNet x n_net_iters at full res
             (learned multi-window Gauss-Newton with uncertainty; default)
Optional automatic fallback to subset IC-GN DIC on low-confidence nodes."""
import time
from dataclasses import dataclass, field
import numpy as np
import torch
import torch.nn.functional as F
from . import core
from .core import STEP
from .icgn import icgn
from .io import crop_mult
from .model import load_model, lk_features


@dataclass
class Result:
    u: np.ndarray            # px, node grid
    v: np.ndarray
    strain: dict             # exx, eyy, exy, e1, e2, evm  (dimensionless)
    conf: np.ndarray         # 0..1
    zncc: np.ndarray
    sigma: np.ndarray        # CNN-predicted displacement uncertainty [px] (nan if mode='lk')
    x: np.ndarray            # node pixel coordinates
    y: np.ndarray
    runtime_ms: dict = field(default_factory=dict)
    pixel_size_um: float = None
    fallback_mask: np.ndarray = None

    def summary(self):
        ok = self.conf > 0.5
        f = lambda a: float(np.nanmean(a[ok])) if ok.any() else float("nan")
        return dict(mean_exx=f(self.strain["exx"]), mean_eyy=f(self.strain["eyy"]), mean_exy=f(self.strain["exy"]),
                    max_evm=float(np.nanpercentile(self.strain["evm"][ok], 99.5)) if ok.any() else float("nan"),
                    mean_u=f(self.u), mean_v=f(self.v), frac_confident=float(ok.mean()),
                    runtime_ms=self.runtime_ms.get("total"))


class FastDIC:
    def __init__(self, model_path=None, device=None, mode="net", n_net_iters=3, n_levels=5, win_px=None,
                 strain_sigma_px=24.0, pixel_size_um=None, large_strain=False, fallback=False,
                 fallback_conf=0.35, fallback_max_nodes=20000, subset_half=15):
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.mode = mode
        self.net = load_model(model_path, self.dev) if (model_path and mode != "lk") else None
        if mode != "lk" and self.net is None:
            raise ValueError("mode '%s' needs model_path" % mode)
        self.n_levels, self.win_px, self.n_net_iters = n_levels, win_px, n_net_iters
        self.strain_sigma = strain_sigma_px / STEP
        self.pixel_size_um, self.large = pixel_size_um, large_strain
        self.fallback, self.fb_conf, self.fb_max, self.half = fallback, fallback_conf, fallback_max_nodes, subset_half
        self.prev_flow = None

    # ------------------------------------------------------------ helpers
    def _sync(self):
        if self.dev == "cuda":
            torch.cuda.synchronize()

    def _load(self, img):
        t = img if torch.is_tensor(img) else core.to_tensor(img, self.dev)
        return crop_mult(t.to(self.dev), 64 if self.n_levels <= 5 else 4 * 2 ** (self.n_levels - 1))

    def _pyr(self, raw):
        return [core.prep(p) for p in core.build_pyramid(raw, self.n_levels)]

    def set_reference(self, img):
        self.ref_raw = self._load(img)
        self.ref_pyr = self._pyr(self.ref_raw)
        if self.win_px is None:   # window follows the texture: ~1.2 feature sizes, 8..24 px sigma
            self.win_px = float(np.clip(1.2 * core.texture_scale(self.ref_raw), 8.0, 24.0))
        self.win = self.win_px / STEP
        self.prev_flow = None
        return self

    # ------------------------------------------------------------ main
    @torch.no_grad()
    def measure(self, cur_img, init_flow=None, use_previous=False):
        """init_flow: node-grid flow [1,2,h,w] (e.g. previous frame) -> skips the coarse stage."""
        T = {}
        self._sync(); t0 = time.perf_counter()
        cur_raw = self._load(cur_img)
        H, W = cur_raw.shape[-2:]
        if use_previous and self.prev_flow is not None and init_flow is None:
            init_flow = self.prev_flow
        ref0 = self.ref_pyr[0]
        if init_flow is None:
            cur_pyr = self._pyr(cur_raw)
            sx, sy = core.global_shift(self.ref_raw, cur_raw)
            stop = 0 if self.mode == "lk" else 2
            flow = core.pyramid_lk(self.ref_pyr, cur_pyr, init=(sx, sy), stop_level=stop, win_sigma=self.win_coarse())
            if stop:
                flow = (2 ** stop) * F.interpolate(flow, size=(H // STEP, W // STEP), mode="bilinear", align_corners=False)
            cur0 = cur_pyr[0]
        else:
            cur0 = core.prep(cur_raw)
            flow = init_flow.clone()
            if self.mode == "lk":
                flow = core.lk_refine(ref0, cur0, flow, win_sigma=self.win, iters=4)
        self._sync(); T["coarse"] = (time.perf_counter() - t0) * 1e3; t1 = time.perf_counter()

        sigma = None
        cc = core.bspline_prefilter(cur0)
        if self.mode == "net":
            gref = core.grad(ref0)
            for _ in range(self.n_net_iters):
                feats, cands = lk_features(ref0, cc, flow, gref)
                res, logb, _ = self.net(feats, cands)
                flow = flow + res
            sigma = (torch.exp(logb) * 1.4142).mean(1, keepdim=True)  # Laplace b -> std
            self._sync(); T["net"] = (time.perf_counter() - t1) * 1e3; t1 = time.perf_counter()

        zn = core.zncc_map(ref0, cc, flow, win_sigma=self.win)
        conf = core.confidence(zn, sigma)
        # nodes whose material point left the field of view (or sits on the image border) are not trusted;
        # the exclusion is grown by the strain-gauge radius so that strains never mix in invalid data
        xy = core.node_coords(H // STEP, W // STEP, self.dev) + flow
        out = ((xy[:, 0:1] < 2) | (xy[:, 0:1] > W - 3) | (xy[:, 1:2] < 2) | (xy[:, 1:2] > H - 3)).float()
        brd = torch.zeros_like(out)
        brd[..., :2, :] = 1; brd[..., -2:, :] = 1; brd[..., :, :2] = 1; brd[..., :, -2:] = 1
        grow = lambda m, r: F.max_pool2d(m, 2 * r + 1, 1, r)
        conf = conf * (1 - torch.maximum(grow(out, int(round(3 * self.strain_sigma))), grow(brd, int(round(1.5 * self.strain_sigma)))))
        fb_mask = None
        if self.fallback:
            flow, conf, zn, fb_mask = self._fallback(cur_raw, flow, conf, zn)
            self._sync(); T["fallback"] = (time.perf_counter() - t1) * 1e3; t1 = time.perf_counter()
        st = core.strain_fields(flow, sigma=self.strain_sigma, large=self.large)
        self._sync(); T["strain_conf"] = (time.perf_counter() - t1) * 1e3
        T["total"] = (time.perf_counter() - t0) * 1e3
        self.prev_flow = flow
        xy = core.node_coords(H // STEP, W // STEP, self.dev)
        n = lambda a: a.squeeze().float().cpu().numpy()
        return Result(u=n(flow[:, 0]), v=n(flow[:, 1]), strain={k: n(v) for k, v in st.items()}, conf=n(conf),
                      zncc=n(zn), sigma=n(sigma) if sigma is not None else np.full(n(zn).shape, np.nan),
                      x=n(xy[:, 0]), y=n(xy[:, 1]), runtime_ms=T, pixel_size_um=self.pixel_size_um,
                      fallback_mask=n(fb_mask) if fb_mask is not None else None)

    def win_coarse(self):
        return max(2.0, self.win * 0.75)

    # ------------------------------------------------------------ classical fallback
    def _fallback(self, cur_raw, flow, conf, zn):
        """Re-measure low-confidence nodes (every 2nd node) with subset IC-GN started from the
        current estimate; keep the IC-GN value where its ZNCC is acceptable."""
        h, w = conf.shape[-2:]
        m = (conf[0, 0] < self.fb_conf)
        m[::2, :] = False; m[:, ::2] = False
        idx = m.nonzero()
        mask = torch.zeros_like(conf)
        if idx.shape[0] == 0:
            return flow, conf, zn, mask
        if idx.shape[0] > self.fb_max:
            idx = idx[torch.randperm(idx.shape[0], device=idx.device)[: self.fb_max]]
        H, W = cur_raw.shape[-2:]
        ys = (idx[:, 0] * STEP + 2).clamp(self.half + 8, H - self.half - 9)
        xs = (idx[:, 1] * STEP + 2).clamp(self.half + 8, W - self.half - 9)
        u0, v0 = flow[0, 0][idx[:, 0], idx[:, 1]], flow[0, 1][idx[:, 0], idx[:, 1]]
        U, V, C, _ = icgn(self.ref_raw, cur_raw, xs, ys, u0, v0, half=self.half)
        ok = (C > 0.8) & ((U - u0).abs() < 3) & ((V - v0).abs() < 3)
        i, j = idx[ok, 0], idx[ok, 1]
        for di in (0, 1):          # each IC-GN node updates its 2x2 block of grid nodes
            for dj in (0, 1):
                ii, jj = (i - di).clamp(0, h - 1), (j - dj).clamp(0, w - 1)
                flow[0, 0][ii, jj] = U[ok]; flow[0, 1][ii, jj] = V[ok]
                conf[0, 0][ii, jj] = ((C[ok] - 0.6) / 0.3).clamp(0, 1)
                zn[0, 0][ii, jj] = C[ok]
                mask[0, 0][ii, jj] = 1
        return flow, conf, zn, mask


def accumulate(total_q, inc_q):
    """Incremental mode: total(X) = prev(X) + inc(X + prev(X)); all on the node grid (torch [1,2,h,w])."""
    h, w = total_q.shape[-2:]
    g = core.base_grid(h, w, total_q.device) + total_q / STEP
    inc = torch.cat([core.sample(inc_q[:, i:i + 1], g[:, 0], g[:, 1], mode="bilinear") for i in (0, 1)], 1)
    return total_q + inc
