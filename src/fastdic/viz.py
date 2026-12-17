import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _overlay(ax, img, x, y, field, conf, title, cmap, vlim=None, unit="", sym=True, alpha=0.62, conf_min=0.3):
    H, W = img.shape
    ax.imshow(img, cmap="gray", extent=(0, W, H, 0))
    f = np.ma.masked_where(conf < conf_min, field)
    if vlim is None:
        ok = field[conf >= conf_min]
        if ok.size == 0:
            ok = field.ravel()
        lo, hi = np.percentile(ok, [1, 99])
        if sym:
            m = max(abs(lo), abs(hi), 1e-9); lo, hi = -m, m
        vlim = (lo, hi)
    ext = (x.min() - 2, x.max() + 2, y.max() + 2, y.min() - 2)
    im = ax.imshow(f, cmap=cmap, extent=ext, vmin=vlim[0], vmax=vlim[1], alpha=alpha, interpolation="nearest")
    ax.set_xlim(0, W); ax.set_ylim(H, 0)
    ax.set_title(title, fontsize=10); ax.set_xticks([]); ax.set_yticks([])
    cb = plt.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label(unit, fontsize=8); cb.ax.tick_params(labelsize=7)


def result_figure(ref_img, res, path, title="", remove_rigid=True, dpi=130):
    """8-panel DIC-style report: u, v, exx, eyy, exy, von Mises, confidence, uncertainty/ZNCC."""
    img = np.asarray(ref_img, dtype=np.float32)
    img = img[: res.conf.shape[0] * 4, : res.conf.shape[1] * 4]
    ok = res.conf > 0.5
    u0 = np.median(res.u[ok]) if (remove_rigid and ok.any()) else 0.0
    v0 = np.median(res.v[ok]) if (remove_rigid and ok.any()) else 0.0
    px = res.pixel_size_um
    sc, un = (px, "µm") if px else (1.0, "px")
    fig, axs = plt.subplots(2, 4, figsize=(21, 8.4))
    a = axs.ravel()
    lab = lambda s, o: f"{s} [{un}]" + (f"  (rigid part {o*sc:+.3g} {un} removed)" if remove_rigid else "")
    _overlay(a[0], img, res.x, res.y, (res.u - u0) * sc, res.conf, lab("u", u0), "RdBu_r", unit=un)
    _overlay(a[1], img, res.x, res.y, (res.v - v0) * sc, res.conf, lab("v", v0), "RdBu_r", unit=un)
    for k, name, i in [("exx", "ε$_{xx}$", 2), ("eyy", "ε$_{yy}$", 3), ("exy", "ε$_{xy}$", 4)]:
        _overlay(a[i], img, res.x, res.y, res.strain[k] * 100, res.conf, name + " [%]", "RdBu_r", unit="%")
    _overlay(a[5], img, res.x, res.y, res.strain["evm"] * 100, res.conf, "von Mises equivalent strain [%]", "magma",
             unit="%", sym=False)
    _overlay(a[6], img, res.x, res.y, res.conf, np.ones_like(res.conf), "confidence (0 = do not trust)", "RdYlGn",
             vlim=(0, 1), alpha=0.7)
    if np.isfinite(res.sigma).any():
        _overlay(a[7], img, res.x, res.y, res.sigma, np.ones_like(res.conf), "CNN-predicted displacement σ [px]",
                 "viridis", vlim=(0, np.nanpercentile(res.sigma, 99)), alpha=0.7)
    else:
        _overlay(a[7], img, res.x, res.y, res.zncc, np.ones_like(res.conf), "local ZNCC after warping", "viridis",
                 vlim=(0.5, 1), alpha=0.7)
    t = res.runtime_ms.get("total", float("nan"))
    fig.suptitle(f"{title}   runtime {t:.0f} ms   grid {res.u.shape[1]}x{res.u.shape[0]} nodes (4 px pitch)", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
