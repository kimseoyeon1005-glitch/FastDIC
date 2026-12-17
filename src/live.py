"""Quasi-online pipeline: process an image series while the test is running.

  simulated test (ground truth known), writes a dashboard PNG per frame + GIF:
      python src/live.py --simulate --frames 24 --out results/live
  watch a folder that the microscope writes into (first image = reference):
      python src/live.py --watch path/to/folder --pixel-size 0.0373 --out results/live

Each new frame is measured against the reference using the previous displacement
field as the initial guess ("tracking"), or incrementally (frame n vs n-1, fields
accumulated) with --incremental for very large deformation."""
import argparse, glob, json, os, sys, time
import numpy as np, torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from fastdic import core
from fastdic.core import STEP
from fastdic.pipeline import FastDIC, accumulate
from fastdic.io import load_image, crop_mult
from fastdic.synth import render_pair, OS


def simulate_series(ref_path, n_frames, dev, size=(1024, 1536), max_strain=0.03):
    """Synthetic tensile test on a real micrograph: uniform strain ramp + Poisson contraction,
    then a shear band that localises in the second half. Returns frames and exact fields."""
    img = core.to_tensor(load_image(ref_path), dev)
    H, W = size
    tex = F.interpolate(img[..., :H, :W], scale_factor=OS, mode="bicubic", align_corners=False).clamp(0, 1)
    tex = core.gblur(tex, 1.0)
    g = core.base_grid(H, W, dev)
    X, Y = g[:, 0:1] - W / 2, g[:, 1:2] - H / 2
    frames, truths = [], []
    torch.manual_seed(0)
    for k in range(n_frames + 1):
        s = k / n_frames
        e = max_strain * s
        loc = max(0.0, (s - 0.5) / 0.5) ** 2
        band = torch.tanh((0.7071 * X + 0.7071 * Y) / 14.0)
        d = torch.cat([e * X + 3.0 * loc * band, -0.3 * e * Y - 3.0 * loc * band], 1)   # wanted displacement d(x)
        u = torch.zeros_like(d)                                                        # solve u(X) = -d(X + u(X))
        for _ in range(25):
            p = g + u
            u = -torch.cat([core.sample(d[:, i:i + 1], p[:, 0], p[:, 1], mode="bilinear") for i in (0, 1)], 1)
        warped, plain, _ = render_pair(tex, u)
        # roles swapped: the un-warped render is the reference, the warped one the current frame
        fr = warped if k > 0 else plain
        fr = (fr * (1 + 0.05 * np.sin(k)) + 0.012 * torch.randn_like(fr)).clamp(0, 1)
        frames.append(fr); truths.append(d)
    return frames, truths


def dashboard(path, img, res, hist, k, truth_exx=None):
    fig = plt.figure(figsize=(16, 8.5))
    gs = fig.add_gridspec(2, 3)
    H, W = img.shape
    ext = (0, W, H, 0)
    def ov(ax, f, title, cmap, vmin, vmax):
        ax.imshow(img, cmap="gray", extent=ext)
        im = ax.imshow(np.ma.masked_where(res.conf < 0.3, f), cmap=cmap, extent=ext, alpha=0.65, vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=10); ax.set_xticks([]); ax.set_yticks([]); plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    ov(fig.add_subplot(gs[0, 0]), res.u - np.median(res.u), "u - median [px]", "RdBu_r", None, None)
    ov(fig.add_subplot(gs[0, 1]), res.strain["exx"] * 100, "ε$_{xx}$ [%]", "RdBu_r", -6, 6)
    ov(fig.add_subplot(gs[0, 2]), res.strain["evm"] * 100, "von Mises eq. strain [%]", "magma", 0, 8)
    ax = fig.add_subplot(gs[1, 0]); ax.imshow(img, cmap="gray", extent=ext)
    im = ax.imshow(res.conf, cmap="RdYlGn", extent=ext, alpha=0.7, vmin=0, vmax=1); plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    ax.set_title("confidence", fontsize=10); ax.set_xticks([]); ax.set_yticks([])
    ax = fig.add_subplot(gs[1, 1])
    fr = np.arange(1, len(hist["exx"]) + 1)
    ax.plot(fr, np.array(hist["exx"]) * 100, "o-", label="virtual extensometer  mean ε$_{xx}$")
    ax.plot(fr, np.array(hist["evm_max"]) * 100, "s-", label="99.5th pct. von Mises")
    if truth_exx is not None:
        ax.plot(fr, np.array(truth_exx[: len(fr)]) * 100, "k--", label="imposed mean ε$_{xx}$")
    ax.set_xlabel("frame"); ax.set_ylabel("strain [%]"); ax.legend(fontsize=8); ax.grid(alpha=0.3); ax.set_title("strain history", fontsize=10)
    ax = fig.add_subplot(gs[1, 2])
    ax.plot(fr, hist["ms"], "o-", color="tab:red", label="runtime [ms]"); ax.set_xlabel("frame"); ax.set_ylabel("ms / frame"); ax.grid(alpha=0.3)
    ax2 = ax.twinx(); ax2.plot(fr, hist["conf"], "^-", color="tab:green"); ax2.set_ylabel("fraction of confident nodes", color="tab:green"); ax2.set_ylim(0, 1.02)
    ax.set_title("runtime and confidence over the test", fontsize=10)
    fig.suptitle(f"FastDIC live — frame {k}   {res.runtime_ms['total']:.0f} ms", fontsize=13)
    fig.tight_layout(); fig.savefig(path, dpi=90); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--simulate", action="store_true"); ap.add_argument("--watch", default=None)
    ap.add_argument("--ref", default="data/AI_DIC/Referenz oben.tif")
    ap.add_argument("--frames", type=int, default=24)
    ap.add_argument("--mode", default="net"); ap.add_argument("--model", default="models/lknet.pt")
    ap.add_argument("--incremental", action="store_true")
    ap.add_argument("--pixel-size", type=float, default=None)
    ap.add_argument("--out", default="results/live"); ap.add_argument("--timeout", type=float, default=30.0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dic = FastDIC(model_path=a.model, mode=a.mode, pixel_size_um=a.pixel_size, large_strain=True)
    dev = dic.dev
    hist = dict(exx=[], evm_max=[], ms=[], conf=[]); truth = None; pngs = []

    def handle(k, frame, ref_np):
        if a.incremental and k > 1:
            inc = FastDIC.__new__(FastDIC); inc.__dict__.update(dic.__dict__)
            inc.set_reference(handle.prev); inc.win_px = dic.win_px
            r = inc.measure(frame)
            total = accumulate(handle.total, inc.prev_flow)
            st = core.strain_fields(total, dic.strain_sigma, True)
            n = lambda t: t.squeeze().cpu().numpy()
            r.u, r.v, r.strain = n(total[:, 0]), n(total[:, 1]), {q: n(v) for q, v in st.items()}
            handle.total = total
        else:
            r = dic.measure(frame, use_previous=True)
            handle.total = dic.prev_flow
        handle.prev = frame
        s = r.summary()
        hist["exx"].append(s["mean_exx"]); hist["evm_max"].append(s["max_evm"]); hist["ms"].append(r.runtime_ms["total"]); hist["conf"].append(s["frac_confident"])
        p = os.path.join(a.out, f"frame_{k:04d}.png")
        dashboard(p, ref_np, r, hist, k, truth); pngs.append(p)
        print(f"frame {k:3d}  {r.runtime_ms['total']:6.0f} ms  mean exx {s['mean_exx']*100:+.3f} %  max evm {s['max_evm']*100:.2f} %  conf {s['frac_confident']:.2f}", flush=True)

    if a.simulate:
        frames, truths = simulate_series(a.ref, a.frames, dev)
        truth = []
        for t in truths[1:]:                                     # exact mean Green-Lagrange E_xx of the imposed field
            gx = core.grad(t)[0]
            truth.append(float((gx[:, 0] + 0.5 * (gx[:, 0] ** 2 + gx[:, 1] ** 2)).mean()))
        dic.set_reference(frames[0]); dic.measure(frames[1]); dic.prev_flow = None   # warm-up
        ref_np = frames[0][0, 0].cpu().numpy()
        for k in range(1, len(frames)):
            handle(k, frames[k], ref_np)
        err = np.abs(np.array(hist["exx"]) - np.array(truth))
        json.dump(dict(hist=hist, truth_exx=truth, max_abs_exx_error=float(err.max()), median_ms=float(np.median(hist["ms"]))),
                  open(os.path.join(a.out, "live_summary.json"), "w"), indent=1)
        print("max |exx error| over the series: %.1f microstrain ; median %.0f ms/frame" % (err.max() * 1e6, np.median(hist["ms"])))
        try:
            from PIL import Image
            ims = [Image.open(p).convert("P", palette=Image.ADAPTIVE) for p in pngs]
            ims[0].save(os.path.join(a.out, "live.gif"), save_all=True, append_images=ims[1:], duration=350, loop=0)
        except Exception as e:
            print("gif skipped:", e)
    elif a.watch:
        seen, k, ref_np, last = [], 0, None, time.time()
        print("watching", a.watch)
        while time.time() - last < a.timeout:
            files = sorted(f for f in glob.glob(os.path.join(a.watch, "*")) if f.lower().endswith((".tif", ".tiff", ".bmp", ".png", ".jpg")))
            new = [f for f in files if f not in seen]
            for f in new:
                time.sleep(0.05)                                   # let the writer finish
                img = load_image(f); seen.append(f); last = time.time()
                if ref_np is None:
                    dic.set_reference(img); ref_np = crop_mult(core.to_tensor(img, "cpu"))[0, 0].numpy(); print("reference:", f)
                else:
                    k += 1; handle(k, core.to_tensor(img, dev), ref_np)
            time.sleep(0.02)
    else:
        ap.error("use --simulate or --watch DIR")


if __name__ == "__main__":
    main()
