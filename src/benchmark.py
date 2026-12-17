"""Accuracy + runtime benchmark against conventional subset DIC (IC-GN).

    python src/benchmark.py --model models/lknet.pt

A. synthetic pairs with exact ground truth on HELD-OUT textures
   (right 35 % of the reference micrographs + unseen procedural patterns)
B. runtime on the two full-size experimental pairs
C. agreement with IC-GN on the experimental pairs (no ground truth exists there)
Writes results/benchmark.json and results/bench_*.png"""
import argparse, json, os, sys, time
import numpy as np, torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from fastdic import core
from fastdic.core import STEP
from fastdic.synth import make_batch
from fastdic.icgn import icgn, node_grid
from fastdic.pipeline import FastDIC
from fastdic.io import load_image, TRAIN_FRACTION, crop_mult

MODES = ["lk", "net"]
COL = {"lk": "#4c78a8", "net": "#f58518", "icgn": "#888888"}
NAME = {"lk": "pyramid LK, fixed window (GPU, no learning)", "net": "LKNet (learned multi-window GN)", "icgn": "subset IC-GN 31 px (conventional)"}


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def at_nodes(field, X, Y):
    """Sample a dense [2,H,W] field at integer node coords."""
    return field[:, Y, X]


def grid_at(flow_q, X, Y):
    """Bilinear read-out of a 1/4-grid field at pixel coords X,Y."""
    gx = (X.float() - (STEP - 1) / 2) / STEP
    gy = (Y.float() - (STEP - 1) / 2) / STEP
    return torch.cat([core.sample(flow_q[:, i:i + 1], gx[None], gy[None], mode="bilinear") for i in range(flow_q.shape[1])], 1)[0]


def strain_from_nodes(U, V, step, sigma_px=24.0):
    f = torch.stack([U, V])[None]
    f = core.gblur(f, sigma_px / step)
    gx, gy = core.grad(f)
    return gx[0, 0] / step, gy[0, 1] / step, 0.5 * (gy[0, 0] + gx[0, 1]) / step


def synthetic(a, dev, engines, bank):
    n, B = 512, a.n_synth
    cases = [("rigid 0.3 px", "rigid", 0.3), ("uniform strain (≈0.4 %)", "affine", 1.0), ("uniform strain (≈2 %)", "affine", 5.0),
             ("smooth heterogeneous", "smooth", 1.0), ("shear band", "band", 1.5), ("crack (jump)", "crack", 2.0)]
    X, Y = node_grid(n, n, 8, 15, 16, dev)
    out, calib = {}, {"sigma": [], "err": []}
    for noise_name, strength in [("clean", 0.0), ("noisy + brightness/contrast/blur", 1.0)]:
        for cname, kind, amp in cases:
            gen = torch.Generator().manual_seed(1234)
            acc = {m: {"d": [], "e": [], "dc": []} for m in MODES + ["icgn"]}
            for b in range(B):
                ref, cur, u, _ = make_batch(1, n, dev, gen, bank=bank, p_real=0.5, strength=strength, kind=kind, amp=amp, p_occ=0.0)
                gt = at_nodes(u[0], X, Y)
                gex, gey, gexy = strain_from_nodes(gt[0], gt[1], 8)
                init = None
                for m in MODES:
                    eng = engines[m]
                    eng.set_reference(ref)
                    r = eng.measure(cur)
                    fl = eng.prev_flow
                    est = grid_at(fl, X, Y)
                    conf = grid_at(torch.from_numpy(r.conf)[None, None].to(dev), X, Y)[0]
                    d = (est - gt)
                    ex, ey, exy = strain_from_nodes(est[0], est[1], 8)
                    acc[m]["d"].append(d.flatten()); acc[m]["dc"].append(d[:, conf > 0.5].flatten())
                    acc[m]["e"].append(torch.stack([ex - gex, ey - gey, exy - gexy])[:, 3:-3, 3:-3].flatten())
                    if m == "lk":
                        init = est.round()
                    if m == "net" and strength > 0:
                        sg = grid_at(torch.from_numpy(r.sigma)[None, None].to(dev), X, Y)[0]
                        calib["sigma"].append(sg.flatten().cpu()); calib["err"].append(d.norm(dim=0).flatten().cpu())
                U, V, C, _ = icgn(ref, cur, X.flatten(), Y.flatten(), init[0].flatten(), init[1].flatten())
                d = torch.stack([U.view_as(X), V.view_as(X)]) - gt
                ex, ey, exy = strain_from_nodes(U.view_as(X), V.view_as(X), 8)
                acc["icgn"]["d"].append(d.flatten()); acc["icgn"]["dc"].append(d[:, C.view_as(X) > 0.8].flatten())
                acc["icgn"]["e"].append(torch.stack([ex - gex, ey - gey, exy - gexy])[:, 3:-3, 3:-3].flatten())
            rms = lambda L: float(torch.cat(L).pow(2).mean().sqrt()) if len(torch.cat(L)) else float("nan")
            out[f"{noise_name} | {cname}"] = {m: dict(disp_rmse_px=rms(v["d"]), disp_rmse_conf_px=rms(v["dc"]),
                                                      strain_rmse=rms(v["e"])) for m, v in acc.items()}
            print(noise_name, "|", cname, {m: round(v["disp_rmse_px"], 4) for m, v in out[f"{noise_name} | {cname}"].items()}, flush=True)
    calib = {k: torch.cat(v).numpy() for k, v in calib.items()}
    return out, calib


def scurve(dev, engines, bank):
    """Classic sub-pixel bias test: rigid shifts 0..1 px on held-out real texture, mild noise."""
    from fastdic.synth import real_texture, render_pair, degrade, OS
    gen = torch.Generator().manual_seed(7)
    tex = torch.cat([real_texture(bank, 512 * OS, dev, gen) for _ in range(4)])
    X, Y = node_grid(512, 512, 8, 15, 16, dev)
    res = {m: {"bias": [], "std": []} for m in MODES + ["icgn"]}
    shifts = np.linspace(0, 1, 11)
    for sh in shifts:
        u = torch.full((4, 2, 512, 512), float(sh), device=dev)
        ref, cur, _ = render_pair(tex, u)
        g2 = torch.Generator().manual_seed(11)
        ref = (ref + 0.01 * torch.randn(ref.shape, generator=g2).to(dev)).clamp(0, 1)
        cur = (cur + 0.01 * torch.randn(cur.shape, generator=g2).to(dev)).clamp(0, 1)
        errs = {m: [] for m in res}
        for b in range(4):
            for m in MODES:
                engines[m].set_reference(ref[b:b + 1]); engines[m].measure(cur[b:b + 1])
                errs[m].append((grid_at(engines[m].prev_flow, X, Y) - sh).flatten())
            z = torch.full((X.numel(),), float(round(sh)), device=dev)
            U, V, _, _ = icgn(ref[b:b + 1], cur[b:b + 1], X.flatten(), Y.flatten(), z, z)
            errs["icgn"].append(torch.cat([U - sh, V - sh]))
        for m in res:
            e = torch.cat(errs[m]); res[m]["bias"].append(float(e.mean())); res[m]["std"].append(float(e.std()))
    return dict(shifts=shifts.tolist(), **res)


def real_pairs(a, dev):
    pairs = [("crack pair 3072x2048 (SEM 1000x)", "Referenz oben.tif", "Test 1634N oben.tif"),
             ("2500x pair 2048x1536 (SEM 2500x)", "Referenz 2500 oben.bmp", "Test 78k oben2500.bmp")]
    out = {}
    for name, fr, fc in pairs:
        ref, cur = load_image(os.path.join(a.data, fr)), load_image(os.path.join(a.data, fc))
        o = {"runtime_ms": {}, "runtime_tracking_ms": {}}
        flows = {}
        for m in MODES:
            eng = FastDIC(model_path=a.model, mode=m, device=dev)
            eng.set_reference(ref); eng.measure(cur)
            ts, tt = [], []
            for _ in range(5):
                eng.prev_flow = None
                r = eng.measure(cur); ts.append(r.runtime_ms["total"])
            for _ in range(5):   # previous result as initial guess (frame n-1 -> n during a test)
                r2 = eng.measure(cur, use_previous=True); tt.append(r2.runtime_ms["total"])
            o["runtime_ms"][m] = float(np.median(ts)); o["runtime_tracking_ms"][m] = float(np.median(tt))
            flows[m] = eng.prev_flow.clone(); o[m + "_frac_conf"] = float((r.conf > 0.5).mean())
            if m == "net":
                conf_h = torch.from_numpy(r.conf)[None, None].to(dev)
        rt = crop_mult(core.to_tensor(ref, dev)); ct = crop_mult(core.to_tensor(cur, dev))
        H, W = rt.shape[-2:]
        X, Y = node_grid(H, W, 8, 15, 16, dev)
        init = grid_at(flows["lk"], X, Y).round()
        for _ in range(2):
            sync(); t = time.perf_counter()
            U, V, C, NI = icgn(rt, ct, X.flatten(), Y.flatten(), init[0].flatten(), init[1].flatten()); sync()
            o["runtime_ms"]["icgn_gpu"] = (time.perf_counter() - t) * 1e3
        o["icgn_nodes"] = int(X.numel()); o["icgn_mean_iters"] = float(NI.mean())
        # CPU IC-GN on every 10th node, extrapolated to the full grid
        sel = torch.arange(0, X.numel(), 10)
        rc, cc = rt.cpu(), ct.cpu()
        t = time.perf_counter()
        icgn(rc, cc, X.flatten()[sel].cpu(), Y.flatten()[sel].cpu(), init[0].flatten()[sel].cpu(), init[1].flatten()[sel].cpu())
        o["runtime_ms"]["icgn_cpu_extrapolated"] = (time.perf_counter() - t) * 1e3 * 10
        ok = (C.view_as(X) > 0.9) & (grid_at(conf_h, X, Y)[0] > 0.8)
        for m in MODES:
            d = grid_at(flows[m], X, Y) - torch.stack([U.view_as(X), V.view_as(X)])
            o[m + "_vs_icgn_rms_px"] = float(d[:, ok].pow(2).mean().sqrt())
            o[m + "_vs_icgn_median_abs_px"] = float(d[:, ok].abs().median())
        o["frac_nodes_compared"] = float(ok.float().mean())
        out[name] = o
        print(name, json.dumps(o, indent=1), flush=True)
    return out


def figures(R, calib, outdir):
    syn = R["synthetic"]
    for tag in ["clean", "noisy"]:
        keys = [k for k in syn if k.startswith(tag)]
        fig, axs = plt.subplots(1, 2, figsize=(15, 4.6))
        for ax, met, lab, sc in [(axs[0], "disp_rmse_px", "displacement RMSE [px]", 1), (axs[1], "strain_rmse", "strain RMSE [µε]", 1e6)]:
            for i, m in enumerate(MODES + ["icgn"]):
                ax.bar(np.arange(len(keys)) + (i - 1) * 0.27, [syn[k][m][met] * sc for k in keys], 0.27, color=COL[m], label=NAME[m])
            ax.set_xticks(np.arange(len(keys))); ax.set_xticklabels([k.split("| ")[1] for k in keys], rotation=18, ha="right", fontsize=9)
            ax.set_ylabel(lab); ax.set_yscale("log"); ax.grid(axis="y", alpha=0.3)
        axs[0].legend(fontsize=8); axs[0].set_title(f"synthetic, held-out textures: {keys[0].split(' |')[0]}")
        fig.tight_layout(); fig.savefig(os.path.join(outdir, f"bench_accuracy_{tag}.png"), dpi=140); plt.close(fig)
    sc = R["scurve"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for m in MODES + ["icgn"]:
        axs[0].plot(sc["shifts"], sc[m]["bias"], "o-", color=COL[m], label=NAME[m]); axs[1].plot(sc["shifts"], sc[m]["std"], "o-", color=COL[m])
    axs[0].set_xlabel("imposed rigid shift [px]"); axs[0].set_ylabel("mean bias [px]"); axs[0].legend(fontsize=8); axs[0].grid(alpha=0.3)
    axs[1].set_xlabel("imposed rigid shift [px]"); axs[1].set_ylabel("random error (std) [px]"); axs[1].grid(alpha=0.3)
    fig.suptitle("sub-pixel bias test (held-out SEM texture, 1 % noise)"); fig.tight_layout()
    fig.savefig(os.path.join(outdir, "bench_scurve.png"), dpi=140); plt.close(fig)
    real = R["real"]
    fig, axs = plt.subplots(1, len(real), figsize=(6.5 * len(real), 4.2))
    for ax, (k, o) in zip(np.atleast_1d(axs), real.items()):
        labs = ["LKNet\n(tracking)", "LKNet\n(cold start)", "pyramid LK", "IC-GN\nGPU", "IC-GN CPU\n(extrap.)"]
        vals = [o["runtime_tracking_ms"]["net"], o["runtime_ms"]["net"], o["runtime_ms"]["lk"],
                o["runtime_ms"]["icgn_gpu"], o["runtime_ms"]["icgn_cpu_extrapolated"]]
        cols = [COL["net"], COL["net"], COL["lk"], COL["icgn"], COL["icgn"]]
        ax.bar(labs, vals, color=cols); ax.set_yscale("log"); ax.set_ylabel("runtime per image [ms]"); ax.set_title(k, fontsize=10)
        for i, v in enumerate(vals):
            ax.text(i, v * 1.08, f"{v:.0f}", ha="center", fontsize=8)
        ax.grid(axis="y", alpha=0.3); ax.tick_params(axis="x", labelsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "bench_runtime.png"), dpi=140); plt.close(fig)
    if len(calib["sigma"]):
        s, e = calib["sigma"], calib["err"]
        q = np.quantile(s, np.linspace(0, 1, 13)); mid, rm = [], []
        for lo, hi in zip(q[:-1], q[1:]):
            k = (s >= lo) & (s <= hi)
            if k.sum() > 10:
                mid.append(s[k].mean()); rm.append(np.sqrt((e[k] ** 2).mean() / 2))
        fig, ax = plt.subplots(figsize=(4.8, 4.4))
        ax.loglog(mid, rm, "o-", color=COL["net"]); lim = [min(mid + rm), max(mid + rm)]
        ax.loglog(lim, lim, "k--", lw=0.8, label="perfect calibration")
        ax.set_xlabel("predicted σ [px]"); ax.set_ylabel("actual RMS error per component [px]"); ax.legend(); ax.grid(alpha=0.3, which="both")
        ax.set_title("uncertainty calibration (noisy synthetic set)", fontsize=10)
        fig.tight_layout(); fig.savefig(os.path.join(outdir, "bench_calibration.png"), dpi=140); plt.close(fig)
        R["calibration"] = dict(sigma_bin=[float(x) for x in mid], rms_err=[float(x) for x in rm],
                                spearman=float(np.corrcoef(np.argsort(np.argsort(s)), np.argsort(np.argsort(e)))[0, 1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/lknet.pt")
    ap.add_argument("--data", default="data/AI_DIC")
    ap.add_argument("--out", default="results")
    ap.add_argument("--n-synth", type=int, default=8)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    bank = []
    for f in ["Referenz oben.tif", "Referenz 2500 oben.bmp"]:
        img = core.to_tensor(load_image(os.path.join(a.data, f)), "cpu")
        bank.append(img[..., int(img.shape[-1] * TRAIN_FRACTION):])       # held-out part only
    engines = {m: FastDIC(model_path=a.model, mode=m, device=dev, n_levels=3, win_px=12.0) for m in MODES}
    R = {"device": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"}
    R["synthetic"], calib = synthetic(a, dev, engines, bank)
    R["scurve"] = scurve(dev, engines, bank)
    R["real"] = real_pairs(a, dev)
    figures(R, calib, a.out)
    json.dump(R, open(os.path.join(a.out, "benchmark.json"), "w"), indent=1)
    print("saved")


if __name__ == "__main__":
    main()
