"""Measure one reference/current pair.

    python src/run_pair.py "data/AI_DIC/Referenz oben.tif" "data/AI_DIC/Test 1634N oben.tif" \
        --mode net --model models/lknet.pt --pixel-size 0.0373 --out results/crack_pair

Writes <out>.png (8-panel report), <out>.npz (all fields) and <out>.json (key values, runtime)."""
import argparse, json, os, sys
import numpy as np, torch

sys.path.insert(0, os.path.dirname(__file__))
from fastdic.pipeline import FastDIC
from fastdic.io import load_image
from fastdic.viz import result_figure


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref"); ap.add_argument("cur")
    ap.add_argument("--mode", default="net", choices=["lk", "net"])
    ap.add_argument("--model", default="models/lknet.pt")
    ap.add_argument("--pixel-size", type=float, default=None, help="µm per pixel")
    ap.add_argument("--strain-gauge", type=float, default=24.0, help="strain smoothing sigma [px]")
    ap.add_argument("--large-strain", action="store_true", help="Green-Lagrange instead of small strain")
    ap.add_argument("--fallback", action="store_true", help="IC-GN re-measurement of low-confidence nodes")
    ap.add_argument("--out", default="results/pair")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    ref, cur = load_image(a.ref), load_image(a.cur)
    dic = FastDIC(model_path=a.model, mode=a.mode, device=a.device, pixel_size_um=a.pixel_size,
                  strain_sigma_px=a.strain_gauge, large_strain=a.large_strain, fallback=a.fallback)
    dic.set_reference(ref)
    dic.measure(cur)                    # warm-up (cuDNN autotune, CUDA context)
    res = dic.measure(cur)
    result_figure(ref, res, a.out + ".png", title=f"{os.path.basename(a.cur)}  [{a.mode}]")
    np.savez_compressed(a.out + ".npz", u=res.u, v=res.v, conf=res.conf, zncc=res.zncc, sigma=res.sigma,
                        x=res.x, y=res.y, **res.strain)
    s = res.summary(); s["runtime_breakdown_ms"] = res.runtime_ms; s["window_sigma_px"] = dic.win_px
    json.dump(s, open(a.out + ".json", "w"), indent=1)
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
