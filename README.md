# FastDIC — quasi-online displacement & strain mapping for in-situ microscopy

Submission for **Challenge 1.23 "AI-Based Displacement and Strain Measurement as a Fast Alternative to
Digital Image Correlation"** (Saarland University), Machine Learning for Microscopy Hackathon 3, Dec 2026.
Seoyeon Kim (KAIST), individual submission.

Reference + current micrograph in → dense `u, v`, strains `εxx, εyy, εxy`, principal / von Mises strain,
a 0–1 **confidence map** and the runtime out, in **0.25–0.6 s per 3–6 MP image on a laptop-class GPU
(RTX 3050)** — about **8–20× faster than a GPU-vectorised subset IC-GN DIC** and ~65–160× faster than the
same IC-GN on CPU, at equal or better accuracy on heterogeneous / noisy fields.

![crack pair](results/real_crack_net.png)

## Idea in three lines

1. **Dense Gauss–Newton instead of per-subset optimisation.** All correlation windows share the same
   warped image, gradients and box sums, so one iteration is a handful of GPU convolutions.
2. **LKNet — a small physics-informed CNN (0.85 M parameters).** It does not regress displacement from grey
   values. It receives the Gauss–Newton *normal equations* (structure tensor, gradient-weighted residual)
   and their closed-form solutions for three window sizes (σ = 4, 10, 24 px) and predicts, per node, how to
   blend them (adaptive subset size), a small correction and a calibrated-ish uncertainty.
   With uniform weights it *is* classical Lucas–Kanade, so it starts from the classical answer.
3. **Traceability.** Confidence = local ZNCC after warping × predicted uncertainty × field-of-view check.
   Low-confidence nodes can be re-measured automatically with classical subset IC-GN (`--fallback`).

## Results (all numbers reproducible with `src/benchmark.py`, RTX 3050 6 GB)

**Accuracy on synthetic pairs with exact ground truth, held-out textures** (displacement RMSE in px;
`results/benchmark.json`, 12 pairs of 512² px per case):

| case | pyramid LK (fixed window) | **LKNet** | subset IC-GN 31 px, affine |
|---|---|---|---|
| clean, rigid 0.3 px | 0.0011 | 0.0016 | **0.0009** |
| clean, uniform strain ≈2 % | 0.0034 | 0.0033 | **0.0009** |
| clean, smooth heterogeneous | 0.0096 | **0.0072** | 0.0268 |
| clean, shear band | 0.0351 | **0.0211** | 0.0571 |
| clean, crack (jump) | 0.0744 | **0.0610** | 0.0904 |
| noisy*, rigid 0.3 px | 0.0371 | **0.0165** | 0.0351 |
| noisy*, uniform strain ≈2 % | 0.0410 | **0.0305** | 0.0339 |
| noisy*, smooth heterogeneous | 0.0543 | **0.0403** | 0.0786 |
| noisy*, shear band | 0.0548 | **0.0488** | 0.0669 |
| noisy*, crack (jump) | 0.0924 | **0.0794** | 0.1090 |

\* noise up to 5 % of full scale, ±20 % gain, ±0.08 offset, gamma, defocus blur, applied independently to both images.

Sub-pixel bias test (rigid shifts 0…1 px, 1 % noise): max |bias| 0.0012 px (LKNet), 0.0014 px (IC-GN);
random error 0.009 px (LKNet) vs 0.012 px (IC-GN). See `results/bench_scurve.png`.

**Runtime per image** (median of 5, includes image upload, strain and confidence):

| pair | nodes | LKNet cold start | LKNet tracking† | pyramid LK | IC-GN GPU‡ | IC-GN CPU‡ |
|---|---|---|---|---|---|---|
| crack pair, 3072×2048 | 393 k (4 px pitch) | 574 ms | 500 ms | 338 ms | 4 716 ms (94 k nodes) | ≈38 s |
| 2500× pair, 2048×1536 | 197 k (4 px pitch) | 298 ms | 252 ms | 186 ms | 5 959 ms (46 k nodes) | ≈49 s |

† previous frame's field used as the initial guess. ‡ our own torch implementation at 8 px pitch (4× fewer
points than FastDIC); CPU time extrapolated from every 10th node.

**Experimental pairs (no ground truth exists).** Agreement with IC-GN where both are confident:
median |Δ| 0.05 px (crack pair), 0.18 px (2500× pair — there IC-GN itself hits the iteration limit
on most subsets, ZNCC ≈ 0.88, so the reference is weak). The crack is flagged by the confidence map and
shows the expected mode-I opening (v jump ≈ 0.6 µm at the right edge).

**Simulated in-situ tensile test** (`src/live.py --simulate`, real micrograph warped to 3.5 % strain with a
shear band localising in the second half, 1536×1024 px): **≈135 ms / frame**; virtual-extensometer error
≤ 30 µε during homogeneous loading, ≤ 440 µε (1.2 % relative) after localisation. `results/live/live.gif`.

## Honest limitations

* **On clean, homogeneous deformation classical IC-GN is still ~3× more accurate** (0.001 vs 0.003 px): its
  affine subset shape function is exact there. Our gain is speed, heterogeneous fields and noise.
* **Most of the speed-up comes from GPU-dense Gauss–Newton, not from the network.** The CNN costs 110–240 ms
  extra and buys 10–55 % lower error. If only speed matters, `--mode lk` is the faster choice.
* The IC-GN baseline is our own vectorised implementation, not a commercial DIC code; absolute speed ratios
  against a specific product will differ.
* The predicted uncertainty is informative but **over-confident at the low end** (predicted 0.010 px ↔ actual
  0.016 px) and its rank correlation with the actual error is only 0.39 (`results/bench_calibration.png`).
* A displacement jump (crack) is smeared over ≈ one window; it is detected and flagged, not resolved.
* Real textures used for training come from the left 65 % of the two provided reference micrographs.
  Held-out tests use the right 35 % and unseen procedural patterns, but **no other microscope / speckle type
  has been tested**. Only two experimental pairs were available.
* The 2500× micrograph shows the centre of the 1000× field, so part of its held-out region may overlap the
  1000× training region; the simulated tensile test also uses a training-region texture.
* The uncertainty cut-off in the confidence map (`s0` in `core.confidence`) was set by hand after inspecting
  the two experimental pairs.
* Incremental mode (frame n vs n−1 with accumulation) and the folder watcher run, but were only smoke-tested.

## Install

```bash
python -m venv .venv && .venv/Scripts/activate      # Windows; use bin/activate on Linux
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

Pixel size 0.0373 µm/px for the 1000× pair is our own estimate from the 10 µm scale bar, not a supplied calibration.

Data: download the challenge folder (two image pairs + task description) from the link on the hackathon
Miro board (challenge 1.23) and unpack it to `data/AI_DIC/`. The trained weights are in `models/lknet.pt`.

## Use

```bash
# one pair -> 8-panel report (.png), all fields (.npz), key values + runtime (.json)
python src/run_pair.py "data/AI_DIC/Referenz oben.tif" "data/AI_DIC/Test 1634N oben.tif" --pixel-size 0.0373 --out results/real_crack_net
python src/run_pair.py "data/AI_DIC/Referenz 2500 oben.bmp" "data/AI_DIC/Test 78k oben2500.bmp" --out results/real_2500_net
#   --mode lk        classical dense LK only (no network)
#   --fallback       re-measure low-confidence nodes with subset IC-GN
#   --large-strain   Green-Lagrange strains

# live pipeline: simulated test with ground truth, or watch a folder the microscope writes to
python src/live.py --simulate --frames 20 --out results/live
python src/live.py --watch path/to/folder --pixel-size 0.0373 --out results/live     # first image = reference

# reproduce the tables / figures, retrain
python src/benchmark.py
python src/train.py --steps 5000        # ~17 min on an RTX 3050
```

Python API:

```python
from fastdic.pipeline import FastDIC
dic = FastDIC(model_path="models/lknet.pt", pixel_size_um=0.0373).set_reference(ref)   # ref, cur: 2-D uint8/16 arrays
res = dic.measure(cur, use_previous=True)       # res.u, res.v, res.strain["exx"|"eyy"|"exy"|"e1"|"e2"|"evm"], res.conf, res.runtime_ms
```

## Layout

```
src/fastdic/core.py      B-spline warping, dense LK, pyramid, strain, confidence
src/fastdic/model.py     LKNet + normal-equation features
src/fastdic/icgn.py      vectorised subset IC-GN (baseline and fallback)
src/fastdic/synth.py     synthetic pairs with exact ground truth (3x oversampled rendering)
src/fastdic/pipeline.py  FastDIC class (cold start / tracking / incremental / fallback)
src/train.py  src/benchmark.py  src/run_pair.py  src/live.py
results/                 figures, benchmark.json, live demo
SUMMARY.md               2-page project summary
```

One implementation note that cost us an hour and may save others one: `torch.nn.functional.grid_sample(mode="bicubic")`
uses the a = −0.75 kernel, which does not reproduce a linear ramp and produces up to **0.05 px of systematic
sub-pixel bias**. All warping here uses true cubic B-spline interpolation (prefilter + 4 bilinear look-ups).
