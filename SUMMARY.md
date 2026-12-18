# FastDIC: physics-informed, quasi-online DIC for in-situ microscopy

**Challenge 1.23 — AI-Based Displacement and Strain Measurement as a Fast Alternative to Digital Image Correlation**
Machine Learning for Microscopy Hackathon 3 · Seoyeon Kim (KAIST), individual submission · Code: https://github.com/kimseoyeon1005-glitch/FastDIC

## Problem

Subset DIC solves one iterative optimisation per measurement point and per image, so full-field strain maps
arrive only after the test. The challenge asks for a method that returns displacement, strain and a
reliability measure from a reference/current image pair before the next image is acquired, with accuracy
comparable to conventional DIC, robust to noise, brightness drift, localisation and cracks.

## Approach

**1. Dense Gauss–Newton on the GPU.** Displacements live on a 4 px node grid. One iteration warps the current
image with the current field (cubic B-spline), forms the products of image gradients and residual, pools
them, and solves a 2×2 system per node. All windows share this work, so a 6 MP image costs tens of
milliseconds per iteration. A phase-correlation shift and a 5-level pyramid handle displacements of tens of
pixels.

**2. LKNet (0.85 M parameters).** Our first attempt, a U-Net regressing displacement directly from the two
images, did not converge in the time available. We replaced it with a network that sees the *normal
equations* instead of pixels: structure tensor, gradient-weighted residual, and the closed-form
Gauss–Newton updates for three Gaussian windows (σ = 4, 10, 24 px). It outputs per-node blending weights
over the three window sizes, a bounded correction (±0.1 px) and a Laplace scale per component. This is a
learned, spatially adaptive subset size: small windows near shear bands and cracks, large windows where the
image is noisy. Initialised with zero head weights it reproduces classical Lucas–Kanade exactly, so training
starts at the classical solution. Three such iterations are run at full resolution.

**3. Training data with exact ground truth.** Pairs are rendered on the fly: a texture (crops of the provided
reference micrographs, or procedural speckle / cell-network patterns) is defined on a 3× oversampled grid,
the reference is sampled at `X + u(X)` and area-averaged, so `u` is the exact reference-frame displacement.
Fields: rigid, affine, smooth random, shear bands, cracks and mixtures, amplitude 0.02–4 px. Disturbances:
noise, gain/offset/gamma, defocus blur, pattern-loss blobs. Loss: Laplace negative log-likelihood + L1 over
two unrolled iterations. 5 000 steps, 17 minutes on an RTX 3050.

**4. Outputs and traceability.** `u, v` (px and µm), `εxx, εyy, εxy` (small-strain or Green–Lagrange),
principal and von Mises strain, runtime, and a confidence map = local ZNCC after warping × predicted
uncertainty × field-of-view check. Low-confidence nodes can be re-measured with a vectorised subset IC-GN
(affine shape function, ZNSSD), which is also our "conventional DIC" baseline. A live script processes an
image series with the previous field as initial guess (or incrementally with accumulation) and writes a
dashboard per frame.

## Results (RTX 3050, 6 GB)

| | pyramid LK | **LKNet** | subset IC-GN |
|---|---|---|---|
| displacement RMSE, clean uniform 2 % strain [px] | 0.0034 | 0.0033 | **0.0009** |
| displacement RMSE, clean shear band [px] | 0.035 | **0.021** | 0.057 |
| displacement RMSE, noisy smooth heterogeneous [px] | 0.054 | **0.040** | 0.079 |
| displacement RMSE, noisy crack [px] | 0.092 | **0.079** | 0.109 |
| strain RMSE, noisy smooth heterogeneous [µε] | 406 | **376** | 546 |
| runtime, 3072×2048 crack pair | 338 ms | 574 ms (500 ms tracking) | 4.7 s GPU / ≈38 s CPU |
| runtime, 2048×1536 pair | 186 ms | 298 ms (252 ms tracking) | 6.0 s GPU / ≈49 s CPU |
| measurement points | 393 k / 197 k | 393 k / 197 k | 94 k / 46 k |

Synthetic numbers are on held-out textures (image regions and procedural seeds not used for training; see the overlap caveat below).
Sub-pixel bias stays below 0.0015 px for all three methods. On the experimental crack pair LKNet and IC-GN
agree to 0.05 px (median) where both are confident; the crack is flagged by the confidence map and the
fields show mode-I opening of about 0.6 µm at the image edge. In a simulated tensile test on a real
micrograph (3.5 % strain with a localising shear band) the pipeline runs at ≈135 ms per 1.5 MP frame and
the virtual extensometer follows the imposed strain within 30 µε before and 440 µε after localisation.

![accuracy](results/bench_accuracy_noisy.png)
![live](results/live/frame_0020.png)
![crack](results/real_crack_net.png)

## What the results do and do not show

* The method is fast enough for quasi-online use at frame intervals of ~0.5 s for 6 MP images on a
  laptop-class GPU, with 4× denser output than the baseline.
* Most of the speed comes from the dense GPU formulation; the network adds 110–240 ms and lowers the error by
  10–55 % on noisy or heterogeneous fields. For clean homogeneous deformation subset IC-GN remains about
  3× more accurate, because its affine shape function is exact there.
* The baseline is our own IC-GN, not a commercial package, and its CPU time is extrapolated from 10 % of the
  nodes. Ratios against a specific product will differ.
* The predicted uncertainty ranks errors only moderately (Spearman 0.39) and is over-confident for the best
  nodes (0.010 px predicted, 0.016 px actual). Confidence should be read as a flag, not as an error bar.
* Cracks are detected, not resolved: the jump is smeared over one window.
* "Held-out" is weaker than it sounds: the 2500× image shows the centre of the 1000× field, so part of its
  test region may overlap the 1000× training region, and the simulated tensile test uses a training-region texture.
* The uncertainty cut-off in the confidence map was set by hand after inspecting the two experimental pairs.
* Only two experimental pairs from one SEM were available and no experimental ground truth exists.
  Transfer to light microscopy and painted speckle is untested.

## Follow-up we would do next

A rigid-body stage-translation series on the real microscope would give experimental ground truth for
noise floor and scan-distortion bias; a comparison against the group's production DIC software on a full
test series would replace our own baseline; and discontinuity-aware windows (splitting the window along a
detected crack) would turn the crack flag into a crack-opening measurement.
