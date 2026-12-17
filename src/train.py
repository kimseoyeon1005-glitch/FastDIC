"""Train LKNet on synthetic pairs generated on the fly (exact ground truth).

    python src/train.py --steps 12000 --out models/lknet.pt

Real textures come only from the LEFT 65 % of the two *reference* micrographs;
the right 35 % and all procedural validation seeds are never trained on."""
import argparse, os, sys, time, json
import numpy as np, cv2, torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
from fastdic.core import prep, to_tensor, bspline_prefilter
from fastdic.synth import make_batch
from fastdic.model import LKNet, lk_features
from fastdic.io import load_image, TRAIN_FRACTION


def loss_fn(flow, logb, u_q, crop=3):
    s = (slice(None), slice(None), slice(crop, -crop), slice(crop, -crop))
    err = (flow - u_q)[s].abs()
    lb = logb[s]
    return (err * torch.exp(-lb) + lb).mean() + err.mean(), err.mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=12)
    ap.add_argument("--n", type=int, default=192)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--data", default="data/AI_DIC")
    ap.add_argument("--out", default="models/lknet.pt")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    gen = torch.Generator().manual_seed(a.seed)
    bank = []
    for f in ["Referenz oben.tif", "Referenz 2500 oben.bmp"]:
        img = to_tensor(load_image(os.path.join(a.data, f)), "cpu")
        bank.append(img[..., : int(img.shape[-1] * TRAIN_FRACTION)])
    net = LKNet().to(dev)
    print("params: %.2f M" % (sum(p.numel() for p in net.parameters()) / 1e6))
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    log, t0, ema = [], time.time(), None
    for step in range(1, a.steps + 1):
        with torch.no_grad():
            ref, cur, u, _ = make_batch(a.bs, a.n, dev, gen, bank=bank)
            ref, cur = prep(ref), prep(cur)
            cc = bspline_prefilter(cur)
            u_q = F.avg_pool2d(u, 4)
        flow = torch.zeros_like(u_q)
        loss = 0.0
        for it in range(2):                      # two unrolled Gauss-Newton iterations
            with torch.no_grad():
                feats, cands = lk_features(ref, cc, flow)
            res, logb, _ = net(feats, cands)
            pred = flow + res
            l, err = loss_fn(pred, logb, u_q)
            loss = loss + l
            flow = pred.detach()
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        ema = float(err) if ema is None else 0.98 * ema + 0.02 * float(err)
        if step % 200 == 0 or step == 1:
            print(f"step {step:6d}  loss {float(loss):+.4f}  |err| {float(err):.4f}  ema {ema:.4f} px  {time.time()-t0:.0f}s", flush=True)
            log.append(dict(step=step, loss=float(loss), mae=float(err), ema=ema, t=time.time() - t0))
        if step % 2000 == 0 or step == a.steps:
            torch.save(dict(model=net.state_dict(), step=step, args=vars(a)), a.out)
            json.dump(log, open(a.out.replace(".pt", "_log.json"), "w"))
    print("done", time.time() - t0)


if __name__ == "__main__":
    main()
