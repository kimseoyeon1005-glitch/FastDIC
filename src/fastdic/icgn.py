"""Conventional subset DIC used as the accuracy / runtime baseline and as the
automatic fallback: IC-GN (inverse-compositional Gauss-Newton), first-order
(affine) shape function, ZNSSD criterion, cubic B-spline grey-value interpolation.
Vectorised over subsets with torch so it runs on CPU or GPU."""
import torch
from .core import grad, gblur, sample, bspline_prefilter


@torch.no_grad()
def icgn(ref, cur, xs, ys, u0, v0, half=15, iters=15, tol=1e-3, chunk=6000, pre_sigma=0.8):
    """ref, cur: raw images [1,1,H,W] in [0,1]. xs, ys: integer node coords [N].
    u0, v0: initial guess [N]. Returns u, v, zncc, n_iter (all [N])."""
    dev = ref.device
    ref = gblur(ref, pre_sigma)
    cur = bspline_prefilter(gblur(cur, pre_sigma))
    gx, gy = grad(ref)
    S = 2 * half + 1
    o = torch.arange(-half, half + 1, device=dev)
    dy, dx = torch.meshgrid(o, o, indexing="ij")
    dxf, dyf = dx.float(), dy.float()
    N = xs.numel()
    U = torch.empty(N, device=dev)
    V = torch.empty(N, device=dev)
    C = torch.empty(N, device=dev)
    NI = torch.zeros(N, device=dev)
    eye = torch.eye(3, device=dev)
    for s in range(0, N, chunk):
        x = xs[s:s + chunk].long()
        y = ys[s:s + chunk].long()
        n = x.numel()
        iy = y[:, None, None] + dy[None]
        ix = x[:, None, None] + dx[None]
        f = ref[0, 0][iy, ix]
        fx = gx[0, 0][iy, ix]
        fy = gy[0, 0][iy, ix]
        fd = f - f.mean((1, 2), keepdim=True)
        fn = fd.pow(2).sum((1, 2), keepdim=True).sqrt().clamp_min(1e-6)
        J = torch.stack([fx, fx * dxf, fx * dyf, fy, fy * dxf, fy * dyf], -1)  # n,S,S,6
        Hs = torch.einsum("nabi,nabj->nij", J, J)
        Hs = Hs + 1e-6 * torch.diagonal(Hs, dim1=1, dim2=2).mean(1)[:, None, None] * torch.eye(6, device=dev)
        Hinv = torch.linalg.inv(Hs)
        Wm = eye[None].repeat(n, 1, 1)
        Wm[:, 0, 2] = u0[s:s + chunk]
        Wm[:, 1, 2] = v0[s:s + chunk]
        act = torch.ones(n, dtype=torch.bool, device=dev)
        zn = torch.zeros(n, device=dev)
        for it in range(iters):
            a = act.nonzero()[:, 0]
            if a.numel() == 0:
                break
            W_ = Wm[a]
            xw = x[a, None, None] + W_[:, 0, 0, None, None] * dxf + W_[:, 0, 1, None, None] * dyf + W_[:, 0, 2, None, None]
            yw = y[a, None, None] + W_[:, 1, 0, None, None] * dxf + W_[:, 1, 1, None, None] * dyf + W_[:, 1, 2, None, None]
            g = sample(cur, xw.reshape(1, -1, S), yw.reshape(1, -1, S)).reshape(-1, S, S)
            gd = g - g.mean((1, 2), keepdim=True)
            gn = gd.pow(2).sum((1, 2), keepdim=True).sqrt().clamp_min(1e-6)
            r = fd[a] - (fn[a] / gn) * gd
            zn[a] = 1 - 0.5 * (fd[a] / fn[a] - gd / gn).pow(2).sum((1, 2))
            b = torch.einsum("nabi,nab->ni", J[a], r)
            dp = -torch.einsum("nij,nj->ni", Hinv[a], b)
            bad = ~torch.isfinite(dp).all(1) | (dp[:, [0, 3]].abs().amax(1) > 2.0) | (dp[:, [1, 2, 4, 5]].abs().amax(1) > 0.2)
            dp[bad] = 0
            dW = eye[None].repeat(a.numel(), 1, 1)
            dW[:, 0, 0] += dp[:, 1]
            dW[:, 0, 1] = dp[:, 2]
            dW[:, 0, 2] = dp[:, 0]
            dW[:, 1, 0] = dp[:, 4]
            dW[:, 1, 1] += dp[:, 5]
            dW[:, 1, 2] = dp[:, 3]
            Wm[a] = W_ @ torch.linalg.inv(dW)
            NI[s + a] += 1
            conv = ((dp[:, 0] ** 2 + dp[:, 3] ** 2).sqrt() < tol) | bad
            act[a[conv]] = False
            zn[a[bad]] = 0   # diverged subset: keep last estimate, flag with ZNCC = 0
        U[s:s + n] = Wm[:, 0, 2]
        V[s:s + n] = Wm[:, 1, 2]
        C[s:s + n] = zn
    return U, V, C, NI


def node_grid(H, W, step=8, half=15, margin=24, device="cpu"):
    lo = half + margin
    ys = torch.arange(lo, H - lo, step, device=device)
    xs = torch.arange(lo, W - lo, step, device=device)
    Y, X = torch.meshgrid(ys, xs, indexing="ij")
    return X, Y
