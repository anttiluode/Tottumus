"""Does a habit save bits? All arms are the same creature with the same tuning budget; only the trace differs.
Tuned on lives 0-99 by the cross-entropy method on bits alone, then scored on lives 100-299.
Here the six laws are already known, so this isolates WHICH LAW TO WAKE from finding laws."""
import json, time
import numpy as np, torch
from tottumus.world import K, KINDS

TOL = 0.03
DEV = "cuda" if torch.cuda.is_available() else "cpu"
ARMS = ("no habit", "habit", "scrambled habit")
NAMES = ("ret", "theta", "probation", "cap", "bad", "half_life", "w")
MU = np.array([0.0, -1.0, -2.0, 0.0, 2.0, 3.9, 0.0]); SD = np.array([1.5, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0])


def decode(th):
    return dict(ret=torch.sigmoid(th[..., 0]), theta=th[..., 1].exp(), probation=th[..., 2].exp(), cap=th[..., 3].exp(),
                bad=torch.sigmoid(th[..., 4]), rho=0.5 ** (1 / th[..., 5].clamp(0, 7).exp()), w=th[..., 6])


@torch.no_grad()
def live(th, arm, C, usual, tie, keep=False, m=0):
    """th (P,7), arm (P,), C (N,T,K) -> bits per pixel (P,N). Same update rule as Creature.observe.
    m: how many other laws may be woken to replay the last frame before changing law (0 = leap blind)."""
    P, (N, T, _) = len(th), C.shape
    p = {k: v[:, None] for k, v in decode(th).items()}
    w = (p["w"] * (arm != 0)[:, None])[..., None]
    f = torch.zeros(P, N, K, device=DEV); b = torch.zeros_like(f); S = torch.zeros(P, N, device=DEV)
    a = tie[:, 0].argmax(-1)[None].expand(P, N).clone(); tot = torch.zeros_like(S); I = torch.arange(N, device=DEV)[None]; A = []
    for t in range(T):
        c = C[I, t, a]; tot += c
        if keep: A.append(a.clone())
        s = torch.minimum(c - usual, p["cap"])
        S = p["ret"] * S + s
        b = (b * p["bad"][..., None]).scatter(-1, a[..., None], s.clamp(min=0)[..., None])
        credit = torch.where(arm[:, None] == 2, (tie[None, :, t, 0].mul(1e6).long() % K).expand(P, N), a)
        f = (f * p["rho"][..., None]).scatter_add(-1, credit[..., None], (1 - p["rho"])[..., None].expand(P, N, 1))
        score = (w * f - b + 1e-6 * tie[None, :, t]).scatter(-1, a[..., None], -torch.inf)
        go = S > p["theta"]
        if m == 0:
            new = score.argmax(-1)
        else:
            top = score.topk(m, -1).indices                                   # the m most expected laws
            rs = torch.minimum(C[I[..., None], t, top] - usual, p["cap"][..., None])
            b = torch.where(go[..., None], b.scatter(-1, top, rs.clamp(min=0)), b)
            q, i = rs.min(-1); new = top.gather(-1, i[..., None])[..., 0]
            go = go & (q < s - TOL)                                           # a jolt is equally loud under every law: stay
        a = torch.where(go, new, a); S = torch.where(go, p["probation"].expand_as(S), S)
    return (tot / T, torch.stack(A, -1)) if keep else tot / T


def load(kind, lo, hi):
    d = [np.load(f"cache/{kind}_{a}.npz") for a in range(lo, hi, 100)]
    return [np.concatenate([x[k] for x in d]) for k in ("C", "z", "j")]


def tune(C, usual, seed, m, gens=30, pop=96, elite=10):
    g = np.random.default_rng(seed); n = len(ARMS); mu = np.tile(MU, (n, 1)); sd = np.tile(SD, (n, 1))
    arm = torch.arange(n, device=DEV).repeat_interleave(pop)
    for _ in range(gens):
        I = g.choice(len(C), 50, replace=False); tie = torch.as_tensor(g.random((50, C.shape[1], K)), device=DEV, dtype=torch.float32)
        th = mu[:, None] + sd[:, None] * g.normal(size=(1, pop, 7))
        B = live(torch.as_tensor(th.reshape(-1, 7), device=DEV, dtype=torch.float32), arm, C[I], usual, tie, m=m).mean(1).cpu().numpy().reshape(n, pop)
        E = np.take_along_axis(th, B.argsort(1)[:, :elite, None], 1)
        mu = 0.3 * mu + 0.7 * E.mean(1); sd = np.maximum(0.3 * sd + 0.7 * E.std(1), 0.04)
    return mu


def ci(d, g):
    m = d[:, g.integers(d.shape[1], size=(4000, d.shape[1]))].mean((0, 2))
    return [round(float(x), 5) for x in (d.mean(), *np.quantile(m, [.025, .975]))]


if __name__ == "__main__":
    import sys
    m = int(sys.argv[1]); g = np.random.default_rng(5); rep = {}
    for kind in (sys.argv[2:] or KINDS):
        t0 = time.time(); tr, _, _ = load(kind, 0, 100); C, z, j = load(kind, 100, 300)
        usual = float(np.median(tr[..., :K].min(-1))); put = lambda x: torch.as_tensor(x, device=DEV, dtype=torch.float32)
        tie = put(g.random((len(C), C.shape[1], K))); arm = torch.arange(3, device=DEV); W, P, A = [], [], []
        for s in range(3):
            mu = tune(put(tr[..., :K]), usual, s, m); b, a = live(put(mu), arm, put(C[..., :K]), usual, tie, True, m)
            W.append(b.cpu().numpy()); P.append(mu); A.append(a.cpu().numpy())
        W, P, A = map(np.stack, (W, P, A)); I = np.indices(z.shape)
        oracle = C[I[0], I[1], z].mean(1); prev = C[..., :K].argmin(-1); aw = np.concatenate([prev[:, :1], prev[:, :-1]], 1)
        refs = {"knows the law (floor)": oracle, "all six awake": C[I[0], I[1], aw].mean(1),
                "best single law": C[..., :K].mean(1).min(1), "nothing changes": C[..., K].mean(1)}
        wrong = {}
        sw = np.argwhere(z[:, 1:] != z[:, :-1]) + [0, 1]; sw = sw[sw[:, 1] < z.shape[1] - 15]
        for i, n in enumerate(ARMS):
            wrong[n] = round(float(np.mean([(A[:, i, l, t:t + 15] != z[l, t:t + 15]).sum(-1).mean() for l, t in sw])), 2)
        rep[kind] = dict(bits={**{n: round(float(W[:, i].mean()), 4) for i, n in enumerate(ARMS)}, **{k: round(float(v.mean()), 4) for k, v in refs.items()}},
                         waste={n: round(float((W[:, i] - oracle).mean()), 4) for i, n in enumerate(ARMS)} | {"all six awake": round(float((refs["all six awake"] - oracle).mean()), 4)},
                         habit_minus_none=ci(W[:, 1] - W[:, 0], g), scrambled_minus_none=ci(W[:, 2] - W[:, 0], g), by_tuning=(W[:, 1] - W[:, 0]).mean(1).round(4).tolist(),
                         wrong_frames_in_15_after_switch=wrong, w=P[:, :, 6].round(3).tolist(), params={n: {k: round(float(v), 4) for k, v in decode(put(P[0, i])).items()} for i, n in enumerate(ARMS)}, usual=usual)
        print(kind, m, round(time.time() - t0), "s", rep[kind]["waste"], rep[kind]["habit_minus_none"], rep[kind]["scrambled_minus_none"], rep[kind]["wrong_frames_in_15_after_switch"], rep[kind]["by_tuning"], flush=True)
        json.dump(rep[kind], open(f"results/compare_{kind}_{m}.json", "w"), indent=1)
