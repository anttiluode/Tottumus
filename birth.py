"""Whole lives from birth: no laws given. python birth.py kind arm seed [frames]"""
import json, sys, time, lzma
from pathlib import Path
import numpy as np
from tottumus.world import K, LAWS, NAMES, Q, life, to_int
from tottumus.coder import choose
from tottumus.creature import Creature, PIX, send, apply_law


def params(kind, arm, m=1):
    q = dict(json.load(open(Path(__file__).parent / f"results/compare_{kind}_{m}.json"))["params"][arm])
    if arm == "no habit":
        q["w"] = 0.0
    return {**q, "m": m}


def which(q, u):
    """Which hidden law a found law really is: fit on fresh fields; None if it matches none."""
    e = [np.sqrt(np.mean((apply_law(*q, u) - L(u)) ** 2)) for L in LAWS]
    k = int(np.argmin(e))
    return (NAMES[k] if e[k] < 0.03 else None), float(e[k])


if __name__ == "__main__":
    kind, arm, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]); T = int(sys.argv[4]) if len(sys.argv) > 4 else 600
    f, z, j = life(kind, T, seed); t0 = time.time()
    c = Creature(params(kind, arm), seed=seed); R, I, B, A = send(f, c)
    floor = [choose(f[t] - to_int(LAWS[z[t]](f[t - 3:t] / Q)))[1] for t in range(3, T)]
    hold = [choose(f[t].astype(int) - f[t - 1])[1] for t in range(3, T)]
    u = life("uniform", 60, 9999)[0][-3:] / Q
    found = [which(q, u) for q in c.lib[1:]]
    d = np.diff(f.astype(np.int16), axis=0, prepend=0).astype("<i2").tobytes()
    out = dict(kind=kind, arm=arm, seed=seed, bits=float(B[3:].mean() / PIX), floor=float(np.mean(floor) / PIX), hold=float(np.mean(hold) / PIX),
               lzma=8 * len(lzma.compress(d, preset=9)) / f.size, curve=(B[3:] / PIX).round(4).tolist(), floor_curve=(np.array(floor) / PIX).round(4).tolist(),
               hold_curve=(np.array(hold) / PIX).round(4).tolist(), z=z.tolist(), awake=A.tolist(), jolt=j.astype(int).tolist(),
               found=found, lived=[NAMES[k] for k in range(K) if (z == k).sum() >= 25], events=[e for e in c.events if e[1] != "wake"],
               wakes=sum(e[1] == "wake" for e in c.events), switches=int((np.diff(z) != 0).sum()), replays=c.replays, seconds=time.time() - t0)
    Path("runs").mkdir(exist_ok=True)
    json.dump(out, open(f"runs/{kind}_{arm.replace(' ', '-')}_{seed}.json", "w"), default=float)
