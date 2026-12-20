"""Bits per pixel of every frame under every true law, for many lives. Lets controllers be compared
on thousands of lives without recoding each one. Usage: python tables.py kind first count"""
import sys
from pathlib import Path
import numpy as np
from tottumus.world import K, LAWS, Q, life, to_int
from tottumus.coder import choose

T = 500


def table(kind, seed):
    f, z, j = life(kind, T, seed)
    C = np.empty((T - 3, K + 1), np.float32)
    for t in range(3, T):
        h = f[t - 3:t] / Q
        for k in range(K):
            C[t - 3, k] = choose(f[t] - to_int(LAWS[k](h)))[1] / 4096
        C[t - 3, K] = choose(f[t].astype(int) - f[t - 1])[1] / 4096
    return C, z[3:], j[3:]


if __name__ == "__main__":
    kind, a, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    C, z, j = zip(*[table(kind, s) for s in range(a, a + n)])
    Path("cache").mkdir(exist_ok=True)
    np.savez_compressed(f"cache/{kind}_{a}.npz", C=np.stack(C), z=np.stack(z), j=np.stack(j))
