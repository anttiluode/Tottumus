"""A 64x64 field whose law keeps changing. The creature is never told which law runs, when it
changes, or what the laws are.

Frames are integers (u = frame / Q), so a frame can be coded without any loss. Noise becomes part
of the state. Now and then a jolt shakes one frame: loud surprise that is NOT a change of law."""
import numpy as np

N, Q = 64, 64
NOISE, JOLT, P_JOLT, HAZARD, HOME = 0.10, 0.40, 0.12, 0.04, 0.85
NAMES = ["drift", "counterdrift", "diagonal", "growth", "wormhole", "echo"]
KINDS = ("home", "uniform", "rotate")


def sh(u, dy, dx):
    return np.roll(u, (-dy, -dx), (-2, -1))


def near(u):
    return sh(u, 1, 0) + sh(u, -1, 0) + sh(u, 0, 1) + sh(u, 0, -1)


LAWS = [
    lambda h: 0.72 * sh(h[-1], -1, -2) + 0.24 * h[-1],
    lambda h: 0.72 * sh(h[-1], 2, 1) + 0.24 * h[-1],
    lambda h: 0.36 * h[-1] + 0.20 * (sh(h[-1], 1, 1) + sh(h[-1], -1, -1)) + 0.05 * near(h[-1]),
    lambda h: 0.60 * h[-1] + 0.15 * near(h[-1]) - 0.10 * h[-1] ** 3,
    lambda h: 0.46 * h[-1] + 0.10 * near(h[-1]) + 0.10 * sh(h[-1], 17, -9),
    lambda h: 0.46 * h[-1] + 0.10 * near(h[-1]) + 0.10 * sh(h[-3], -11, 23),
]
K = len(LAWS)


def schedule(kind, T, g):
    """Which law runs at each frame. home: two favourites of this life keep returning.
    uniform: anything next. rotate: one of the three laws unused for longest comes next."""
    z = np.empty(T, int)
    home = g.permutation(K)[:2]
    last = -g.random(K)
    z[0] = g.integers(K)
    last[z[0]] = 0
    for t in range(1, T):
        c = z[t - 1]
        z[t] = c
        if g.random() < HAZARD:
            others = [k for k in range(K) if k != c]
            if kind == "home" and g.random() < HOME:
                others = [k for k in home if k != c]
            elif kind == "rotate":
                others = sorted(others, key=lambda k: last[k])[:3]
            z[t] = g.choice(others)
        last[z[t]] = t
    return z, home


def to_int(u):
    """A prediction as an integer frame, inside the range a frame can have."""
    return np.clip(np.rint(u * Q), -500, 500).astype(np.int64)


def life(kind, T, seed):
    """Integer frames (T, N, N), the hidden law at each frame, and where the jolts fell."""
    g = np.random.default_rng([11, KINDS.index(kind), seed])
    z, home = schedule(kind, T, g)
    jolt = g.random(T) < P_JOLT
    f = np.empty((T, N, N), np.int16)
    k = np.fft.fftfreq(N) * N
    amp = np.exp(-(k[:, None] ** 2 + k[None] ** 2) / (2 * 4.0 ** 2))
    for t in range(T):
        if t < 3:
            u = np.fft.ifft2(amp * np.fft.fft2(g.standard_normal((N, N)))).real
            u = 0.8 * u / u.std()
        else:
            u = LAWS[z[t]](f[t - 3:t] / Q)
            u = u + (JOLT if jolt[t] else NOISE) * g.standard_normal((N, N))
        f[t] = to_int(u)
    return f, z, jolt
