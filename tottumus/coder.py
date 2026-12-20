"""Lossless coding of integer surprises. Each frame's surprises are coded with a rounded bell
curve whose width is one of 64 values; the width costs 6 bits. Streams are interleaved rANS."""
import numpy as np
from scipy.special import ndtr

LEVELS = np.geomspace(1.0, 250.0, 64)
PREC = 16
LOW = np.uint64(1 << 31)


def _table(s):
    R = int(np.ceil(8 * s)) + 8
    e = ndtr((np.arange(-R, R + 2) - 0.5) / s)
    p = np.diff(e)
    n = len(p)
    f = 1 + np.floor(p / p.sum() * ((1 << PREC) - n)).astype(np.int64)
    f[R] += (1 << PREC) - f.sum()
    c = np.concatenate([[0], np.cumsum(f)])
    return R, f, c, PREC - np.log2(f)


TABLES = [_table(s) for s in LEVELS]


def choose(r):
    """Best width for this frame of surprises, and the exact cost in bits (including 6 for the width)."""
    top = int(np.abs(r).max())
    rms = np.sqrt(np.mean(r.astype(float) ** 2))
    i0 = int(np.clip(np.searchsorted(LEVELS, rms), 1, 63))
    best = None
    for i in list(range(max(0, i0 - 2), min(64, i0 + 2))) + list(range(i0 + 2, 64)):
        R, _, _, bits = TABLES[i]
        if top > R:
            continue
        if best is not None and i >= i0 + 2:
            break
        c = float(bits[r.ravel() + R].sum())
        if best is None or c < best[1]:
            best = (i, c)
    if best is None:
        raise ValueError("surprise too large for the coder")
    return best[0], best[1] + 6


def encode(frames_r, idx):
    """Surprises (T, H, W) and widths (T,) -> bytes."""
    T, H, W = frames_r.shape
    x = np.full(W, LOW, np.uint64)
    words = []
    for t in range(T - 1, -1, -1):
        R, f, c, _ = TABLES[idx[t]]
        for y in range(H - 1, -1, -1):
            s = frames_r[t, y].astype(np.int64) + R
            fs, cs = f[s].astype(np.uint64), c[s].astype(np.uint64)
            over = x >= (fs << np.uint64(47))
            if over.any():
                words.append((x[over] & np.uint64(0xFFFFFFFF)).astype(np.uint32))
                x[over] >>= np.uint64(32)
            x = ((x // fs) << np.uint64(PREC)) + x % fs + cs
    body = np.concatenate(words[::-1]) if words else np.empty(0, np.uint32)
    widths = np.packbits(((np.asarray(idx)[:, None] >> np.arange(5, -1, -1)) & 1).astype(np.uint8))
    return np.array([T, H, W], np.uint32).tobytes() + widths.tobytes() + x.tobytes() + body.tobytes()


class Decoder:
    def __init__(self, blob):
        self.T, self.H, self.W = (int(v) for v in np.frombuffer(blob, np.uint32, 3))
        n = (self.T * 6 + 7) // 8
        b = np.unpackbits(np.frombuffer(blob, np.uint8, n, 12))[: self.T * 6].reshape(self.T, 6)
        self.idx = b @ (1 << np.arange(5, -1, -1))
        self.x = np.frombuffer(blob, np.uint64, self.W, 12 + n).copy()
        self.words = np.frombuffer(blob, np.uint32, -1, 12 + n + 8 * self.W)
        self.p = self.t = 0

    def frame(self):
        R, f, c, _ = TABLES[self.idx[self.t]]
        out = np.empty((self.H, self.W), np.int64)
        for y in range(self.H):
            m = (self.x & np.uint64(0xFFFF)).astype(np.int64)
            s = np.searchsorted(c, m, side="right") - 1
            self.x = f[s].astype(np.uint64) * (self.x >> np.uint64(PREC)) + (m - c[s]).astype(np.uint64)
            low = self.x < LOW
            k = int(low.sum())
            if k:
                self.x[low] = (self.x[low] << np.uint64(32)) | self.words[self.p:self.p + k].astype(np.uint64)
                self.p += k
            out[y] = s - R
        self.t += 1
        return out
