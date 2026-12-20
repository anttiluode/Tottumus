"""The creature. One law is awake at a time. It predicts the next frame, feels the surprise, and
decides whether to stay, wake another law, or admit it is lost and go looking for a new law.

Nothing here sees the hidden schedule. Every decision uses only frames already received, so a
receiver running the same creature makes the same decisions and no switch is ever transmitted.

  surprise   s = min(cost - usual cost of this law, cap)
  pressure   S <- ret*S + s ; change law when S > theta ; a newly woken law starts at S = probation
  badness    b_k : how badly law k did when last tried (fades)
  trace      f_k <- rho*f_k + (1-rho)*(k is awake) : the habit. Silent; it only biases who wakes next
  who wakes  the m laws with the largest w*f_k - b_k replay the last frame; the best one takes over only if
             it explains that frame better. After a jolt none does, so the creature stays put. m=0: leap blind.
"""
import os, sys
import numpy as np
from .world import Q, to_int, sh
from .coder import choose

sys.path.insert(0, os.environ.get("LUOTAIN2", os.path.join(os.path.dirname(__file__), "..", "..", "Luotain2")))
PIX = 64 * 64
PARAMS = dict(ret=0.6, theta=0.15, probation=0.05, cap=0.3, bad=0.9, rho=0.98, w=0.0, m=1)
TOL, WINDOW = 0.03, 12


def apply_law(terms, coef, h):
    """Prediction for the next frame from h, the last three frames in field units."""
    F = {"id": lambda a: a, "sq": lambda a: a * a, "cube": lambda a: a ** 3}
    out = np.full(h[0].shape, float(coef[0]))
    for t, c in zip(terms, coef[1:]):
        if t[0] == "shift":
            out += c * sh(F[t[1]](h[-t[2]]), t[3], t[4])
        else:
            out += c * sh(h[-t[1]], t[2], t[3]) * sh(h[-t[1]], t[4], t[5])
    return out


def frame_bits(rms):
    """Bits per pixel of a bell curve with this width (in integer steps)."""
    return np.log2(np.maximum(rms, 0.3) * np.sqrt(2 * np.pi * np.e))


def find_law(frames, seed):
    """Run Luotain2 on a short stretch of frames. Alternate frames train and validate. Frames that
    stay loud under the first law found (jolts, or frames from another law) are dropped once.
    Returns (law, usual cost, trustworthy): jolts are lone loud frames, so several loud frames in a
    row mean the stretch mixes two laws and the result is a chimera."""
    from luotain2.discover import Discoverer
    from luotain2.stream import Stream
    u = np.asarray(frames, float) / Q
    targets = np.arange(3, len(u))

    def stream(tt):
        s = Stream(u, max_lag=3)
        s.targets = tt
        s.y = u[tt].reshape(-1)
        s.n = s.y.size
        return s

    keep = targets
    for _ in range(2):
        law = Discoverer(max_lag=3, margin=32, seed=seed).run(stream(keep[::2]), stream(keep[1::2]), record_every=False)
        rms = np.array([np.sqrt(np.mean((u[t] - apply_law(law.terms, law.coef, u[t - 3:t])) ** 2)) for t in targets]) * Q
        quiet = rms < 1.10 * np.quantile(rms, 0.3)
        if quiet.sum() < 4:
            break
        keep = targets[quiet]
    run = max(len(x) for x in "".join("q" if q else "L" for q in quiet).split("q"))
    return law, float(frame_bits(np.median(rms[quiet]))), bool(run < 3 and quiet.mean() > 0.6)


class Creature:
    HOLD = 0   # library slot 0: "nothing changes", the only thing it is born with

    def __init__(self, params=None, seed=0, learn=True, log=None):
        self.p = {**PARAMS, **(params or {})}
        self.lib = [([("shift", "id", 1, 0, 0)], np.array([0.0, 1.0]))]
        self.usual = [np.inf]
        self.f, self.b = np.zeros(1), np.zeros(1)
        self.rng = np.random.default_rng(seed)
        self.seed, self.learn = seed, learn
        self.hist, self.a, self.S, self.lost = [], 0, 0.0, 0
        self.replays = 0
        self.events = log if log is not None else []

    def predict(self):
        if len(self.hist) < 3:
            return self.hist[-1].astype(np.int64) if self.hist else np.zeros((64, 64), np.int64)
        h = np.asarray(self.hist[-3:], float) / Q
        return to_int(apply_law(*self.lib[self.a], h))

    def observe(self, frame, bits):
        p, t = self.p, len(self.hist)
        self.hist.append(np.asarray(frame))
        if t < 3:
            return
        c, a = bits / PIX, self.a
        self.b *= p["bad"]
        self.f *= p["rho"]
        if a != self.HOLD:
            self.f[a] += 1 - p["rho"]
        s = min(c - self.usual[a], p["cap"]) if a != self.HOLD else p["cap"]
        self.S = p["ret"] * self.S + s
        self.b[a] = max(s, 0) if a != self.HOLD else 10.0
        if a != self.HOLD and s < TOL and self.S < p["theta"]:
            self.lost = 0
            return
        if self.S > p["theta"] and len(self.lib) > 1:
            score = p["w"] * self.f - self.b + 1e-6 * self.rng.random(len(self.f))
            score[self.HOLD] = score[a] = -np.inf
            if np.isfinite(score).any():
                new, go = int(np.argmax(score)), True
                if p["m"]:
                    top = [k for k in np.argsort(-score)[:p["m"]] if np.isfinite(score[k])]
                    h = np.asarray(self.hist[-4:-1], float) / Q
                    q = []
                    for k in top:
                        ck = choose(self.hist[-1].astype(np.int64) - to_int(apply_law(*self.lib[k], h)))[1] / PIX
                        q.append(min(ck - self.usual[k], p["cap"])); self.b[k] = max(q[-1], 0)
                    self.replays += len(top)
                    new, go = int(top[int(np.argmin(q))]), min(q) < s - TOL
                if go:
                    self.a, self.S = new, p["probation"]
                    self.events.append((t, "wake", new))
        self.lost += 1
        if self.learn and self.lost >= WINDOW + len(self.lib) - 1:
            self._search(t)

    def _search(self, t):
        """Nothing known has worked for a while. Ask Luotain2 what the recent frames obey."""
        fr = np.asarray(self.hist[-(WINDOW + 3):])
        law, usual, sound = find_law(fr, self.seed)
        u = fr.astype(float) / Q
        T = range(3, len(u))
        costs = lambda q: np.array([frame_bits(np.sqrt(np.mean((u[i] - apply_law(*q, u[i - 3:i])) ** 2)) * Q) for i in T])
        new = costs((law.terms, law.coef))
        old = [np.median(costs(q)) for q in self.lib]
        k = int(np.argmin(old))
        self.lost = WINDOW // 2                       # if this fails, look again after half a window
        if k != self.HOLD and old[k] < np.median(new) + TOL:
            self.a, self.S, self.b[k] = k, 0.0, 0.0    # it was a known law after all
            self.events.append((t, "recognise", k))
            return
        if not sound or not law.terms or old[self.HOLD] - usual < TOL:
            self.events.append((t, "no law"))
            return
        same = [k for k in range(1, len(self.lib)) if set(self.lib[k][0]) == set(law.terms)]
        if same:                                      # a sharper version of a law it already has
            k = same[0]
            self.lib[k], self.usual[k] = (list(law.terms), np.asarray(law.coef, float)), usual
            self.a, self.S, self.lost, self.b[k] = k, 0.0, 0, 0.0
            self.events.append((t, "sharpen", k, law.describe(3)))
            return
        self.lib.append((list(law.terms), np.asarray(law.coef, float)))
        self.usual.append(usual)
        self.f, self.b = np.append(self.f, 0.0), np.append(self.b, 0.0)
        self.a, self.S, self.lost = len(self.lib) - 1, 0.0, 0
        self.events.append((t, "new law", self.a, law.describe(3)))


def send(frames, creature):
    """Surprises, their widths, and bits per frame."""
    R, I, B, A = [], [], [], []
    for x in frames:
        r = x.astype(np.int64) - creature.predict()
        i, bits = choose(r)
        A.append(creature.a)
        creature.observe(x, bits)
        R.append(r); I.append(i); B.append(bits)
    return np.asarray(R), np.asarray(I), np.asarray(B), np.asarray(A)


def receive(blob, creature):
    """Rebuild every frame from the file alone."""
    from .coder import Decoder
    d, out = Decoder(blob), []
    for _ in range(d.T):
        r = d.frame()
        x = creature.predict() + r
        creature.observe(x.astype(np.int16), choose(r)[1])
        out.append(x)
    return np.asarray(out, np.int16)
