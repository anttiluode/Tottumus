import types, unittest
import numpy as np
from tottumus.world import K, LAWS, NAMES, life, sh
from tottumus.coder import Decoder, choose, encode
from tottumus.creature import Creature, PIX, apply_law, receive, send

S = lambda lag, dy, dx, f="id": ("shift", f, lag, dy, dx)
N4 = [(1, 0), (-1, 0), (0, 1), (0, -1)]
TRUE = [([S(1, -1, -2), S(1, 0, 0)], [0, .72, .24]), ([S(1, 2, 1), S(1, 0, 0)], [0, .72, .24]),
        ([S(1, 0, 0), S(1, 1, 1), S(1, -1, -1)] + [S(1, *d) for d in N4], [0, .36, .2, .2] + [.05] * 4),
        ([S(1, 0, 0)] + [S(1, *d) for d in N4] + [S(1, 0, 0, "cube")], [0, .6] + [.15] * 4 + [-.1]),
        ([S(1, 0, 0)] + [S(1, *d) for d in N4] + [S(1, 17, -9)], [0, .46] + [.1] * 5),
        ([S(1, 0, 0)] + [S(1, *d) for d in N4] + [S(3, -11, 23)], [0, .46] + [.1] * 5)]


class T(unittest.TestCase):
    def test_coder_roundtrip(self):
        g = np.random.default_rng(0)
        r = np.stack([np.rint(g.normal(size=(64, 64)) * s).astype(np.int64) for s in (1, 6, 40, 200)])
        i, b = zip(*[choose(x) for x in r]); blob = encode(r, np.array(i)); d = Decoder(blob)
        for x in r: np.testing.assert_array_equal(d.frame(), x)
        self.assertLess(len(blob) * 8, sum(b) + 64 * 64 + 400)

    def test_grammar_matches_world(self):
        u = np.random.default_rng(1).normal(size=(3, 64, 64))
        for (t, c), L in zip(TRUE, LAWS): np.testing.assert_allclose(apply_law(t, np.array(c), u), L(u), atol=1e-12)

    def test_receiver_rebuilds_life_from_file_alone(self):
        f, _, _ = life("home", 60, 5); R, I, _, _ = send(f, Creature(seed=5))
        np.testing.assert_array_equal(receive(encode(R, I), Creature(seed=5)), f)

    def test_fast_table_version_is_the_same_creature(self):
        import torch, compare
        f, _, _ = life("home", 160, 7); usual = 4.7341
        C = np.array([[choose(f[t] - np.clip(np.rint(L(f[t-3:t] / 64) * 64), -500, 500).astype(int))[1] / PIX for L in LAWS] for t in range(3, 160)], np.float32)
        th = np.array([0.2, -0.7, -1.0, -1.0, 1.5, 4.0, 1.3]); p = {k: float(v) for k, v in compare.decode(torch.tensor(th)).items()}
        put = lambda x: torch.as_tensor(x, device=compare.DEV, dtype=torch.float32)
        tie = np.zeros((1, len(C), K)); tie[0, 0, 2] = 1; tie[0, 1:] = np.arange(K)[::-1] / K
        for m in (0, 1, 3):
            _, A = compare.live(put(th[None]), torch.tensor([1], device=compare.DEV), put(C[None]), usual, put(tie), True, m)
            c = Creature({**p, "m": m}, learn=False); c.lib += [(t, np.array(k, float)) for t, k in TRUE]; c.usual += [usual] * K
            c.f, c.b = np.zeros(K + 1), np.zeros(K + 1); c.a = 3
            c.rng = types.SimpleNamespace(random=lambda n: np.r_[0, np.arange(K)[::-1] / K])
            a = send(f, c)[3][3:] - 1
            np.testing.assert_array_equal(a, A[0, 0].cpu().numpy())


if __name__ == "__main__":
    unittest.main()
