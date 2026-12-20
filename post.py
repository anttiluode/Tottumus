"""Send one life as a file, then rebuild it in another process that gets only the file.
python post.py send kind seed frames | python post.py receive kind seed"""
import hashlib, sys
import numpy as np
from birth import params
from tottumus.coder import encode
from tottumus.creature import Creature, receive, send
from tottumus.world import life

what, kind, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
c = Creature(params(kind, "habit"), seed=seed)
if what == "send":
    f, _, _ = life(kind, int(sys.argv[4]), seed)
    R, I, B, _ = send(f, c); blob = encode(R, I)
    open("runs/life.tottumus", "wb").write(blob)
    print("sent    ", hashlib.sha256(f.tobytes()).hexdigest()[:16], f.size, "pixels", len(blob), "bytes,", round(8 * len(blob) / f.size, 3), "bits/pixel (predicted", round(B.sum() / f.size, 3), ")")
else:
    f = receive(open("runs/life.tottumus", "rb").read(), c)
    print("rebuilt ", hashlib.sha256(f.tobytes()).hexdigest()[:16], f.size, "pixels; laws it found on the way:", len(c.lib) - 1)
