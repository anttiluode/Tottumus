import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from tottumus.world import NAMES
BLUE, ORANGE, INK, MUTE, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": INK, "axes.labelcolor": MUTE, "xtick.color": MUTE, "ytick.color": INK})
d = json.load(open("runs/home_habit_1011.json")); z, a, T = np.array(d["z"]), np.array(d["awake"]), len(d["z"])
idx = [NAMES.index(f[0]) for f in d["found"]]
rows = sorted({int(x) for x in z}, key=lambda k: -(z == k).sum())
fig, (A, B) = plt.subplots(1, 2, figsize=(13, 4.3), width_ratios=[2.3, 1], layout="constrained")
for y, k in enumerate(rows):
    for e in np.flatnonzero(np.diff(np.r_[0, z == k, 0])).reshape(-1, 2): A.axvspan(*e, ymin=1 - (y + .88) / len(rows), ymax=1 - (y + .12) / len(rows), color="#d9d9d9", lw=0)
    if k in idx:
        t = np.flatnonzero(a == idx.index(k) + 1); A.plot(t, np.full(len(t), y), "|", color=BLUE, ms=11, mew=1.1)
for t, kind, *r in d["events"]:
    if kind == "new law": A.annotate("found", (t, rows.index(idx[r[0] - 1]) - .40), ha="center", va="bottom", fontsize=8, color=INK)
A.set(yticks=range(len(rows)), yticklabels=[NAMES[k] for k in rows], ylim=(len(rows) - .5, -.5), xlim=(0, T), xlabel="frame")
A.set_title("One life from birth. Grey: the hidden law. Blue: the law the creature has awake", loc="left", fontsize=11)
M = [0, 1, 2, 5]; R = [json.load(open(f"results/compare_home_{m}.json"))["waste"] for m in M]
for n, c, dy in (("no habit", ORANGE, 8), ("habit", BLUE, -15)):
    v = [r[n] for r in R]; B.plot(range(4), v, "-o", color=c, lw=2, ms=8, mec="white", mew=1.5, label=n)
B.annotate("no habit", (0, R[0]["no habit"]), (10, 4), textcoords="offset points"); B.annotate("habit", (0, R[0]["habit"]), (-8, -20), textcoords="offset points", ha="center")
B.set(xlim=(-.35, 3.25), xticks=range(4), xticklabels=["0\n(leap blind)", "1", "2", "5\n(all others)"], ylim=(0, .19), xlabel="laws that may replay the last frame", ylabel="wasted bits per pixel")
B.grid(axis="y", color=GRID, lw=.8); B.set_axisbelow(True); B.legend(frameon=False, loc="upper right")
B.set_title("A habit is worth most when little can wake", loc="left", fontsize=11)
for x in (A, B):
    for s in ("top", "right", "left"): x.spines[s].set_visible(False)
    x.spines["bottom"].set_color("#bbbbbb"); x.tick_params(length=0)
fig.savefig("figure.png", dpi=150)
