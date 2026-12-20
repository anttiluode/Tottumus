# Tottumus

*Finnish: habit.*

**A creature that is born knowing no laws, discovers them from surprise, and whose habits are part of its compression code.**

It joins [Luotain2](https://github.com/anttiluode/Luotain2), which finds readable laws in moving fields, with
[Taipumus](https://github.com/anttiluode/Taipumus), where a silent trace made practised operations easier to return to.

![One life, and what a habit is worth](figure.png)

## The idea

Know the rule and you only need to store the surprises. With many rules, you must also know which one is running.

| Part | Job |
|---|---|
| Library | the laws found so far, as readable equations |
| Awake law | predicts the next frame; only one at a time |
| Surprise | what the awake law got wrong; this is all that gets stored |
| Pressure | surprise that keeps coming means the law has changed; a single jolt does not |
| **Trace** | how much each law has been used; it only biases which law wakes next |

The receiver runs the same creature on the frames it has already rebuilt, so it finds the same laws and makes the same switches.
**No law and no switch is ever sent.** Their whole cost shows up as surprise, so one number, bits per pixel, scores everything.

## The world

A 64×64 field run by one of six laws: two drifts, a diagonal blur, a nonlinear growth, a "wormhole" link to a pixel (17, −9) away, and an
echo from three frames back. The law changes without notice in 4% of frames. Another 12% get a jolt, which is loud but means nothing.
In *home*, two favourites of that life keep returning. In *uniform*, anything may come next. In *rotate*, laws unused for long come next.

## Results (20 December 2026)

**From birth.** 24 fresh *home* lives of 600 frames, one replay allowed:

| | bits per pixel |
|---|---:|
| LZMA on frame differences | 6.530 |
| "nothing changes" predictor, same coder | 5.775 |
| creature without habit | 5.105 |
| **creature with habit** | **5.090** |
| told the true law at every frame (floor) | 4.972 |

- The habit creatures found 84 laws, and **all 84 match a true one**. They found 69 of the 72 laws that had at least 25 frames in
  their life. The creatures without habit found all 72, so habit may cost a little discovery.
- They changed law 23.7 times per life; the world changed 23.9 times.
- The habit saved 0.015 bits per pixel [0.007, 0.025], in 21 of 24 lives. That is 0.3% of the file, and 11% of the avoidable waste.
- One life was written to a file and rebuilt by a separate process from that file alone: identical, at 5.099 bits per pixel.

**What a habit is worth.** Laws already known, 200 fresh lives per world, three tunings. When surprised, the creature may wake a few other
laws to replay the last frame before it changes. Change in waste caused by the habit, in bits per pixel:

| laws that may replay | home | rotate | uniform |
|---:|---:|---:|---:|
| 0 (leap blind) | **−0.0205** | −0.0023 (unclear) | +0.0056 (worse) |
| 1 | **−0.0126** | −0.0065 | −0.0004 (unclear) |
| 2 | **−0.0077** | −0.0055 | 0.0000 |
| 5 (all others) | 0 | 0 | 0 |

- **Habit stands in for wakefulness.** It matters most when little can be awake, and is worth nothing when every law can be checked. The last
  row must be zero by construction; the fall towards it is the measurement.
- **Replay is the bigger win.** One replay halves the waste by itself (0.167 to 0.081 in *home*), partly because a jolt is loud under every law and
  a real change is not.
- In *rotate*, the tuned habit weight is negative: avoid what you just did.
- A trace credited to random laws does nothing useful.

## Limits

- The world was built so that a habit can help in *home*. The laws fit Luotain2's grammar, and the noise is the kind it handles.
- The habit's own gain is small. Most of the compression comes from finding the laws.
- The trace rule is designed; only its strength and time scale are tuned. Controllers are tuned per world, with the laws known.
- In *home*, 3 of the 90 laws found by creatures without habit matched no true law.
- The receiver needs the same code and library versions, because it repeats floating-point fits.
- The trace is inspired by [the layer 6b theory of attention](https://doi.org/10.1016/j.neuron.2025.11.024). Nothing here is evidence about the brain.
- Coding with switching predictors that the receiver can follow is established. I have not searched for this exact combination.

A first version of the random-trace control was wrong: it never credited the awake law, so a negative weight could rebuild the habit. The
numbers above use the corrected one.

## Run

Needs Luotain2 in a neighbouring folder, or `LUOTAIN2` set to its path.

```bat
python3.13 -m unittest -v test_tottumus
python3.13 birth.py home habit 1011
python3.13 post.py send home 1000 600
python3.13 post.py receive home 1000
```

To repeat the comparison, build the tables (`python3.13 tables.py home 0 100`, then 100 and 200, for each world) and run
`python3.13 compare.py 1 home`, where 1 is the number of replays.

*Built by Claude (Opus 5.5) with Antti Luode.*
