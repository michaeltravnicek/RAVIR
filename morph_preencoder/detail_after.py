# The shortcut (+skip) and the enlarged input (+zoom) against morph4, seed 42, own_test. Main number: thin vessels found when the threshold of every
# network is chosen so that its share of false vessel pixels equals the one of morph4 at its usual answer.
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import interpret_ravir as I
import ravir_small as m
from crop_ravir import thin_line

base, D = m.base, m.r.HERE / "results/ravir_small_test"
test = base.SampleDataset(base.DATA.parent / "own_test", 768, base.val_transform(base.TrainingConfig(image_size=768)))
I.MASKS = MASKS = [np.asarray(x) for x in test.masks]
I.THIN = THIN = [thin_line(x) for x in MASKS]
V = {"morph4": "morfologie bez úprav", "morph4+skip": "se zkratkou", "morph4+zoom": "se zvětšeným vstupem"}


def at(vessels):
    """Share of false pixels among the found ones, thin vessels found, for the four binary answers."""
    false = sum((v & (y == 0)).sum() for v, y in zip(vessels, MASKS)) / max(1, sum(v.sum() for v in vessels))
    return float(false), float(sum((v & t).sum() for v, t in zip(vessels, THIN)) / sum(t.sum() for t in THIN))


def equal_false(p, target):
    """The threshold on the probability of a vessel (1 - background) with the given share of false pixels, by bisection (the share falls with it)."""
    low, high = 0.001, 0.999
    for _ in range(30):
        t = (low + high) / 2
        low, high = (t, high) if at([1 - x[0] > t for x in p])[0] > target else (low, t)
    return high, *at([1 - x[0] > high for x in p])


prob = {(v, s): [x.astype(np.float32) for x in np.load(D / f"{v}_{s}.npz")["prob"]] for v in V for s in (42, 1, 2) if (D / f"{v}_{s}.npz").exists()}
target = at([x.argmax(0) > 0 for x in prob["morph4", 42]])[0]
answers, out = {}, {}
for (v, s), p in prob.items():
    r, n = json.loads((D / f"{v}_{s}.json").read_text()), I.numbers(p)
    answers[v, s] = a = [base.vote_segments(x) for x in p]
    t, false, thin = equal_false(p, target)
    out[f"{v}_{s}"] = {"voted": r["prob"]["voted"], "plain": r["prob"]["plain"], "swapped": r["prob"]["swapped"], "vessels": r["prob"]["vessels"], "thin_usual": round(n["thin_found"], 4),
                       "false_usual": round(n["false_share"], 4), "threshold": round(t, 3), "false_equal": round(false, 4), "thin_equal": round(thin, 4), "minutes": r["minutes"], "last_loss": r["losses"][-1],
                       "nopre": r["nopre"]["voted"], "dice_pictures": [round(base.mean_dice(x, y), 3) for x, y in zip(a, MASKS)],
                       "thin_pictures": [round(float(((x > 0) & k).sum() / k.sum()), 3) for x, k in zip(a, THIN)]}
    print(f"{v}_{s}", json.dumps(out[f"{v}_{s}"]))
(D / "detail_numbers.json").write_text(json.dumps(out, indent=1) + "\n")

ARTERY, VEIN, SWAP, OTHER, BACK, INK = "#e34948", "#3987e5", "#ffd21f", "#6f6e69", "#111110", "#f4f3ee"
rgb = lambda c: np.array(matplotlib.colors.to_rgb(c))


def paint(a, y):
    o = np.tile(rgb(BACK), (*y.shape, 1))
    o[(a > 0) != (y > 0)] = rgb(OTHER)
    for c, k in ((1, ARTERY), (2, VEIN)):
        o[(a == c) & (y == c)] = rgb(k)
    o[(a > 0) & (y > 0) & (a != y)] = rgb(SWAP)
    return o


rows = [(1, np.s_[230:614, 330:714]), (0, np.s_[120:504, 0:384])]  # the place of 4_pas.png, and thin vessels of picture 1
fig, axes = plt.subplots(2, 5, figsize=(20, 9), facecolor=BACK, layout="constrained")
fig.get_layout_engine().set(h_pad=0.12)
comma = lambda x: f"{x:.3f}".replace(".", ",")
for ax, (i, s) in zip(axes, rows):
    panels = [(np.asarray(test.images[i])[s], f"výřez snímku {i + 1}"), (paint(MASKS[i], MASKS[i])[s], "správná maska")]
    panels += [(paint(answers[v, 42][i], MASKS[i])[s], f"{name}\nDice celého snímku {comma(out[v + '_42']['dice_pictures'][i])}") for v, name in V.items()]
    for a, (x, t) in zip(ax, panels):
        a.imshow(x, interpolation="nearest"), a.set_title(t, color=INK, fontsize=13), a.axis("off")
fig.legend(handles=[matplotlib.patches.Patch(color=c, label=t) for c, t in ((ARTERY, "tepna správně"), (VEIN, "žíla správně"), (SWAP, "zaměněno"), (OTHER, "chybí nebo navíc"))],
           loc="outside lower center", ncols=4, frameon=False, labelcolor=INK, fontsize=13)
fig.savefig(D / "6_zkratka_a_zvetseni.png", dpi=80, facecolor=BACK)
